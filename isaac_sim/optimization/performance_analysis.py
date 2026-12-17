"""PC A 측정 표본을 기능·동작 구간별로 집계하고 저장된 토픽 기록을 분석한다.
performance_dashboard와 performance_report에서 같은 비교표를 사용한다.
ROS 연결 없이 사용자가 선택한 로컬 CSV 또는 종료된 rosbag2 SQLite 사본만 읽는다.
"""
import csv
from dataclasses import dataclass, field
from pathlib import Path
import sqlite3

STAGES = {
    "feature": ("빈 장면", "맵", "연기 추가", "Spot·팔 추가", "RL 보행 추가",
                "전면 카메라 추가", "회피 카메라 추가", "전체 구성"),
    "motion": ("정지", "평지 전진", "경사면 등판", "회전", "낙엽 접근", "갈퀴 하강",
               "후진 굴착", "잔불 노출", "Stop 후 재시작"),
}
LABELS = {"feature": "기능별", "motion": "동작별"}
SEGMENT_COLUMNS = ("구간", "초", "FPS 표본", "평균 FPS", "최저 FPS", "첫 구간 대비", "직전 대비",
                   "RTF", "CPU %", "GPU %", "VRAM MiB", "TX Mbps", "RX Mbps")
TOPIC_COLUMNS = ("토픽", "기록 수", "기록 Hz", "최대 공백 ms", "평균 지연 ms", "최대 지연 ms", "순번 공백")
UNKNOWN = "확인 안 함"
SEGMENT_NOTE = "같은 탭의 첫 구간·직전 구간과 평균 FPS 차이를 비교합니다. 구간 전환 직후의 혼합 표본은 제외합니다."
TOPIC_NOTE = ("기록 간격은 수신 또는 저장 시각 기준입니다. 순번 공백은 누락 징후이며 원인은 알 수 없습니다. "
              "망 장치 통계만으로 PC B 수신 품질을 판정할 수 없습니다.")


@dataclass
class Segment:
    number: int
    kind: str
    label: str
    count: int = 0
    seconds: float = 0
    lowest: float | None = None
    sums: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)

    def add(self, row):
        self.count += 1
        self.seconds += row["interval_s"]
        for key in ("kit_fps", "rtf", "cpu_pct", "gpu_pct", "vram_mib", "tx_mbps", "rx_mbps"):
            value = row.get(key)
            if value is not None:
                self.sums[key] = self.sums.get(key, 0) + value
                self.counts[key] = self.counts.get(key, 0) + 1
                if key == "kit_fps":
                    self.lowest = value if self.lowest is None else min(self.lowest, value)

    def mean(self, key):
        return self.sums[key] / self.counts[key] if self.counts.get(key) else None


class Sections:
    def __init__(self):
        self.items = []
        self.current = None
        self.pending = False

    def mark(self, kind=None, label=None):
        if kind is None:
            self.current = None
            return
        if kind not in STAGES or label not in STAGES[kind]:
            raise ValueError("알 수 없는 구간입니다.")
        self.current = Segment(len(self.items) + 1, kind, label)
        self.pending = True

    def record(self, row):
        section = self.current
        if not section:
            return
        if self.pending:
            # 직전 표본 시점부터 버튼을 누르기 전까지의 동작이 섞인 구간이다.
            self.pending = False
            return
        if not section.count:
            self.items.append(section)
        section.add(row)
        row.update(segment_id=section.number, segment_type=section.kind, segment_name=section.label)

    def table(self, kind):
        result = []
        first = previous = None
        for item in self.items:
            if item.kind != kind:
                continue
            fps = item.mean("kit_fps")

            def delta(base):
                return f"{fps - base:+.2f}" if fps is not None and base is not None else "—"

            def fmt(value, digits=2):
                return f"{value:.{digits}f}" if value is not None else "—"

            result.append((f"{item.number:02}  {item.label}", f"{item.seconds:.1f}",
                           f"{item.counts.get('kit_fps', 0)}/{item.count}", fmt(fps), fmt(item.lowest),
                           delta(first), delta(previous), fmt(item.mean("rtf"), 3),
                           fmt(item.mean("cpu_pct"), 1), fmt(item.mean("gpu_pct"), 1),
                           fmt(item.mean("vram_mib"), 0), fmt(item.mean("tx_mbps"), 3),
                           fmt(item.mean("rx_mbps"), 3)))
            if len(result) == 1:
                first = fps
            previous = fps
        return result


@dataclass
class Topic:
    count: int = 0
    first: int = 0
    last: int = 0
    gap: int = 0
    ordered: bool = True
    delay_sum: int = 0
    delay_max: int = 0
    delay_valid: bool = True
    previous_seq: int | None = None
    missing: int = 0
    seq_valid: bool = True

    def add(self, received, sent, sequence):
        if self.count:
            self.ordered &= received >= self.last
            self.gap = max(self.gap, received - self.last)
        else:
            self.first = received
        self.last = received
        self.count += 1
        if sent is None or sent > received:
            self.delay_valid = False
        else:
            self.delay_sum += received - sent
            self.delay_max = max(self.delay_max, received - sent)
        if sequence is None:
            self.seq_valid = False
        elif self.previous_seq is not None:
            step = sequence - self.previous_seq
            self.seq_valid &= step > 0
            self.missing += max(0, step - 1)
        self.previous_seq = sequence

    def values(self, name):
        span = self.last - self.first
        timed = self.ordered and span > 0
        return (name, str(self.count),
                f"{(self.count - 1) * 1e9 / span:.3f}" if timed else UNKNOWN,
                f"{self.gap / 1e6:.3f}" if timed else UNKNOWN,
                f"{self.delay_sum / self.count / 1e6:.3f}" if self.delay_valid else UNKNOWN,
                f"{self.delay_max / 1e6:.3f}" if self.delay_valid else UNKNOWN,
                str(self.missing) if self.seq_valid and self.count > 1 and self.ordered else UNKNOWN)


def bag_rows(path):
    if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("기록이 종료된 단일 db3 사본만 선택하세요.")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        names = dict(db.execute("SELECT id, name FROM topics"))
        # 본문(BLOB)을 읽거나 역직렬화하지 않는다.
        for topic_id, stamp in db.execute("SELECT topic_id, timestamp FROM messages ORDER BY id"):
            yield names.get(topic_id), stamp, None, None
    finally:
        db.close()


def csv_rows(path, same_clock):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"topic", "received_ns"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV에 topic,received_ns 열이 필요합니다.")
        for row in reader:
            yield (row["topic"], row["received_ns"], row.get("sent_ns") if same_clock else None,
                   row.get("sequence"))


def read_topics(path, same_clock=False):
    def number(value):
        if value in (None, ""):
            return None
        if not str(value).isascii() or not str(value).isdecimal() or len(str(value)) > 20:
            raise ValueError("시각과 순번은 음수가 아닌 정수여야 합니다.")
        return int(value)

    if not path.is_file() or path.suffix.lower() not in (".csv", ".db3"):
        raise ValueError("저장된 CSV 또는 db3 파일을 선택하세요.")
    rows = bag_rows(path) if path.suffix.lower() == ".db3" else csv_rows(path, same_clock)
    topics = {}
    for name, received, sent, sequence in rows:
        if not isinstance(name, str) or not name.startswith("/") or number(received) is None:
            raise ValueError("토픽 이름 또는 수신 시각이 유효하지 않습니다.")
        if name not in topics:
            topics[name] = Topic()
        topics[name].add(number(received), number(sent), number(sequence))
    if not topics:
        raise ValueError("파일에 토픽 기록이 없습니다.")
    return [topics[name].values(name) for name in sorted(topics)]
