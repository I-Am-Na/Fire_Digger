"""PC A 성능 표본을 네트워크 요청 없는 단일 HTML 보고서로 만든다.
performance_monitor.py의 최근 300개 표본과 전체 통계, 구간 비교, 저장 토픽 기록을 네 탭에 표시한다.
누락된 구간은 연결하지 않고, 임시 파일을 완성한 뒤 보고서를 교체한다.
"""
from collections import deque
from html import escape

from performance_analysis import (LABELS, SEGMENT_COLUMNS, SEGMENT_NOTE, TOPIC_COLUMNS,
                                  TOPIC_NOTE, Sections)

METRICS = (
    ("kit_fps", "Kit 업데이트", "FPS", 1),
    ("rtf", "실시간 계수", "RTF", 3),
    ("cpu_pct", "전체 CPU", "%", 1),
    ("peak_core_pct", "가장 바쁜 코어", "%", 1),
    ("gpu_pct", "GPU 사용률", "%", 0),
    ("gpu_c", "GPU 온도", "°C", 0),
    ("gpu_mhz", "그래픽 클럭", "MHz", 0),
    ("vram_mib", "VRAM 사용량", "MiB", 0),
    ("ram_gib", "RAM 사용량", "GiB", 2),
    ("kit_cpu_pct", "Kit CPU", "%", 1),
    ("kit_rss_gib", "Kit 상주 메모리", "GiB", 2),
    ("tx_mbps", "송신", "Mbps", 3),
    ("rx_mbps", "수신", "Mbps", 3),
)
COUNTERS = (("tx_drop", "송신 드롭"), ("rx_drop", "수신 드롭"),
            ("tx_err", "송신 오류"), ("rx_err", "수신 오류"))
CSS = """
*{box-sizing:border-box}body{margin:0;background:#10171f;color:#f6f9fa;
font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1250px;margin:auto;padding:28px 4%}header,section,footer{display:flex;
justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px}
h1{font-size:26px;margin:0}strong{color:#78dfca}p,small,footer{color:#b4c4d4}
small,footer{font-size:13px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:12px}
article,aside{background:#192531;border:1px solid #30404c;padding:15px 18px;border-radius:12px}
aside{margin:18px 0}b{font-size:26px}svg{display:block;width:100%;height:70px;margin:10px 0;
background:repeating-linear-gradient(#354452 0 1px,transparent 1px 50%)}
article{color:#79c9ff}article:nth-child(-n+2){color:#78dfca}
article:nth-child(n+5):nth-child(-n+8){color:#ffc17c}section span{color:#f3f8ff}
.empty{display:grid;place-items:center;height:70px;margin:10px 0;color:#a2b5c4}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}
td,th{padding:10px;text-align:right;border-bottom:1px solid #30404c}
td:first-child,th:first-child{text-align:left}th{color:#78dfca}
input{position:absolute;opacity:0}label{display:inline-block;cursor:pointer;padding:10px 16px;color:#b4c4d4}
input:focus-visible+label{outline:2px solid white}input:checked+label{border-bottom:3px solid #78dfca;color:white}
.panel{display:none;padding-top:14px}
#live:checked~.live,#feature:checked~.feature,#motion:checked~.motion,#net:checked~.net{display:block}
"""


def table(columns, data):
    if not data:
        return '<aside>확인 안 함 · 기록이 없습니다.</aside>'
    head = "".join(f"<th>{escape(c)}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in data)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def chart(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    if not values:
        return '<div class="empty">표본 없음</div>'
    scale = 100 if key in ("gpu_pct", "cpu_pct", "peak_core_pct") else max(values) or 1
    start = rows[0]["elapsed_s"]
    span = max(1, rows[-1]["elapsed_s"] - start)
    path = []
    connect = False
    for r in rows:
        v = r.get(key)
        if v is None:
            connect = False
            continue
        x = 360 * (r["elapsed_s"] - start) / span
        y = 67 - v * 64 / scale
        op = "L" if connect and r["interval_s"] < 2 else "M"
        path.append(f"{op}{x:.1f} {y:.1f}" + ("h0.1" if op == "M" else ""))
        connect = True
    return (f'<svg viewBox="0 0 360 70" preserveAspectRatio="none"><title>0 ~ {scale:g}</title>'
            f'<path fill="none" stroke="currentColor" stroke-linecap="round" stroke-width="2" '
            f'd="{" ".join(path)}"/></svg>')


class Report:
    def __init__(self, path):
        self.path = path
        self.rows = deque(maxlen=300)
        self.count = 0
        self.stats = {}
        self.sections = Sections()
        self.topic_rows = []
        self.source = ""

    def add(self, row):
        self.sections.record(row)
        self.rows.append(row)
        self.count += 1
        for key, *_ in (*METRICS, *COUNTERS):
            v = row.get(key)
            if v is not None:
                n, total, low, high = self.stats.get(key, (0, 0, v, v))
                self.stats[key] = (n + 1, total + v, min(low, v), max(high, v))

    def card(self, key, label, unit, precision):
        value = self.rows[-1].get(key)
        current = "—" if value is None else f"{value:,.{precision}f}"
        n, total, low, high = self.stats.get(key, (0, 0, 0, 0))
        summary = "측정 대기"
        if n:
            decimals = max(precision, 1)
            summary = (f"평균 {total / n:,.{decimals}f}　최소 {low:,.{precision}f}"
                       f"　최대 {high:,.{precision}f}")
        return (f'<article><section><span>{label}</span><div><b>{current}</b> {unit}</div></section>'
                f'{chart(self.rows, key)}<footer>{summary}<small>{n}개</small></footer></article>')

    def save(self, live):
        row = self.rows[-1]
        state = {"offline": "Kit 표본 없음", "waiting": "Kit 기준값 수집 중",
                 "playing": "재생 중", "paused": "정지 또는 일시 정지"}[row["probe_state"]]
        refresh = '<meta http-equiv="refresh" content="5">' if live else ""
        status = "측정 중 · 5초마다 갱신" if live else "측정 완료"
        cards = "".join(self.card(*metric) for metric in METRICS)
        net = "　".join(f"{title} {self.stats[k][1] if k in self.stats else '—'}"
                       for k, title in COUNTERS)
        tabs = "".join(f'<input type="radio" name="tab" id="{k}" {"checked" if k == "live" else ""}>'
                       f'<label for="{k}">{title}</label>'
                       for k, title in {"live": "실시간", **LABELS, "net": "통신"}.items())
        panels = "".join(f'<div class="panel {k}"><p>{SEGMENT_NOTE}</p>'
                         f'{table(SEGMENT_COLUMNS, self.sections.table(k))}</div>' for k in LABELS)
        html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PC A 성능 분석 · Fire Digger</title><style>{CSS}</style></head>
<body><main><header><h1>PC A 성능 분석</h1><strong>{status}</strong></header>
<p>{row['time'][:19].replace('T',' ')} · {row['elapsed_s']:.1f}초 · 표본 {self.count}개 · {state}
 · Kit PID {row.get('kit_pid', '—')}</p>
<aside>{escape(row.get('gpu_name', 'GPU 미측정'))} · VRAM {row.get('vram_total_mib', '—')} MiB
 · RAM {row['ram_total_gib']:.1f} GiB<br>{escape(row.get('interface') or '장치 미선택')}　{net}</aside>
{tabs}
<div class="panel live">
<p>그래프 {self.rows[0]['elapsed_s']:.1f}~{row['elapsed_s']:.1f}초 · 세로축 0부터 항목별 자동 조정 · 통계는 전체 유효 표본</p>
<div class="grid">{cards}</div>
</div>{panels}
<div class="panel net">
<div class="grid">{self.card(*METRICS[-2])}{self.card(*METRICS[-1])}</div>
<h2>저장된 토픽 기록</h2><p>{escape(self.source)} · {TOPIC_NOTE}</p>
{table(TOPIC_COLUMNS, self.topic_rows)}</div>
<p>Kit FPS는 앱 업데이트 빈도입니다. RTF는 재생 구간만 계산합니다.
Kit CPU는 논리 코어 1개당 100%입니다. 망 통계는 장치 전체이며 ROS 수신 품질을 나타내지 않습니다.</p>
</main></body></html>"""
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(html, encoding="utf-8")
        tmp.replace(self.path)
