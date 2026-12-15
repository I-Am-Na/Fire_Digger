"""Spot 통합·6탭 모니터에서 Vision 혼합 지형 학습 기록을 조회한다.
night.py의 검증 이력과 독립 평가를 분리하고 구간별 TensorBoard 회차를 누적한다.
학습 프로세스를 제어하지 않고 공유 폴더의 기존 파일만 읽는다.
"""
import csv
import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SHARED = Path.home() / "Documents/Fire_Digger_공유"
ROOT = Path(os.environ.get("SPOT_VISION_ROOT", SHARED)).expanduser()
WEB = Path(__file__).with_name("monitor")
CHART = SHARED / "Spot_PC_A_1215/isaac_sim/rl/monitor/vendor/echarts/echarts.min.js"


def read(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def busy(path):
    if not path.exists():
        return False
    try:
        import fcntl
        with path.open() as handle:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except (ImportError, OSError):
        return None
    return False


@lru_cache(maxsize=256)
def scalars(folder, signature):
    reader = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    result = {}
    for name, tag in (("reward", "Train/mean_reward"), ("length", "Train/mean_episode_length")):
        if tag in reader.Tags()["scalars"]:
            result[name] = {e.step + 1: round(e.value, 4) for e in reader.Scalars(tag) if math.isfinite(e.value)}
    return result


def history(path):
    rows = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for raw in csv.DictReader(stream):
                try:
                    row = {k: int(raw[k]) for k in ("n", "passed", "trials", "contact", "exit", "flat")}
                    row.update({k: float(raw[k]) for k in ("xy", "yaw")})
                    if row["trials"] != 100 or not all(math.isfinite(x) for x in row.values()):
                        continue
                    row["rollback"] = raw["rollback"] == "True"
                    rows[row["n"]] = row
                except (TypeError, ValueError, KeyError):
                    continue  # CSV 갱신 중인 마지막 줄은 다음 조회에서 읽는다.
    return [rows[n] for n in sorted(rows)]


def experiment(folder):
    state = read(folder / "state.json")
    final = read(folder / "final.json")
    rows = history(folder / "history.csv")
    done = rows[-1]["n"] if rows else 0
    curves = {"reward": {}, "length": {}}
    warnings = []
    rounds = sorted((int(p.name[6:]), p) for p in folder.glob("round_*") if p.name[6:].isdigit())
    previous = 0
    for end, directory in rounds:
        if not end:
            continue
        progress = read(directory / "progress.json")
        try:
            files = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size)
                          for p in sorted(directory.glob("events.out.tfevents.*")))
            if files:
                # 기존 night_worker의 각 구간은 100회이며 로컬 step은 0부터 시작한다.
                offset = end - 100 if end % 100 == 0 else previous
                for key, values in scalars(directory, files).items():
                    curves[key].update({offset + i: v for i, v in values.items() if 0 < i <= end - offset})
        except (OSError, ValueError, RuntimeError):
            warnings.append(directory.name)
        previous = end
        n = progress.get("n")
        if isinstance(n, int) and 0 <= n <= end:
            done = max(done, n)
            for key, curve in curves.items():
                value = progress.get(key)
                if isinstance(value, (int, float)) and math.isfinite(value):
                    curve.setdefault(n, value)

    name = folder.name.removeprefix("Spot_Vision_Night_")
    limit = state.get("limit", {"v1": 3000, "v2": 800}.get(name))
    active = busy(folder / "job.lock")
    phase = state.get("phase")
    if final or phase == "completed":
        status = "완료"
    elif active:
        status = {"train": "학습 중", "validate": "검증 중", "holdout": "독립 평가 중"}.get(phase, "준비 중")
    elif (folder / "failure.json").exists():
        status = "오류"
    else:
        status = "실행 확인 안 됨" if active is None or not (folder / "job.lock").exists() else "중단"
    result = final.get("selected")
    # v1은 holdout 키가 없고 v2는 2116 검증만 수행한다.
    if not (isinstance(result, dict) and result.get("trials") == 800 and
            (name == "v1" or final.get("holdout") is True) and final.get("holdout") is not False and
            final.get("holdout_map", "validation_2117") == "validation_2117"):
        result = None
    return dict(name=name, status=status, done=done, limit=limit, world=state.get("world"),
                rows=rows, holdout=result, warnings=warnings,
                **{key: sorted(values.items()) for key, values in curves.items()})


def snapshot(root):
    runs, errors = [], []
    for folder in sorted(root.glob("Spot_Vision_Night_v*")):
        if folder.is_symlink() or not folder.is_dir() or not re.fullmatch(r"Spot_Vision_Night_v\d+[\w.-]*", folder.name):
            continue
        try:
            runs.append(experiment(folder))
        except (OSError, ValueError) as error:
            errors.append(f"{folder.name} · {type(error).__name__}")
    runs.sort(key=lambda run: int(re.match(r"v(\d+)", run["name"])[1]))
    return dict(runs=runs, errors=errors)


class VisionRoutes:
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/vision":
            try:
                body = json.dumps(snapshot(ROOT), ensure_ascii=False, allow_nan=False).encode()
            except (OSError, ValueError):
                self.send_error(503)
                return
            self.send_bytes(body, "application/json; charset=utf-8")
        elif path in ("/vision", "/vision.js", "/vision.css", "/vision-chart.js"):
            asset = {"/vision": WEB / "vision.html", "/vision-chart.js": CHART}.get(path, WEB / path[1:])
            self.send_file(asset)
        else:
            super().do_GET()

    def send_file(self, path):
        if path.name == "index.html":
            link = '<a href="/vision" style="display:block;color:inherit;padding:10px 0;font-weight:700">10×10 Vision · 목표 85% ↗</a>'
            html = path.read_text().replace('<h2 id="list-title">', link + '<h2 id="list-title">', 1)
            self.send_bytes(html.encode(), "text/html; charset=utf-8")
        else:
            super().send_file(path)
