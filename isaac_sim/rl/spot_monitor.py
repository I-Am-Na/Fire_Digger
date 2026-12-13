"""GPU PC A에서 Spot 학습 모니터를 로컬 HTTP로 제공한다.
RSL-RL 로그로 같은 커리큘럼 안의 보행 추세를 판단한다.
Isaac Sim 앱 없이 실행 상태, 체크포인트, 평가 보고서를 연결한다.
"""

import argparse
import json
import math
import mimetypes
import re
import time
from collections import OrderedDict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import fmean, median
from threading import Lock
from urllib.parse import parse_qs, quote, unquote, urlsplit

import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from spot_run_status import ACTIVE_PHASES, STATUS_FILE, process_token

WEB_DIR = Path(__file__).with_name("monitor")
EVENT_PATTERN = "events.out.tfevents.*"
CHECKPOINT_NAME = re.compile(r"model_(\d+)\.pt")
ASSETS = {"/": "index.html", "/monitor.css": "monitor.css", "/monitor.js": "monitor.js"}
REPORT_FILES = {
    "report.html", "summary.csv", "trials.csv", "models.json", "command_summary.csv",
    "response_summary.csv", "response_trials.csv", "backward_traces.csv",
}
TAGS = {
    "fps": "Perf/total_fps",
    "reward": "Train/mean_reward",
    "length": "Train/mean_episode_length",
    "velocity": "Metrics/base_velocity/error_vel_xy",
    "yaw": "Metrics/base_velocity/error_vel_yaw",
    "outside": "Episode_Termination/terrain_out_of_bounds",
    "stage": "Curriculum/stage/stage",
    "slope": "Curriculum/stage/max_slope_deg",
}
CURVES = ("reward", "length", "velocity", "yaw", "outside", "slope")
STALE_SECONDS = 60
TREND_WINDOW = 30
PRIMARY_TRENDS = ("outside", "velocity", "yaw")
# 각 항목에서 좋아지는 방향과 추세를 표시할 최소 변화 폭이다.
TREND_METRICS = {
    "outside": (-1, 0.03),
    "velocity": (-1, 0.02),
    "yaw": (-1, 0.02),
    "length": (1, 25.0),
    "reward": (1, 2.0),
}


def read_mapping(path, load=json.loads):
    try:
        data = load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


@lru_cache(maxsize=24)
def legacy_env_count(path, _mtime_ns):
    """이전 환경 YAML에 포함된 Python 타입을 생성하지 않고 scene 값을 읽는다."""
    try:
        document = yaml.compose(path.read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
        scene = next(value for key, value in document.value if key.value == "scene")
        return next(int(value.value) for key, value in scene.value if key.value == "num_envs")
    except (OSError, AttributeError, TypeError, ValueError, StopIteration, yaml.YAMLError):
        return None


def compact(points):
    """이전 구간의 최솟값과 최댓값을 보존하고 최근 120개 값은 그대로 보낸다."""
    if len(points) <= 480:
        return points
    older, recent = points[:-120], points[-120:]
    width = math.ceil(len(older) / 180)
    reduced = []
    for start in range(0, len(older), width):
        bucket = older[start:start + width]
        finite = [point for point in bucket if point[1] is not None]
        gap = next((point for point in bucket if point[1] is None), bucket[0])
        keep = {bucket[0], bucket[-1], gap}
        if finite:
            keep.update((min(finite, key=lambda p: p[1]), max(finite, key=lambda p: p[1])))
        reduced.extend(sorted(keep))
    return reduced + recent


def training_trend(samples, latest, first_ppo_step):
    """최근 같은 커리큘럼의 연속 두 구간에서 반복별 학습 지표를 비교한다."""
    count = 2 * TREND_WINDOW
    result = {"state": "pending", "reason": "waiting", "window": TREND_WINDOW, "rows": {}}
    if latest is None:
        return result
    if latest < first_ppo_step:
        return {**result, "reason": "warmup"}

    curriculum = samples.get("stage") or samples.get("slope", {})
    condition = curriculum.get(latest)
    if condition is None:
        return {**result, "reason": "curriculum"}

    available = 0
    for step in range(latest, max(first_ppo_step - 1, latest - count), -1):
        if curriculum.get(step) != condition:
            break
        available += 1
    if available < count:
        return {**result, "reason": "short", "available": available}

    first = latest - count + 1
    result["windows"] = [[first + 1, first + TREND_WINDOW], [first + TREND_WINDOW + 1, latest + 1]]
    rows = result["rows"]
    for key, (direction, floor) in TREND_METRICS.items():
        series = samples.get(key, {})
        values = [series.get(step) for step in range(first, latest + 1)]
        if any(step in series and series[step] is None for step in range(first, latest + 1)):
            rows[key] = {"state": "invalid"}
        elif None in values:
            rows[key] = {"state": "missing"}
        else:
            before = fmean(values[:TREND_WINDOW])
            after = fmean(values[TREND_WINDOW:])
            threshold = max(floor, abs(before) * 0.05)
            change = (after - before) * direction
            state = "improving" if change >= threshold else "worsening" if change <= -threshold else "steady"
            rows[key] = {"state": state, "before": before, "after": after}

    primary = [rows[key]["state"] for key in PRIMARY_TRENDS]
    if any(row["state"] == "invalid" for row in rows.values()):
        return {**result, "state": "invalid", "reason": "invalid"}
    if "missing" in primary:
        return {**result, "reason": "missing"}
    if "worsening" in primary:
        state = "mixed" if "improving" in primary else "worsening"
    elif rows["length"]["state"] == "worsening":
        state = "mixed"
    else:
        state = "improving" if "improving" in primary else "steady"
    return {**result, "state": state, "reason": "compared"}


class EventHistory:
    def __init__(self, directory):
        self.directory = directory
        self.reader = EventAccumulator(str(directory), size_guidance={"scalars": 0})
        self.signature = None
        self.metrics = {}
        self.series = {}
        self.trend_samples = {}
        self.fps = []

    def refresh(self):
        signature = []
        for path in sorted(self.directory.glob(EVENT_PATTERN)):
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            signature.append((path.name, info.st_ino, info.st_size, info.st_mtime_ns))
        if signature == self.signature:
            return
        if self.signature:
            current = {name: (inode, size) for name, inode, size, _ in signature}
            if any(current.get(name, (None, 0))[0] != inode or current[name][1] < size
                   for name, inode, size, _ in self.signature):
                self.reader = EventAccumulator(str(self.directory), size_guidance={"scalars": 0})
        if signature:
            self.reader.Reload()
        available = self.reader.Tags()["scalars"] if signature else ()
        for key, tag in TAGS.items():
            latest_by_step = {}
            if tag in available:
                for event in self.reader.Scalars(tag):
                    latest_by_step[event.step] = event
            events = [latest_by_step[step] for step in sorted(latest_by_step)]
            if key == "fps":
                self.fps = events
            self.metrics[key] = events[-1].value if events and math.isfinite(events[-1].value) else None
            if key in TREND_METRICS or key in ("stage", "slope"):
                self.trend_samples[key] = {e.step: e.value if math.isfinite(e.value) else None
                                           for e in events[-2 * TREND_WINDOW:]}
            if key in CURVES:
                # null은 비유한 값이 발생한 위치에서 선을 끊는 데 사용한다.
                self.series[key] = compact([(e.step + 1, e.value if math.isfinite(e.value) else None)
                                            for e in events])
        self.signature = signature


class Monitor:
    def __init__(self, root):
        self.root = root
        self.histories = OrderedDict()
        self.lock = Lock()

    def directories(self):
        if not self.root.is_dir():
            return []
        return sorted(
            (p for p in self.root.iterdir() if p.is_dir() and not p.is_symlink()
             and ((p / STATUS_FILE).is_file() or (p / "params" / "agent.yaml").is_file()
                  or next(p.glob(EVENT_PATTERN), None) is not None)),
            key=lambda p: p.name, reverse=True,
        )

    def snapshot(self, selected):
        with self.lock:
            directories = self.directories()
            statuses = {p: read_mapping(p / STATUS_FILE) for p in directories}
            active = {p for p, status in statuses.items() if status.get("phase") in ACTIVE_PHASES
                      and status.get("token") and process_token(status.get("pid")) == status["token"]}
            directory = next((p for p in directories if p.name == selected), None)
            if directory is None and directories:
                directory = next((p for p in directories if p in active), directories[0])
            return {
                "root": str(self.root),
                "runs": [{"name": p.name, "active": p in active} for p in directories],
                "run": self.run(directory, statuses[directory], directory in active) if directory else None,
            }

    def run(self, directory, status, active):
        history = self.histories.get(directory)
        if history is None:
            history = EventHistory(directory)
            self.histories[directory] = history
        self.histories.move_to_end(directory)
        if len(self.histories) > 3:
            self.histories.popitem(last=False)
        history.refresh()
        fps = history.fps
        manifest = read_mapping(directory / "training.json")
        final = manifest.get("final")
        params = directory / "params"
        legacy_agent = read_mapping(params / "agent.yaml", yaml.safe_load) if not status else {}
        iterations = status.get("iterations") or legacy_agent.get("max_iterations")
        start = status.get("start")
        if start is None and fps:
            start = fps[0].step
        if start is None and type(final) is int and type(iterations) is int:
            start = max(0, final - iterations)
        warmup = status.get("warmup", 0)
        checkpoints = []
        for path in directory.glob("model_*.pt"):
            match = CHECKPOINT_NAME.fullmatch(path.name)
            if match and path.is_file():
                checkpoints.append({"name": path.name, "iteration": int(match[1]) + 1})
        checkpoints.sort(key=lambda item: item["iteration"], reverse=True)
        completed = max(start or 0, fps[-1].step + 1 if fps else 0,
                        checkpoints[0]["iteration"] if checkpoints else 0, final or 0)
        done = max(0, completed - start) if start is not None else None
        last_event = fps[-1].wall_time if fps else None
        updated_at = max((value for value in (last_event, status.get("updated_at")) if value is not None), default=None)
        now = time.time()
        phase = status.get("phase")
        if phase in ACTIVE_PHASES and not active:
            phase = "lost"
        elif not phase:
            if final:
                phase = "completed"
            else:
                phase = "recent" if last_event and now - last_event <= STALE_SECONDS else "stale"
        delayed = active and phase in ("warmup", "training") and now - updated_at > STALE_SECONDS
        eta = None
        if phase in ("warmup", "training", "recent") and not delayed and done is not None and type(iterations) is int:
            # 예열 뒤에는 예열 표본을 ETA에서 제외한다.
            timings = [e for e in fps[-31:] if phase != "training" or e.step >= (start + warmup)]
            rates = [(b.wall_time - a.wall_time) / (b.step - a.step)
                     for a, b in zip(timings, timings[1:]) if b.wall_time > a.wall_time]
            if len(rates) >= 3:
                eta = max(0, iterations - done) * median(rates)
        num_envs = status.get("num_envs")
        if not status:
            env_path = params / "env.yaml"
            try:
                num_envs = legacy_env_count(env_path, env_path.stat().st_mtime_ns)
            except FileNotFoundError:
                pass
        reports = sorted(directory.glob("evaluation/*/report.html"), reverse=True)
        report = next((p for p in reports if p.is_file() and p.resolve().is_relative_to(directory)), None)
        trend = training_trend(history.trend_samples, fps[-1].step if fps else None, (start or 0) + warmup)
        return {
            "name": directory.name, "path": str(directory), "phase": phase, "delayed": delayed,
            "error": status.get("error"), "last_event": last_event,
            "started_at": status.get("started_at") or (fps[0].wall_time if fps else None),
            "active": active, "completed": completed, "done": done, "iterations": iterations,
            "start": start, "warmup": warmup, "eta": eta,
            "num_envs": num_envs,
            "seed": status.get("seed", legacy_agent.get("seed")),
            "resume": Path(status.get("resume") or manifest["resume"]).name
            if status.get("resume") or manifest.get("resume") else None,
            "metrics": history.metrics, "series": history.series, "trend": trend,
            "checkpoints": checkpoints,
            "report": f"/reports/{quote(directory.name)}/{quote(report.parent.name)}/report.html" if report else None,
        }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/api/snapshot":
            selected = parse_qs(url.query).get("run", [None])[0]
            try:
                payload = self.server.monitor.snapshot(selected)
                body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
            except (OSError, TypeError, ValueError) as error:
                self.log_error("snapshot: %s", error)
                self.send_error(500)
                return
            self.send_bytes(body, "application/json; charset=utf-8")
        elif url.path in ASSETS:
            self.send_file(WEB_DIR / ASSETS[url.path])
        elif url.path.startswith("/reports/"):
            parts = unquote(url.path).split("/")
            if len(parts) == 5 and parts[-1] in REPORT_FILES:
                root = self.server.monitor.root
                run = root / parts[2]
                directory = run / "evaluation" / parts[3]
                path = (directory / parts[4]).resolve()
                if run.resolve().parent == root and directory.resolve().parent == run / "evaluation" and path.parent == directory:
                    self.send_file(path)
                    return
            self.send_error(404)
        else:
            self.send_error(404)

    def send_file(self, path):
        try:
            body = path.read_bytes()
        except OSError:
            self.send_error(404)
            return
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_bytes(body, f"{mime}; charset=utf-8")

    def send_bytes(self, body, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_request(self, code="-", size="-"):
        if str(code) != "200":
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description="PostFire Spot 로컬 학습 모니터")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log-root", type=Path, default=Path.home() / "fire_digger_rl_logs")
    args = parser.parse_args()
    root = args.log_root.expanduser().resolve() / "rsl_rl" / "spot_postfire"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except (OSError, OverflowError) as error:
        parser.error(f"모니터 서버 시작 실패 ({error})")
    with server:
        server.monitor = Monitor(root)
        print(f"Spot 학습 모니터 http://127.0.0.1:{server.server_port}  |  로그 {root}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
