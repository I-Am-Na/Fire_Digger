"""Isaac Lab과 MuJoCo의 Spot 학습·평가 비교 화면을 로컬 HTTP로 제공한다.
RSL-RL 로그로 같은 커리큘럼 안의 보행 추세, 보상·패널티 분해, 학습 건강 판정을 계산한다.
spot_analysis의 짝 검정과 spot_ppo_metrics의 학습 진단을 제공하며 단계별 실행 폴더도 읽는다.
"""

import argparse
from spot_vision_monitor import VisionRoutes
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
from spot_monitor_eval import evaluation, evaluation_dirs
from spot_analysis import analysis, revision
from spot_ppo_metrics import ppo_health

WEB_DIR = Path(__file__).with_name("monitor")
EVENT_PATTERN = "events.out.tfevents.*"
CHECKPOINT_NAME = re.compile(r"model_(\d+)\.pt")
ASSETS = {"/": "index.html", "/monitor.css": "monitor.css", "/monitor.js": "monitor.js",
          "/metrics.js": "metrics.js"}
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
# TensorBoard에서만 보던 항목: 태그 이름 그대로 series에 넣어 화면에서 한국어로 바꿔 그린다.
DETAIL_PREFIXES = ("Episode_Reward/", "Episode_Termination/", "Loss/", "Policy/", "train/")
BREAKDOWN_WINDOW = 50
# 건강 판정 기준 (제안값, 팀이 정하면 상수만 바꾼다).
NOISE_FLOOR = 0.05
VALUE_LOSS_SPIKE = 10.0
HEALTH_RANK = {"ok": 0, "pending": 1, "warn": 2, "error": 3}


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


@lru_cache(maxsize=24)
def agent_settings(path, _mtime_ns):
    """Isaac의 Python 전용 YAML 태그를 실행하지 않고 모니터용 숫자만 읽는다."""
    try:
        root = yaml.compose(path.read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
        fields = {key.value: value for key, value in root.value}
        data = {}
        for key in ("max_iterations", "seed"):
            if key in fields and fields[key].value.isdigit():
                data[key] = int(fields[key].value)
        if isinstance(fields.get("algorithm"), yaml.MappingNode):
            for key, value in fields["algorithm"].value:
                if key.value == "desired_kl" and value.tag != "tag:yaml.org,2002:null":
                    data["desired_kl"] = float(value.value)
        return data
    except (OSError, AttributeError, TypeError, ValueError, yaml.YAMLError):
        return {}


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


def curriculum_of(values):
    return values.get(TAGS["stage"]) or values.get(TAGS["slope"]) or {}


def stage_start(curriculum, latest, floor):
    """latest와 같은 커리큘럼이 floor 이후 연속으로 시작된 반복."""
    condition = curriculum.get(latest)
    step = latest
    while step - 1 >= floor and condition is not None and curriculum.get(step - 1) == condition:
        step -= 1
    return step


def stage_changes(curriculum):
    """커리큘럼 값이 바뀐 반복(누적 1부터)을 그래프 경계선으로 쓴다."""
    steps = sorted(curriculum)
    return [step + 1 for previous, step in zip(steps, steps[1:])
            if curriculum[step] is not None and curriculum[previous] is not None
            and curriculum[step] != curriculum[previous]]


def window_mean(series, first, last):
    finite = [series[step] for step in range(first, last + 1) if series.get(step) is not None]
    return fmean(finite) if finite else None


def reward_breakdown(values, latest, floor):
    """보상 항목별 최근 평균과 지금 커리큘럼 단계 첫 구간 평균."""
    if latest is None:
        return None
    start = stage_start(curriculum_of(values), latest, min(floor, latest))
    recent_from = max(start, latest - BREAKDOWN_WINDOW + 1)
    baseline_to = start + BREAKDOWN_WINDOW - 1
    has_baseline = baseline_to < recent_from
    terms = []
    for tag, series in values.items():
        if not tag.startswith("Episode_Reward/"):
            continue
        recent = window_mean(series, recent_from, latest)
        if recent is None:
            continue
        terms.append({"tag": tag, "name": tag.split("/", 1)[1], "recent": recent,
                      "baseline": window_mean(series, start, baseline_to) if has_baseline else None})
    terms.sort(key=lambda term: -abs(term["recent"]))
    return {
        "stage_start": start + 1, "window": [recent_from + 1, latest + 1],
        "baseline_window": [start + 1, baseline_to + 1] if has_baseline else None, "terms": terms,
    }


def check(key, state, detail):
    return {"key": key, "state": state, "detail": detail}


def training_health(values, nonfinite, latest, first_ppo_step, warmup, actor_delta):
    """PPO 학습이 망가지지 않았는지 항목별로 판정한다 (ok · warn · error · pending)."""
    checks = []
    if nonfinite:
        checks.append(check("nonfinite", "error", ", ".join(nonfinite)))
    else:
        checks.append(check("nonfinite", "ok" if latest is not None else "pending", ""))

    fell = values.get("Episode_Termination/fell_through")
    if not fell or latest is None:
        checks.append(check("fell_through", "pending", "기록 없음"))
    else:
        recent = window_mean(fell, latest - BREAKDOWN_WINDOW + 1, latest)
        total = sum(value for value in fell.values() if value)
        checks.append(check("fell_through", "error" if total > 0 else "ok",
                            f"최근 평균 {recent:.4g}" if recent is not None else ""))

    noise = values.get("Policy/mean_noise_std", {})
    finite_noise = [noise[step] for step in sorted(noise) if noise[step] is not None]
    if not finite_noise:
        checks.append(check("noise_std", "pending", "기록 없음"))
    else:
        last = finite_noise[-1]
        checks.append(check("noise_std", "warn" if last < NOISE_FLOOR else "ok", f"{last:.4g}"))

    loss = values.get("Loss/value_function", {})
    trained = [loss[step] for step in sorted(loss) if step >= first_ppo_step and loss[step] is not None]
    if len(trained) < 20:
        checks.append(check("value_loss", "pending", "PPO 기록 20회 미만"))
    else:
        recent, earlier = median(trained[-10:]), median(trained[:-10])
        spike = earlier > 0 and recent >= VALUE_LOSS_SPIKE * earlier
        checks.append(check("value_loss", "warn" if spike else "ok", f"앞선 중앙값 {earlier:.4g} → 최근 {recent:.4g}"))

    if warmup > 0:
        frozen = [noise[step] for step in range(first_ppo_step - warmup, first_ppo_step) if noise.get(step) is not None]
        if len(frozen) < 2:
            checks.append(check("warmup_frozen", "pending", "예열 기록 부족"))
        else:
            moved = max(frozen) - min(frozen) > 1e-6 * max(1.0, abs(frozen[0]))
            checks.append(check("warmup_frozen", "error" if moved else "ok", f"{min(frozen):.4g} ~ {max(frozen):.4g}"))

    if actor_delta is None:
        checks.append(check("actor_delta", "pending", "학습이 끝나면 확인"))
    else:
        checks.append(check("actor_delta", "ok" if actor_delta > 0 else "error", f"{actor_delta:.4g}"))

    state = max((item["state"] for item in checks), key=HEALTH_RANK.get)
    return {"state": state, "checks": checks}


class EventHistory:
    def __init__(self, directory):
        self.directory = directory
        self.reader = EventAccumulator(str(directory), size_guidance={"scalars": 0})
        self.signature = None
        self.metrics = {}
        self.series = {}
        self.trend_samples = {}
        self.values = {}
        self.nonfinite = []
        self.progress = []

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
        scalars = {}
        for tag in available:
            latest_by_step = {event.step: event for event in self.reader.Scalars(tag)}
            scalars[tag] = [latest_by_step[step] for step in sorted(latest_by_step)]
        self.nonfinite = sorted(tag for tag, events in scalars.items()
                                if any(not math.isfinite(e.value) for e in events))
        self.series.clear()
        self.progress = scalars.get(TAGS["fps"]) or scalars.get(TAGS["reward"]) or scalars.get(TAGS["length"], [])
        self.values = {
            tag: {e.step: e.value if math.isfinite(e.value) else None for e in events}
            for tag, events in scalars.items()
            if tag.startswith(DETAIL_PREFIXES) or tag in (TAGS["stage"], TAGS["slope"], TAGS["reward"], "rollout/ep_rew_mean")
        }
        for tag in self.values:
            if tag.startswith(DETAIL_PREFIXES):
                self.series[tag] = compact([(step + 1, value) for step, value in self.values[tag].items()])
        for key, tag in TAGS.items():
            events = scalars.get(tag, [])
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
        self.root = root.resolve()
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

    def listing(self):
        directories = self.directories()
        statuses = {p: read_mapping(p / STATUS_FILE) for p in directories}
        active = {p for p, status in statuses.items() if status.get("phase") in ACTIVE_PHASES
                  and status.get("token") and process_token(status.get("pid")) == status["token"]}
        return statuses, active

    def snapshot(self, selected, listing=None):
        with self.lock:
            statuses, active = listing or self.listing()
            directories = list(statuses)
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
        events = history.progress
        manifest = read_mapping(directory / "training.json")
        final = manifest.get("final")
        params = directory / "params"
        agent_path = params / "agent.yaml"
        legacy_agent = agent_settings(agent_path, agent_path.stat().st_mtime_ns) if agent_path.is_file() else {}
        iterations = status.get("iterations") or legacy_agent.get("max_iterations")
        start = status.get("start")
        if start is None and events:
            start = events[0].step
        if start is None and type(final) is int and type(iterations) is int:
            start = max(0, final - iterations)
        warmup = status.get("warmup", 0)
        checkpoints = []
        for path in directory.glob("model_*.pt"):
            match = CHECKPOINT_NAME.fullmatch(path.name)
            if match and path.is_file():
                checkpoints.append({"name": path.name, "iteration": int(match[1]) + 1})
        checkpoints.sort(key=lambda item: item["iteration"], reverse=True)
        completed = max(start or 0, events[-1].step + 1 if events else 0,
                        checkpoints[0]["iteration"] if checkpoints else 0, final or 0)
        done = max(0, completed - start) if start is not None else None
        # 6단계 훈련은 재개 시에도 iterations에 단계 전체 회차를 기록한다.
        if (self.root / "plan.json").is_file() and re.fullmatch(r"stage_[1-6]", directory.name):
            done = completed
        last_event = events[-1].wall_time if events else None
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
            timings = [e for e in events[-31:] if phase != "training" or e.step >= (start + warmup)]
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
        latest = events[-1].step if events else None
        first_ppo_step = (start or 0) + warmup
        trend = training_trend(history.trend_samples, latest, first_ppo_step)
        # 예열 중에는 예열 구간 안에서, 예열 뒤에는 PPO 구간 안에서만 단계 첫 구간을 잡는다.
        floor = first_ppo_step if latest is not None and latest >= first_ppo_step else (start or 0)
        actor_delta = manifest.get("actor_delta")
        health = training_health(history.values, history.nonfinite, latest, first_ppo_step, warmup,
                                 actor_delta if isinstance(actor_delta, (int, float)) else None)
        ppo = ppo_health(history.values, first_ppo_step, legacy_agent.get("desired_kl"), latest)
        return {
            "name": directory.name, "path": str(directory), "phase": phase, "delayed": delayed,
            "error": status.get("error"), "last_event": last_event,
            "started_at": status.get("started_at") or (events[0].wall_time if events else None),
            "active": active, "completed": completed, "done": done, "iterations": iterations,
            "start": start, "warmup": warmup, "eta": eta,
            "num_envs": num_envs,
            "seed": status.get("seed", legacy_agent.get("seed")),
            "resume": Path(status.get("resume") or manifest["resume"]).name
            if status.get("resume") or manifest.get("resume") else None,
            "metrics": history.metrics, "series": history.series, "trend": trend,
            "breakdown": reward_breakdown(history.values, latest, floor), "health": health,
            "stage_changes": stage_changes(curriculum_of(history.values)), "ppo": ppo,
            "checkpoints": checkpoints,
            "report": f"/reports/{quote(directory.name)}/{quote(report.parent.name)}/report.html" if report else None,
        }


class Dashboard:
    """두 로그 경로를 독립적으로 관리하고 같은 종류의 실행 두 개를 선택한다."""

    def __init__(self, isaac, mujoco, default="auto"):
        self.sources = {"isaac": Monitor(isaac), "mujoco": Monitor(mujoco)}
        self.default = default

    def statistics(self, query):
        def selection(prefix):
            source = query[prefix + "source"]
            paths = evaluation_dirs(self.sources[source].root)
            path = paths[query[prefix + "run"]]
            return source, path, query[prefix + "step"], revision(path)

        return analysis(selection(""), selection("compare_") if "compare_run" in query else None)

    def snapshot(self, query):
        source = query.get("source", "isaac")
        view = query.get("view", "training")
        if source == "auto":
            source = self.default
        if source not in (*self.sources, "auto") or view not in ("auto", "training", "evaluation"):
            raise KeyError("잘못된 시뮬레이터 또는 보기")
        training = {k: m.listing() for k, m in self.sources.items()}
        evaluations = {k: evaluation_dirs(m.root) for k, m in self.sources.items()}
        if source == "auto":
            source = next((k for k, (_, active) in training.items() if active), None)
            if source is None:
                source = next((k for k, (runs, _) in training.items() if runs), None)
            if source is None:
                source = next((k for k, runs in evaluations.items() if runs), "isaac")
        if view == "auto":
            view = "evaluation" if not training[source][0] and evaluations[source] else "training"
        if view == "training":
            choices = {k: [{"name": p.name, "active": p in active} for p in runs]
                       for k, (runs, active) in training.items()}
        else:
            choices = {k: [{"name": name, "active": False} for name in runs] for k, runs in evaluations.items()}

        def load_run(key, name):
            if view == "training":
                run = self.sources[key].snapshot(name, training[key])["run"]
                if run and key == "mujoco":
                    run["report"] = None
                return run
            paths = evaluations[key]
            if not paths:
                return None
            if name not in paths:
                name = next(iter(paths))
            result = evaluation(name, paths[name])
            result["revision"] = str(revision(paths[name]))
            return result

        other, name = query.get("compare_source"), query.get("compare_run")
        valid = any(item["name"] == name for item in choices.get(other, []))
        return {
            "source": source, "view": view, "root": str(self.sources[source].root),
            "runs": choices[source], "choices": choices, "run": load_run(source, query.get("run")),
            "comparison": load_run(other, name) if valid else None,
            "counts": {k: {"training": len(training[k][0]), "evaluation": len(evaluations[k])}
                       for k in self.sources},
        }


class MonitorHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path in ("/api/snapshot", "/api/analysis"):
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                dashboard = self.server.dashboard
                payload = dashboard.snapshot(query) if url.path == "/api/snapshot" else dashboard.statistics(query)
                body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
            except KeyError:
                self.send_error(400)
                return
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
                root = self.server.dashboard.sources["isaac"].root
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


class Handler(VisionRoutes, MonitorHandler):
    """기존 학습 화면과 Vision 목표 화면을 함께 제공한다."""


def main():
    parser = argparse.ArgumentParser(description="PostFire Spot 로컬 학습 모니터")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--run-root", type=Path, help="개별 학습 폴더들이 직접 들어 있는 경로")
    parser.add_argument("--log-root", type=Path, default=Path.home() / "fire_digger_rl_logs")
    parser.add_argument("--mujoco-root", type=Path, default=WEB_DIR.parents[1] / "mujoco" / "results")
    parser.add_argument("--source", choices=("auto", "isaac", "mujoco"), default="auto")
    args = parser.parse_args()
    root = (args.run_root.expanduser().resolve() if args.run_root else
            args.log_root.expanduser().resolve() / "rsl_rl" / "spot_postfire")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except (OSError, OverflowError) as error:
        parser.error(f"모니터 서버 시작 실패 ({error})")
    with server:
        server.dashboard = Dashboard(root, args.mujoco_root.expanduser(), args.source)
        print(f"Spot 통합 모니터 http://127.0.0.1:{server.server_port}", flush=True)
        for key, monitor in server.dashboard.sources.items():
            print(f"  {key}  {monitor.root}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
