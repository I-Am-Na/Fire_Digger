"""Spot 평가 폴더의 시나리오를 대조하고 통계와 별도 진단을 묶는다.
spot_monitor의 허용된 평가 디렉터리와 정책만 받아 읽는다.
spot_statistics의 짝 검정은 두 시험 조건을 확인한 경우에만 호출한다.
"""

import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import fmean, stdev

import numpy as np

from spot_monitor_eval import evaluation, _metadata
from spot_statistics import BINARY, CONTINUOUS, distribution, flag, numeric, paired, rate

FILES = ("meta.json", "models.json", "conditions.json", "summary.csv", "trials.csv",
         "response_trials.csv", "turn_trials.csv", "obstacle_trials.csv", "reward_diagnostics.csv",
         "contact_diagnostics.csv", "learning_curve.csv")
SCENARIO = ("spawn", "x", "y", "slope", "yaw", "vx", "vy", "wz")
PHYSICS = ("hip_delay", "knee_delay", "friction_static", "friction_dynamic", "mu_ground",
           "mass_delta_kg", "com_dx", "com_dy", "com_dz", "mu_scale")


def revision(directory):
    return tuple((name, path.stat().st_mtime_ns, path.stat().st_size)
                 for name in FILES if (path := directory / name).is_file() and not path.is_symlink())


def read(directory, filename):
    path = directory / filename
    if not path.is_file() or path.is_symlink():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def subset(rows, step, single):
    return [row for row in rows if row.get("step") == step or single and not row.get("step")]


def indexed(rows):
    return {(r.get("band"), r.get("trial")): r for r in rows}


def aligned(left, right):
    a, b = indexed(left), indexed(right)
    if not a or len(a) != len(left) or len(b) != len(right) or a.keys() != b.keys():
        return None
    pairs = []
    for key in sorted(a, key=str):
        x, y = a[key], b[key]
        if (not all(key) or not x.get("command") or x["command"] != y.get("command")
                or x.get("split") != y.get("split")):
            return None
        for field in SCENARIO + PHYSICS:
            if field in PHYSICS and field not in x and field not in y:
                continue
            if numeric(x.get(field)) is None or numeric(x[field]) != numeric(y.get(field)):
                return None
        pairs.append((x, y))
    return pairs


def complete(info, step, rows):
    expected = next((x["trials"] for x in info["steps"][step]
                     if x["band"] == "all" and not x["command"]), None)
    return bool(rows) and expected == len(rows) and all(
        flag(r.get("success")) is not None and r.get("reason") in set(BINARY) - {"success"} for r in rows)


def same_conditions(directory, other, rows):
    meta = [_metadata(path / "meta.json") for path in (directory, other)]
    args = [m.get("args", {}) for m in meta]
    if not meta[0].get("scene_meta") or meta[0]["scene_meta"] != meta[1].get("scene_meta"):
        return False
    for field, default in (("friction", "dynamic"), ("scene", None)):
        if args[0].get(field, default) != args[1].get(field, default):
            return False
    try:
        records = []
        for folder in (directory, other):
            path = folder / "conditions.json"
            if path.is_symlink():
                return False
            data = json.loads(path.read_text(encoding="utf-8"))
            items = {(str(r["band"]), str(r["trial"])): r for r in data if r.get("q") and r.get("dq")}
            if len(items) != len(data) or items.keys() != indexed(rows).keys():
                return False
            records.append(items)
        return records[0] == records[1]
    except (OSError, ValueError, AttributeError, TypeError, KeyError):
        return False


def compare(selection, baseline):
    engine, directory, step, info, rows = selection
    second, other, ref, base, controls = baseline
    if engine != second:
        return "시뮬레이터 간에는 명령별 방향·상대 크기·증감 추세만 비교합니다."
    if directory == other and step == ref:
        return "같은 실행의 같은 정책입니다. 비교 정책을 바꾸세요."
    if info["seed"] is None or info["seed"] != base["seed"]:
        return "평가 시드가 없거나 다릅니다."
    if not complete(info, step, rows) or not complete(base, ref, controls):
        return "시행 파일이 없거나 건수·성공·종료 기록이 불완전합니다."
    if any(info[k] != base[k] for k in ("scale", "trim", "contact", "overrides")):
        return "명령 배율·로봇 형상·지면·물성 설정이 다릅니다."
    if engine == "mujoco" and not same_conditions(directory, other, rows):
        return "장면·마찰·초기 관절 상태 등 conditions.json 또는 meta.json 조건이 다르거나 누락됐습니다."
    pairs = aligned(rows, controls)
    if not pairs:
        return "시행 ID가 중복되었거나 출발점·자세·명령·물성이 일치하지 않습니다."
    return paired(pairs)


def average(rows, key):
    values = [x for r in rows if (x := numeric(r.get(key))) is not None]
    return fmean(values) if values else None


def group_by(rows, key):
    groups = defaultdict(list)
    for row in rows:
        if row.get(key):
            groups[row[key]].append(row)
    return groups


def robustness(rows):
    result = []
    for key in ("band", "command", "mu_ground", "mass_delta_kg", "hip_delay", "knee_delay", "split"):
        groups = group_by(rows, key)
        if len(groups) > 8 and key in ("mu_ground", "mass_delta_kg", "hip_delay", "knee_delay"):
            values = [v for row in rows if (v := numeric(row.get(key))) is not None]
            if not values:
                continue
            bounds = np.unique(np.quantile(values, [0, .25, .5, .75, 1]))
            groups = {f"{lo:.5g} – {hi:.5g}": [] for lo, hi in zip(bounds, bounds[1:])}
            labels = list(groups)
            if len(labels) != len(bounds) - 1 or not labels:
                continue
            for row in rows:
                val = numeric(row.get(key))
                if val is not None:
                    i = int(np.searchsorted(bounds[1:-1], val))
                    groups[labels[i]].append(row)
        for label in sorted(groups, key=lambda x: numeric(x) or 0):
            items = groups[label]
            if not items:
                continue
            result.append([key, label, len(items), *[rate(items, k)["pct"] for k in list(BINARY)[:3]],
                           average(items, "error_xy"), average(items, "error_yaw")])
    return result


def special(directory, step, single, rows):
    def selected(name):
        return subset(read(directory, name + ".csv"), step, single)

    results = []
    def add(name, data, key, unit):
        values = [x for row in data if (x := (flag if unit == "%" else numeric)(row.get(key))) is not None]
        if values:
            results.append([name, len(values), fmean(values) * (100 if unit == "%" else 1), unit])

    contacts = selected("reward_diagnostics")
    if contacts:
        observed = [r for r in contacts if (numeric(r.get("extra_steps")) or 0) > 0]
    else:
        contacts = indexed(selected("contact_diagnostics")).values()
        observed = [r for r in contacts if (numeric(r.get("observed_s")) or 0) > 0]
    known = [r for r in observed if flag(r.get("recovered")) is not None]
    if observed:
        results.append(["접촉 유예 · 회복 (판정 " + str(len(known)) + "건)", len(observed),
                        100 * sum(flag(r["recovered"]) for r in known) / len(observed), "%"])
    for mode, data in group_by(selected("response_trials"), "command").items():
        add(mode + " · 응답 성공", data, "response_success", "%")
        add(mode + " · 안정화", [r for r in data if flag(r.get("response_success"))], "response_s", "s")
        add(mode + " · 정지 거리", data, "stop_distance_m", "m")
        add(mode + " · 마지막 5초 밀림", data, "final_drift_m", "m")
    for kind, data in group_by(selected("obstacle_trials"), "obstacle_kind").items():
        add(kind + " · 횡단 성공", data, "crossed", "%")
        add(kind + " · 횡단 시간", data, "crossing_s", "s")
    for mode, data in group_by(selected("turn_trials"), "command").items():
        add(mode + " · 반경 유지", data, "within_pct", "% 시간")
        add(mode + " · 20초 기준", data, "within_20s_pct", "% 시간")
    links = Counter(r["first_contact_link"] for r in rows
                    if r.get("first_contact_link") and r.get("reason") == "body_contact")
    for link, n in links.most_common():
        results.append(["첫 접촉 · " + link, n, 100 * n / sum(links.values()), "%"])
    return results


def learning(directory):
    # 같은 실험의 학습 시드와 평가 시드는 구분한다.
    table = {}
    for row in read(directory, "learning_curve.csv"):
        seed, step, split = row.get("training_seed"), numeric(row.get("step")), row.get("split")
        value = numeric(row.get("success_pct"))
        if not seed or step is None or not split or value is None or not 0 <= value <= 100:
            continue
        key = (seed, step, split)
        if key in table:
            return {"error": "학습 시드·단계·평가 세트 중복"}
        table[key] = value, numeric(row.get("env_steps"))
    curves, efficiency = [], {}
    for step, split in sorted({(k[1], k[2]) for k in table}):
        vals, gaps = [], []
        for (seed, at, group), (v, samples) in table.items():
            if (at, group) != (step, split):
                continue
            vals.append(v)
            if split == "unseen" and (seed, step, "seen") in table:
                gaps.append(table[seed, step, "seen"][0] - v)
            if split == "flat" and (seed, 0, "flat") in table:
                gaps.append(table[seed, 0, "flat"][0] - v)
            if split == "test" and samples is not None and v >= 80:
                efficiency[seed] = min(samples, efficiency.get(seed, samples))
        curves.append([step, split, len(vals), fmean(vals), stdev(vals) if len(vals) > 1 else None,
                       fmean(gaps) if gaps else None, len(gaps)])
    return {"curves": curves, "efficiency": sorted(efficiency.items())}


def load(engine, directory, step, _version):
    info = evaluation(directory.name, directory)
    if step not in info["steps"]:
        raise KeyError(step)
    data = read(directory, "trials.csv")
    single = len(info["steps"]) == 1
    rows = subset(data, step, single)
    ranking = []
    if complete(info, step, rows):
        for checkpoint in info["steps"]:
            batch = subset(data, checkpoint, single)
            if complete(info, checkpoint, batch) and aligned(rows, batch):
                ranking.append([checkpoint, rate(batch, "success")["pct"], rate(batch, "time_out")["pct"],
                                rate(batch, "body_contact")["pct"], average(batch, "error_xy"),
                                average(batch, "error_yaw")])
    ranking.sort(key=lambda r: (-r[1], -r[2], r[3]))
    stats = dict(n=len(rows), rates=[rate(rows, key) for key in BINARY],
                 sites=len({r["spawn"] for r in rows if r.get("spawn")}),
                 distributions=[distribution(rows, k) for k in CONTINUOUS],
                 robust=robustness(rows), diagnostics=special(directory, step, single, rows),
                 ranking=ranking, learning=learning(directory), complete=complete(info, step, rows))
    return (engine, directory, step, info, rows), stats


@lru_cache(maxsize=24)
def analysis(primary, secondary=None):
    selection, stats = load(*primary)
    if not secondary:
        return dict(current=stats, message="비교 대상을 고르면 동일 시행인지 검사합니다.")
    baseline, other = load(*secondary)
    result = compare(selection, baseline)
    if isinstance(result, str):
        return dict(current=stats, other=other, message=result)
    return dict(current=stats, other=other, paired=result)
