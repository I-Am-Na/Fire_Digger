"""NVIDIA 지형 야간 검증에서 일반 주행·고정 등판 42건·낮은 돌 횡단을 따로 집계한다.
기존 Smooth 624건 분류표와 시험 ID를 대조하고 2116 결과와 함께 순위를 정한다.
V3는 후진 거리와 돌 접근 거리를 추가로 집계하고 균형 있게 통과한 후보를 선별한다.
"""
import csv
import json
from pathlib import Path
import shutil
import statistics

import numpy as np

from postfire10k_worker import LABEL, SMOOTH, SMOOTH_INTERVAL, TARGET, V3, digest
from vision_floor_plan import check, read, save

CASES = Path.home() / "Documents/Fire_Digger_공유/Spot_Vision_PostFire_설계_v1/smooth_624.csv"
CASE_HASH = "82c85934a3413fd9492097ffb6d2bbf55c2c4d1b2eebbf2509da8f2cd7e37a66"


def smooth_cases():
    check(digest(CASES) == CASE_HASH, "Smooth 사례 분류표 변경")
    with CASES.open(encoding="utf-8-sig") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def elevation(h, point):
    x, y = np.clip((point+10)/.025, 0., 799.999999)
    i, j = int(x), int(y)
    a, b = x-i, y-j
    return ((h[j,i]*(1-a)+h[j,i+1]*a)*(1-b) + (h[j+1,i]*(1-a)+h[j+1,i+1]*a)*b)


def fixed_climb(h, case, trace):
    """명령 전의 계획 좌표·방향으로 대상을 고정한다. 전진 전 조기 종료도 실패로 센다."""
    start = np.array([case["x"], case["y"]])
    direction = np.array([np.cos(case["yaw"]), np.sin(case["yaw"])])
    if elevation(h, start+1.2*direction)-elevation(h, start) < 1.2*np.tan(np.deg2rad(10)):
        return None
    if len(trace) <= 300:
        return False
    a, b = trace[149, :2], trace[299, :2]
    return bool(np.linalg.norm(a-start) <= .20 and (b-a) @ direction >= .84
                and elevation(h, b)-elevation(h, a) >= .10)


def reverse_ok(t):
    """후진 시작 방위로 투영한다. 후진 완료 이전에 종료한 표본도 분모에 남긴다."""
    if len(t) <= 750:
        return False
    check(np.allclose(t[600:750,4:7], [-.3,0,0]), "후진 명령 오류")
    axis = np.array([np.cos(t[599,2]), np.sin(t[599,2])])
    return bool((t[599,:2]-t[749,:2]) @ axis >= .45)


def rock_progress(folder, rocks, plan):
    cases = {r["id"]: r for r in plan["batches"]["obstacles"]}
    distances = []
    with np.load(folder/"obstacles.npz") as traces:
        for r in rocks:
            c = cases[r["id"]]
            t = traces[r["id"]]
            if len(t) <= 150:
                distances.append(0.)
                continue
            check(np.allclose(t[:150,4:7], [.4,0,0]), "돌 횡단 전진 명령 오류")
            delta = t[149,:2] - [c["x"], c["y"]]
            distances.append(float(delta @ [np.cos(c["yaw"]), np.sin(c["yaw"])]))
    return round(statistics.median(distances), 3)


def score(folder):
    cases = smooth_cases()
    plan = read(folder/"plan.json")
    check("scene" not in plan and "poses" in plan and plan["seed"] == 116, "Smooth 시험 설정 오류")
    h = np.load(SMOOTH/"terrain_height.npy")
    low = {r["id"] for r in read(SMOOTH/"world_gt.json")["rocks"] if r["exposed_m"] <= .12}
    rows, grades, uphill, climbs = [], [], [], []
    seen = set()
    stopped = reverse = 0
    for i in range(0, 360, 45):
        label = f"yaw_{i:03}"
        with np.load(folder/f"{label}.npz") as traces:
            for r in read(folder/f"{label}.json"):
                name = r["id"]
                ref = cases[name]
                check(name not in seen and all(abs(r[k]-float(ref[v])) < 1.e-6 for k,v in
                      (("x","x_m"), ("y","y_m"), ("yaw","yaw_rad"))), f"경로 불일치 {name}")
                seen.add(name)
                rows.append(r)
                if ref["group"] != "open":
                    continue
                grades.append(r)
                t = traces[name]
                if V3:
                    reverse += int(reverse_ok(t))
                climb = fixed_climb(h, r, t)
                if climb is not None:
                    climbs.append(climb)
                if len(t) >= 150 and r["failed_command"] != "stand":
                    stopped += int(np.linalg.norm(t[149,:2] - [r["x"], r["y"]]) <= .20)
                if len(t) > 300:
                    a, b = t[149,:2], t[299,:2]
                    u = np.array([np.cos(t[149,2]), np.sin(t[149,2])])
                    check(np.allclose(t[150:300,4:7], [.4,0,0]), "전진 명령 오류")
                    if elevation(h, a+1.2*u)-elevation(h, a) >= 1.2*np.tan(np.deg2rad(10)):
                        uphill.append(float((b-a) @ u))
    check(len(climbs) == 42, "고정 등판 시험 개수 오류")
    obs = read(folder/"obstacles.json")
    rocks = [r for r in obs if r["obstacle_id"] in low]
    check(len(seen) == 624 and len(grades) == 309 and len(rocks) == 15 and len(obs) == 33
          and [r["id"] for r in obs] == [c["id"] for c in plan["batches"]["obstacles"]], "시험 건수 오류")
    ok = [r for r in grades if r["completed"]]
    extra = {}
    if V3:
        extra = dict(reverse=reverse, reverse_fail=sum(r["failed_command"] == "backward" for r in grades),
                     rock_3s_m=rock_progress(folder, rocks, plan))
    return dict(**extra, walk=sum(r["completed"] for r in rows), opened=len(ok),
                strict=sum(not r["opposite"] and r["end_error_m"] <= 1. and
                           r["mean_path_error_m"] <= .75 and r["stop_mps"] <= .10 for r in ok),
                stopped=stopped, opposite=sum(r["opposite"] for r in ok),
                contact=sum("body_contact" in r["reason"] for r in grades),
                climb=sum(climbs), hill_ok=sum(d >= .84 for d in uphill), hill_n=len(uphill),
                hill_m=round(statistics.median(uphill), 4) if uphill else None,
                rock=sum(r["crossed"] for r in rocks), crossed=sum(r["crossed"] for r in obs))


MINIMUM = dict(flat=15, passed=95, opened=180, strict=22, stopped=171, rock=5, climb=1)
if V3:
    MINIMUM["reverse"] = 145


def eligible(r):
    return all(r[k] >= v for k, v in MINIMUM.items())


def rank(r):
    if V3:
        ratios = [r[k]/v for k,v in MINIMUM.items()]
        return (eligible(r), sum(x >= 1. for x in ratios), min(ratios),
                r["rock"], r["climb"], r["strict"], r["reverse"], r["passed"], -r["step"])
    return (eligible(r), r["strict"], r["climb"], r["rock"], -r["opposite"], -r["open_contact"],
            r["passed"], -r["xy"], -r["step"])


def report(job, phase):
    rows = []
    for path in sorted(job.glob("mixed_?????.json")):
        r = read(path)
        smooth = job / f"smooth_{r['step']:05}.json"
        if smooth.exists():
            other = read(smooth)
            check(r["sha256"] == other["sha256"], "두 검증의 모델 해시가 다릅니다")
            other["open_contact"] = other.pop("contact")
            r.update(other)
        rows.append(r)
    candidates = [r for r in rows if "strict" in r]
    best = max(candidates, key=rank, default=None)
    if best:
        src = job/f"model_{best['step']-1}.pt"
        dst = job/"best.pt"
        if not dst.exists() or digest(dst) != best["sha256"]:
            temp = job/"best.partial"
            shutil.copyfile(src, temp)
            check(digest(temp) == best["sha256"], "최고 후보 해시 오류")
            temp.replace(dst)
        save(job/"best.json", dict(best, eligible=eligible(best), source=str(src)))
    pending = [f"{r['step']}회" for r in rows if r["step"] % SMOOTH_INTERVAL == 0 and "strict" not in r]
    lines = [f"# Spot Vision {LABEL} 결과", "",
             f"상태 **{phase}** · 2116 {len(rows)}/{TARGET//500} · Smooth {len(candidates)}/{TARGET//SMOOTH_INTERVAL}", ""]
    if best:
        label = "개발 선별 기준 충족" if eligible(best) else "개발 선별 기준 미달, 비교용"
        lines += [f"**최고 후보 {best['step']:,}회** · {label} · `best.pt`",
                  f"2116 {best['passed']}/100 · 일반 주행 {best['opened']}/309 · 경로 추종 {best['strict']}/309 · 고정 등판 {best['climb']}/42 · 낮은 돌 {best['rock']}/15", ""]
        if V3:
            lines += [f"후진 {best['reverse']}/309 · 낮은 돌 첫 3초 전진 중앙값 {best['rock_3s_m']:.2f} m", ""]
    if pending:
        lines += ["Smooth 대기 또는 누락 " + ", ".join(pending), ""]
    gpu = job/"gpu.csv"
    if gpu.exists():
        with gpu.open() as f:
            samples = [r for r in csv.DictReader(f) if (r.get("temp_c") or "").isdigit()
                       and (r.get("used_mib") or "").isdigit()]
        if samples:
            lines += [f"GPU 최고 {max(int(r['temp_c']) for r in samples)} °C · 최대 사용 {max(int(r['used_mib']) for r in samples):,} MiB (장치 전체)", ""]
    header = "|회차|2116 /100|평지 /15|접촉|이탈|이동 m/s|회전 rad/s|Smooth /624|일반 /309|추종 /309|초기 정지 /309|고정 등판 /42|기존 등판|낮은 돌 /15|"
    if V3:
        header += "후진 /309|후진 중 종료|돌 접근 3초 m|"
    lines += [header, "|" + "---:|" * (header.count("|")-1)]
    for r in rows:
        cols = [r.get(k, "—") for k in ("step","passed","flat","contact","exit","xy","yaw","walk","opened","strict","stopped","climb")]
        cols += [f"{r['hill_ok']}/{r['hill_n']}" if r.get("hill_n") else "—", r.get("rock", "—")]
        if V3:
            cols += [r.get(k, "—") for k in ("reverse", "reverse_fail", "rock_3s_m")]
        lines.append("|"+"|".join(map(str, cols))+"|")
    lines += ["", "기존 3,000회 모델은 2116 96/100, 일반 180/309, 추종 21/309, 초기 정지 171/309, 고정 등판 0/42, 기존 등판 0/33, 낮은 돌 4/15였다.",
              "고정 등판은 계획 출발점 앞 1.2 m 평균 경사 10° 이상인 42건이다. 초기 변위 0.20 m 이하, 전진 0.84 m 이상, 지면 상승 0.10 m 이상을 요구한다. 전진 구간 종료까지 버티지 못하면 실패다.",
              "기존 등판은 전진 시작 위치 앞 1.2 m 경사가 10° 이상이고 다음 구간에 도달한 표본 중 0.84 m 이상 진행한 수다. 분모는 모델마다 다르다.",
              "평가가 모두 끝난 후보만 순위에 넣는다. 누락·재시도는 events.jsonl과 각 실행 폴더에서 확인한다."]
    if V3:
        lines += ["", "후진은 3초 구간을 마치고 후진 시작 방향으로 0.45 m 이상 물러난 사례다. 조기 종료도 분모에 포함한다.",
                  "돌 접근은 낮은 돌 15건의 첫 3초 직선 전진 거리 중앙값이다. 3초 이내 종료는 0 m로 센다.",
                  "기존 3,000회 모델은 후진 145/309, 후진 중 종료 30건, 돌 접근 1.23 m였다."]
    save(job/"history.json", rows)
    temp = job/"summary.tmp"
    temp.write_text("\n".join(lines)+"\n", encoding="utf-8")
    temp.replace(job/"결과.md")
    return best
