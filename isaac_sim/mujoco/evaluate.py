"""PostFire MuJoCo 장면에서 Spot 정책을 Isaac 평가(spot_evaluation.py)와 같은 200건으로 시험한다 (SPEC.md 6절).
policy_io.PolicyIO로 실행하고 spawn.py로 출발 높이를, ../rl/spot_metrics.py로 축별 추종 지표를 계산한다.
결과: results/<run>/{cases.csv, trials.csv, summary.csv, command_summary.csv, conditions.json, meta.json}.
접촉 합산은 contacts.LinkContacts(Astra, SPEC 7.3)를 쓴다. 종료 판정 순서는 SPEC 6절.
진단 옵션: --bands(경사 구간), --cmd-scale(명령 배율, 2단계 진단 3번), --shin-trim-mm. 기본값은 Isaac과 같은 200건.
"""

import argparse
import csv
import json
import math
import multiprocessing as mp
import platform
import random
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RL_DIR = HERE.parent / "rl"
SCENE = HERE / ".assets" / "generated" / "postfire_scene.xml"
POLICY = HERE / ".assets" / "spot_policy.pt"

# spot_evaluation.py 19–24행과 같은 값·순서.
BANDS = (15, 20)
COMMANDS = ((0.4, 0., 0.), (-0.3, 0., 0.), (0.35, 0., 0.4), (0.35, 0., -0.4), (0.35, 0.15, 0.))
COMMAND_NAMES = ("forward", "backward", "turn_left", "turn_right", "diagonal")
REASONS = ("time_out", "terrain_out_of_bounds", "body_contact", "fell_through")

STEP_S = 0.02                      # 정책 주기 (SPEC 4절)
EPISODE_STEPS = 1000               # 20초
MIN_Z_M = -2.59 - 1.0              # postfire_env_cfg.py MAP_MIN_Z_M − 1.0 (fell_through)
MAP_LIMIT_M = 10.0 - 0.6           # MAP_HALF_M − buffer_m (terrain_out_of_bounds)
CONTACT_N = 1.0                    # 접촉 판정 임계 (SPEC 5절)
CONTACT_HISTORY = 3                # 최근 물리 표본 수
SUCCESS_XY, SUCCESS_YAW = 0.25, 0.30   # spot_report.py TARGETS 1차 기준

# 물성 편차 (postfire_env_cfg.py 35–51행, 102–119행). Isaac은 startup 이벤트로 환경마다 한 번 뽑는다.
GROUND_STATIC_MU, GROUND_DYNAMIC_MU = 0.8, 0.7
EFFECTIVE_MU = (0.3, 0.8)
ROBOT_STATIC_MU = (EFFECTIVE_MU[0] / GROUND_STATIC_MU, min(1.0, EFFECTIVE_MU[1] / GROUND_STATIC_MU))
ROBOT_DYNAMIC_MU = (EFFECTIVE_MU[0] / GROUND_DYNAMIC_MU, min(1.0, EFFECTIVE_MU[1] / GROUND_DYNAMIC_MU))
MASS_DELTA_KG = (-2.5, 2.5)
COM_RANGE_M = ((-0.02, 0.02), (-0.01, 0.01), (-0.02, 0.02))
JOINT_POS_RAD, JOINT_VEL_RAD_S = 0.2, 2.5   # 기본값 주변 균등 (SPEC 6절 5항)

sys.path[:0] = [str(HERE), str(RL_DIR)]
from contacts import FOOT0, LEGS, LINKS, LinkContacts   # noqa: E402  FOOT0 = 9: 이 앞은 종료 대상, 뒤 4개는 발


def scenarios(points, trials, seed, bands=BANDS, cmd_scale=1.0):
    """spot_evaluation.py 55–76행의 scenarios와 같은 배정. z는 출발 높이 계산용으로 덧붙인다.
    bands·cmd_scale이 기본값이면 Isaac과 같다. cmd_scale은 명령만 곱하므로 출발점·yaw는 배율과 무관하다."""
    rng = random.Random(seed)
    rows = []
    for band in bands:
        pool = [i for i, p in enumerate(points) if band - 1 <= p["max_slope_deg"] <= band]
        if not pool:
            raise ValueError(f"{band - 1}~{band}° 출발 지점 없음")
        for i in range(trials):
            if i % len(pool) == 0:
                rng.shuffle(pool)
            index = pool[i % len(pool)]
            point = points[index]
            vx, vy, wz = COMMANDS[i % len(COMMANDS)]
            yaw = math.atan2(-point["y"], -point["x"]) - math.atan2(vy, vx)
            if wz:
                yaw -= math.copysign(math.pi / 2, wz)
            yaw += rng.uniform(-0.25, 0.25)
            rows.append(dict(band=band, trial=i + 1, spawn=index, x=point["x"], y=point["y"],
                             slope=point["max_slope_deg"], yaw=yaw,
                             vx=vx * cmd_scale, vy=vy * cmd_scale, wz=wz * cmd_scale,
                             command=COMMAND_NAMES[i % len(COMMANDS)]))
    return rows


def conditions(case, seed, q0, q_range):
    """시행별 비교 조건. 같은 (seed, band, trial)이면 후보가 달라도 같은 값을 쓴다 (SPEC 6절 6항)."""
    rng = np.random.default_rng([seed, case["band"], case["trial"]])
    static = rng.uniform(*ROBOT_STATIC_MU)
    dynamic = min(rng.uniform(*ROBOT_DYNAMIC_MU), static)   # make_consistent: 동마찰 ≤ 정마찰
    q = np.clip(q0 + rng.uniform(-JOINT_POS_RAD, JOINT_POS_RAD, 12), q_range[:, 0], q_range[:, 1])
    return dict(hip_delay=int(rng.integers(0, 5)), knee_delay=int(rng.integers(0, 5)),
                friction_static=float(static), friction_dynamic=float(dynamic),
                mu_ground=float(dynamic * GROUND_DYNAMIC_MU),
                mass_delta_kg=float(rng.uniform(*MASS_DELTA_KG)),
                com_dx=float(rng.uniform(*COM_RANGE_M[0])), com_dy=float(rng.uniform(*COM_RANGE_M[1])),
                com_dz=float(rng.uniform(*COM_RANGE_M[2])),
                q=q.tolist(), dq=rng.uniform(-JOINT_VEL_RAD_S, JOINT_VEL_RAD_S, 12).tolist())


def set_friction_mode(conds, mode):
    """MuJoCo는 마찰계수가 하나다. dynamic(기본): 실효 = 로봇 운동 × 지면 운동(0.7).
    static(진단용): 실효 = 로봇 정지 × 지면 정지(0.8), PhysX가 미끄러지기 전까지 쓰는 값에 맞춘다."""
    for k in conds:
        if mode == "static":
            k["mu_scale"] = k["friction_static"] * GROUND_STATIC_MU / GROUND_DYNAMIC_MU
        else:
            k["mu_scale"] = k["friction_dynamic"]
        k["mu_ground"] = k["mu_scale"] * GROUND_DYNAMIC_MU


_W = {}


def trim_shins(model, trim_m):
    """진단용: 정강이 캡슐의 위 끝은 두고 아래 끝만 trim_m 줄인다. 원본 형상은 캡슐 끝이 발 구보다 1.8 mm 밖으로 나온다."""
    import mujoco
    for leg in LEGS:
        g = model.geom(f"{leg}_lleg_0")
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, g.quat)
        g.size[1] -= trim_m / 2
        g.pos += R.reshape(3, 3) @ np.array([0.0, 0.0, trim_m / 2])


def _init_worker(scene, policy, shin_trim_m=0.0):
    import mujoco
    import torch
    torch.set_num_threads(1)
    sys.path[:0] = [str(HERE), str(RL_DIR)]
    from policy_io import PolicyIO
    model = mujoco.MjModel.from_xml_path(str(scene))
    if shin_trim_m:
        trim_shins(model, shin_trim_m)
    io = PolicyIO(model, Path(policy), rng=np.random.default_rng(0))
    body = model.body("body").id
    world = model.body_rootid[model.geom_bodyid] != body
    _W.update(mujoco=mujoco, model=model, io=io, body=body, world=world, contacts=LinkContacts(model),
              feet=[model.geom(f"{leg}_foot_0").id for leg in LEGS],
              base=dict(mass=model.body_mass[body], ipos=model.body_ipos[body].copy(),
                        inertia=model.body_inertia[body].copy(), friction=model.geom_friction.copy(),
                        priority=model.geom_priority.copy()))


def _apply(cond):
    """원래 물성으로 되돌린 뒤 이번 시행의 편차를 적용한다."""
    m, b, base, mujoco = _W["model"], _W["body"], _W["base"], _W["mujoco"]
    mass = base["mass"] + cond["mass_delta_kg"]
    m.body_mass[b] = mass
    m.body_inertia[b] = base["inertia"] * mass / base["mass"]    # Lab recompute_inertia: 질량비로 축척
    m.body_ipos[b] = base["ipos"] + (cond["com_dx"], cond["com_dy"], cond["com_dz"])
    # Isaac 실효 마찰 = 로봇 계수 × 표면 계수(multiply). 환경 geom에 우선순위를 주고 표면 계수에 로봇 계수를 곱한다.
    m.geom_friction[:] = base["friction"]
    m.geom_priority[:] = base["priority"]
    m.geom_priority[_W["world"]] = 1
    m.geom_friction[_W["world"], 0] *= cond.get("mu_scale", cond["friction_dynamic"])
    mujoco.mj_setConst(m, _W["io"].data)


def _touched(model, data, link_of, link):
    """link와 닿은 환경 geom 중 법선력이 가장 큰 것의 이름."""
    import mujoco
    best, name, f6 = 0.0, None, np.empty(6)
    for i in range(data.ncon):
        g1, g2 = data.contact.geom[i]
        if link_of[g1] == link and link_of[g2] < 0:
            other = g2
        elif link_of[g2] == link and link_of[g1] < 0:
            other = g1
        else:
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        if f6[0] > best:
            best, name = f6[0], model.geom(other).name or f"geom{other}"
    return name


def _heading(data, body):
    R = data.xmat[body]
    return math.atan2(R[3], R[0])


def run_trial(job):
    from spot_metrics import tracking_metrics
    case, cond, point_z = job
    m, io, mujoco, body = _W["model"], _W["io"], _W["mujoco"], _W["body"]
    contacts, feet = _W["contacts"], _W["feet"]
    import spawn
    _apply(cond)
    z = spawn.spawn_root_z(case["x"], case["y"], point_z)
    yaw = case["yaw"]
    io.reset(delays=(cond["hip_delay"], cond["knee_delay"]), q=cond["q"], dq=cond["dq"],
             root_pose=(case["x"], case["y"], z, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)))
    data = io.data
    command = (case["vx"], case["vy"], case["wz"])
    history = deque(maxlen=CONTACT_HISTORY)
    first = {"link": None, "step": None, "geom": None}
    state = {"step": 0}

    def record(model, d):
        force = contacts.update(model, d)
        norm = np.linalg.norm(force, axis=1)
        history.append(norm[:FOOT0].copy())
        if first["link"] is None and (norm[:FOOT0] > CONTACT_N).any():
            link = int(np.argmax(norm[:FOOT0]))
            first.update(link=LINKS[link], step=state["step"], geom=_touched(model, d, contacts.link_of, link))

    start = (*data.qpos[:2], _heading(data, body))
    prev = np.array(data.qpos[:2])
    samples = np.empty((EPISODE_STEPS, 14))
    v6 = np.empty(6)
    reason = None
    for step in range(EPISODE_STEPS):
        state["step"] = step
        obs = io.step(command, on_substep=record)[0]
        pos = np.array(data.qpos[:2])
        tilt = math.degrees(math.acos(min(max(-float(obs[8]), -1.0), 1.0)))
        foot_force = np.linalg.norm(contacts.force[FOOT0:], axis=1)
        speed = np.full(4, np.nan)
        for k, g in enumerate(feet):
            if foot_force[k] > CONTACT_N:
                mujoco.mj_objectVelocity(m, data, mujoco.mjtObj.mjOBJ_GEOM, g, v6, 0)
                speed[k] = math.hypot(v6[3], v6[4])
        samples[step] = (*pos, _heading(data, body), tilt, *command, obs[0], obs[1], obs[5], *speed)
        # 동시 종료 우선순위: fell_through > body_contact > terrain_out_of_bounds > time_out (SPEC 6절)
        if data.qpos[2] < MIN_Z_M:
            reason = "fell_through"
        elif any((h > CONTACT_N).any() for h in history):
            reason = "body_contact"
        elif abs(pos[0]) > MAP_LIMIT_M or abs(pos[1]) > MAP_LIMIT_M:
            reason = "terrain_out_of_bounds"
        elif step == EPISODE_STEPS - 1:
            reason = "time_out"
        if reason:
            break
    n = step + 1
    s = samples[:n]
    distance = float(np.linalg.norm(np.diff(np.vstack((prev, s[:, :2])), axis=0), axis=1).sum())
    xy_err = np.hypot(s[:, 7] - s[:, 4], s[:, 8] - s[:, 5])
    yaw_err = np.abs(s[:, 9] - s[:, 6])
    slip = s[:, 10:][np.isfinite(s[:, 10:])]
    row = dict(case, reason=reason, seconds=n * STEP_S, distance_m=distance,
               error_xy=float(xy_err.mean()), error_yaw=float(yaw_err.mean()), tilt_deg=float(s[:, 3].mean()),
               slip_mps=float(slip.mean()) if slip.size else None, reward=None,
               first_contact_link=first["link"],
               first_contact_s=None if first["step"] is None else (first["step"] + 1) * STEP_S,
               first_contact_geom=first["geom"],               # 첫 종료 대상 접촉의 상대 환경 geom (terrain, Rock_00 …)
               end_x=float(s[-1, 0]), end_y=float(s[-1, 1]),   # 종료 시점 몸통 map 위치 (실패 지도용)
               **{k: v for k, v in cond.items() if k not in ("q", "dq")})
    row["success"] = reason == "time_out" and row["error_xy"] <= SUCCESS_XY and row["error_yaw"] <= SUCCESS_YAW
    metrics, _ = tracking_metrics(s, start, STEP_S)
    row.update(metrics)
    return row


def summarize(rows):
    def pct(test):
        return 100 * sum(map(test, rows)) / len(rows)

    def mean(key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(values)) if values else None

    return dict(trials=len(rows), success_pct=pct(lambda r: r["success"]),
                survival_pct=pct(lambda r: r["reason"] == "time_out"),
                contact_pct=pct(lambda r: r["reason"] == "body_contact"),
                fall_through_pct=pct(lambda r: r["reason"] == "fell_through"),
                outside_pct=pct(lambda r: r["reason"] == "terrain_out_of_bounds"),
                **{k: mean(k) for k in ("seconds", "distance_m", "error_xy", "error_yaw", "tilt_deg", "slip_mps",
                                        "bias_vx", "bias_vy", "bias_wz")})


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def _git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def main():
    parser = argparse.ArgumentParser(description="PostFire MuJoCo Spot 평가 (Isaac spot_evaluation과 같은 배정)")
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--trials", type=int, default=100, help="경사 구간당 시행 수")
    parser.add_argument("--seed", type=int, default=116)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (mp.cpu_count() or 2) - 1)))
    parser.add_argument("--limit", type=int, help="앞에서 N건만 실행 (점검용)")
    parser.add_argument("--cases-only", action="store_true", help="cases.csv만 쓰고 끝낸다 (Isaac 배정 대조용)")
    parser.add_argument("--shin-trim-mm", type=float, default=0.0,
                        help="진단용: 정강이 캡슐 아래 끝을 줄인다 (기본 0 = 원본 형상)")
    parser.add_argument("--bands", type=int, nargs="+", default=list(BANDS),
                        help="경사 구간 상한(°). 각 구간은 상한−1 ~ 상한 (기본 15 20 = Isaac 평가)")
    parser.add_argument("--cmd-scale", type=float, default=1.0,
                        help="진단용: 다섯 명령의 vx·vy·wz 배율 (Isaac 커리큘럼 800 iter는 1.2)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="진단용(7번 민감도): 시행 조건 하나를 모든 시행에 고정. 예: friction_dynamic=1.0, "
                             "mass_delta_kg=0, hip_delay=0. 나머지 조건은 기본 추출값 그대로")
    parser.add_argument("--friction", choices=("dynamic", "static"), default="dynamic",
                        help="진단용: MuJoCo 단일 마찰계수 기준 (static = Isaac 정지마찰에 맞춤)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    import mujoco
    import spawn
    points = [dict(p) for p in spawn.spawn_points()]
    bands = tuple(args.bands)
    cases = scenarios(points, args.trials, args.seed, bands, args.cmd_scale)
    out = args.out or HERE / "results" / datetime.now().strftime("eval_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "cases.csv", cases)
    if args.cases_only:
        print(f"[배정] {len(cases)}건 → {out / 'cases.csv'}")
        return
    if args.limit:
        cases = cases[:args.limit]

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    from policy_io import JOINT_NAMES
    joints = [model.joint(name).id for name in JOINT_NAMES]
    q0 = model.key_qpos[model.key("home").id, model.jnt_qposadr[joints]]
    conds = [conditions(c, args.seed, q0, model.jnt_range[joints]) for c in cases]
    for item in args.set:
        key, value = item.split("=", 1)
        if key not in conds[0] or key in ("q", "dq", "mu_ground"):
            raise SystemExit(f"--set: 고정할 수 없는 키 {key}")
        for k in conds:
            k[key] = int(value) if key.endswith("_delay") else float(value)
            k["friction_static"] = max(k["friction_static"], k["friction_dynamic"])   # make_consistent 유지
    if args.friction == "static" or args.set:
        set_friction_mode(conds, args.friction)
    (out / "conditions.json").write_text(json.dumps(
        [dict(band=c["band"], trial=c["trial"], **k) for c, k in zip(cases, conds)], indent=1))

    jobs = [(c, k, points[c["spawn"]]["z"]) for c, k in zip(cases, conds)]
    print(f"[평가] {len(jobs)}건 · 작업자 {args.workers} → {out}", flush=True)
    began = time.time()
    rows = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init_worker, initargs=(str(args.scene), str(args.policy), args.shin_trim_mm / 1000)) as pool:
        for row in pool.imap_unordered(run_trial, jobs):
            rows.append(row)
            if len(rows) % 10 == 0 or len(rows) == len(jobs):
                print(f"  {len(rows)}/{len(jobs)} ({time.time() - began:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["band"], r["trial"]))
    write_csv(out / "trials.csv", rows)

    summary = [dict(band=b, **summarize([r for r in rows if b == "all" or r["band"] == b]))
               for b in (*bands, "all") if b == "all" or any(r["band"] == b for r in rows)]
    write_csv(out / "summary.csv", summary)
    by_command = [dict(band=b, command=c, **summarize(sel))
                  for b in bands for c in COMMAND_NAMES
                  if (sel := [r for r in rows if r["band"] == b and r["command"] == c])]
    write_csv(out / "command_summary.csv", by_command)

    import torch
    meta = dict(created=datetime.now().isoformat(timespec="seconds"), elapsed_s=round(time.time() - began, 1),
                git_head=_git_head(), args={k: str(v) for k, v in vars(args).items()},
                versions=dict(python=platform.python_version(), mujoco=mujoco.__version__,
                              numpy=np.__version__, torch=torch.__version__),
                scene_meta=json.loads((args.scene.parent / "scene_meta.json").read_text())
                if (args.scene.parent / "scene_meta.json").exists() else None,
                approximations=dict(
                    friction="환경 geom priority=1, 마찰 = 표면 운동마찰 × 로봇 운동마찰 계수 (Isaac multiply 근사)",
                    contacts="contacts.LinkContacts 합산 + evaluate 판정: 최근 3 물리 표본 중 종료 대상 링크 1 N 초과",
                    reward="evaluate.py에서는 계산 안 함 (rewards.py로 별도 집계)",
                    shin_trim_mm=args.shin_trim_mm))
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    for s in summary:
        print(f"[{s['band']}] 성공 {s['success_pct']:.1f}% · 생존 {s['survival_pct']:.1f}% · 접촉 {s['contact_pct']:.1f}% "
              f"· 이탈 {s['outside_pct']:.1f}% · 추락 {s['fall_through_pct']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
