"""2단계 진단 6번: 원본 정책 시행을 rewards.Rewards로 정책 스텝마다 기록해 실패 직전·정상 보행·미끄러짐 구간의 보상 항목을 비교한다.
evaluate.py의 작업자 초기화·물성 적용과 diag_failure_map.py의 출발점 배정을 그대로 쓰고, 종료는 contacts.ContactJudge(공통 판정)를 따른다.
결과: results/<run>/{trials.csv, steps.npz, meta.json}. steps.npz는 시행별 [스텝, 14항] 기여(가중값 × 0.02 s)와 몸통 위치다.
"""

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "rl")]
import diag_failure_map as dm  # noqa: E402
import evaluate as ev  # noqa: E402
import spawn  # noqa: E402
from rewards import WEIGHTS  # noqa: E402

TERMS = tuple(WEIGHTS)
_M = {}


def _init(scene, policy, profiles):
    ev._init_worker(scene, policy, 0.0)
    from rewards import Rewards
    _M.update({p: Rewards(ev._W["io"], profile=p) for p in profiles})


def run(job):
    case, cond, point_z, profile = job
    io, meter = ev._W["io"], _M[profile]
    ev._apply(cond)
    z, yaw = spawn.spawn_root_z(case["x"], case["y"], point_z), case["yaw"]
    io.reset(delays=(cond["hip_delay"], cond["knee_delay"]), q=cond["q"], dq=cond["dq"],
             root_pose=(case["x"], case["y"], z, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)))
    meter.reset()
    command = (case["vx"], case["vy"], case["wz"])
    contrib, xyz, result = [], [], None
    while result is None or result.reason is None:
        obs = io.step(command, on_substep=meter.update)
        result = meter.step(obs)
        contrib.append([result.contribution[t] for t in TERMS])
        xyz.append(io.data.qpos[:3].copy())
    return dict(case, profile=profile, reason=result.reason, steps=len(contrib),
                mu_ground=cond.get("mu_ground")), np.asarray(contrib, np.float32), np.asarray(xyz, np.float32)


def main():
    parser = argparse.ArgumentParser(description="2단계 진단 6번: 정책 스텝별 보상 항목 기록")
    parser.add_argument("--profiles", nargs="+", default=["spot", "rough"], choices=("spot", "tracking", "rough"))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=116)
    parser.add_argument("--friction", choices=("dynamic", "static"), default="static")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (mp.cpu_count() or 2) - 1)))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    import mujoco
    points = [dict(p) for p in spawn.spawn_points()]
    cases = dm.cases_all_points(points, args.repeats, args.seed)
    model = mujoco.MjModel.from_xml_path(str(ev.SCENE))
    from policy_io import JOINT_NAMES
    joints = [model.joint(n).id for n in JOINT_NAMES]
    q0 = model.key_qpos[model.key("home").id, model.jnt_qposadr[joints]]
    conds = [ev.conditions(c, args.seed, q0, model.jnt_range[joints]) for c in cases]
    ev.set_friction_mode(conds, args.friction)
    jobs = [(c, k, points[c["spawn"]]["z"], p) for p in args.profiles for c, k in zip(cases, conds)]
    out = args.out or HERE / "results" / datetime.now().strftime("diag6_rewards_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    print(f"[보상 기록] {len(jobs)}건 · 작업자 {args.workers} → {out}", flush=True)
    began, rows, arrays = time.time(), [], {}
    with mp.get_context("spawn").Pool(args.workers, initializer=_init,
                                      initargs=(str(ev.SCENE), str(ev.POLICY), tuple(args.profiles))) as pool:
        for row, contrib, xyz in pool.imap_unordered(run, jobs, chunksize=4):
            key = f'{row["profile"]}_{row["trial"]}'
            arrays[f"c_{key}"], arrays[f"p_{key}"] = contrib, xyz
            rows.append(row)
            if len(rows) % 100 == 0 or len(rows) == len(jobs):
                print(f"  {len(rows)}/{len(jobs)} ({time.time() - began:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["profile"], r["trial"]))
    ev.write_csv(out / "trials.csv", rows)
    np.savez_compressed(out / "steps.npz", terms=np.array(TERMS), **arrays)
    (out / "meta.json").write_text(json.dumps(dict(
        created=datetime.now().isoformat(timespec="seconds"), elapsed_s=round(time.time() - began, 1),
        args={k: str(v) for k, v in vars(args).items()}, terms=TERMS,
        note="기여 = 원값 × 가중치 × 0.02 s (rewards.RewardStep.contribution). 종료는 ContactJudge 공통 판정."),
        ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
