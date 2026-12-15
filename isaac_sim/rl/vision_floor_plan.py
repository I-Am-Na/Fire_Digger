"""Spot Vision 원본·평활화 지면 대조 실험 및 Smooth 단독 시험을 준비한다.
두 실행기가 같은 78개 좌표와 중심 기준 8방향을 사용하고 장애물 횡단은 따로 배정한다.
학습 앱을 시작하지 않고 모델과 맵, 명령, 출발 조건을 검증한다.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

RL = Path(__file__).resolve().parent
RUN = Path.home() / "fire_digger_rl_logs/rsl_rl/spot_postfire/2026-12-14_17-39-36_spot_vision_flat_xpf90sh9"
ROBOT = RL / ".assets/spot_stowed_rake_lower.usda"
MAPS = {"refined": RL.parent / "postfire_world_refined",
        "smooth": RL.parent / "postfire_world_refined_smooth"}
SEED = 116
COUNT = 78
FILES = ("terrain_height.npy", "spawn_points.json", "terrain_meta.json", "collision_mesh.usd",
         "litter_collision.usd", "world_gt.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprints():
    paths = [RUN/"model_149.pt", RUN/"run_status.json", ROBOT, ROBOT.parent/"spot.usd",
             ROBOT.parent/"spot_with_arm.usd"] + [p/name for p in MAPS.values() for name in FILES]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def make_plan():
    import torch
    import imageio_ffmpeg
    from compare_blind_rough_flat import COMMANDS, policies

    imageio_ffmpeg.get_ffmpeg_exe()
    status = read(RUN/"run_status.json")
    check(status["phase"] == "completed" and status["vision"] and status["load_support"]
          and Path(status["robot"]).resolve() == ROBOT.resolve(), "Vision 하중 지지 모델 설정 불일치")
    label, actor = next(policies(RUN, "cpu", fixed150=True))
    with torch.inference_mode():
        output = actor(torch.zeros((COUNT, 235)))
    check(label == "step_150" and output.shape == (COUNT, 12) and torch.isfinite(output).all()
          and all(torch.isfinite(v).all() for v in actor.parameters()), "Vision 150회 정책 로드 오류")
    check(len(COMMANDS) == 6, "18초 명령 시험 구성이 바뀌었습니다.")
    return dict(seed=SEED, model=str(RUN/"model_149.pt"), files=fingerprints(),
                commands=COMMANDS, steps_per_command=150, obstacle_steps=600, batches=floor_batches(MAPS))


def floor_batches(paths):
    """Smooth 단독 시험에는 Refined 맵과 과거 체크포인트를 요구하지 않는다."""
    from spot_terrain_evaluation import obstacle_scenarios

    maps = {}
    for key, path in paths.items():
        meta = read(path/"terrain_meta.json")
        h = np.load(path/"terrain_height.npy")
        check(list(h.shape) == meta["shape"] and np.isfinite(h).all() and
              meta["origin_x"] == meta["origin_y"] == -10 and
              all(math.isclose((n-1)*meta["resolution"], 20) for n in h.shape), f"{key} 높이맵 오류")
        pts = read(path/"spawn_points.json")["points"]
        check(len(pts) == COUNT, "출발점 개수 불일치")
        for p in pts:
            i, j = (round((p[k]+10)/meta["resolution"]) for k in ("x", "y"))
            check(abs(float(h[j, i])-p["z"]) < .001, "스폰 높이 불일치")
        maps[key] = pts
    points = maps.get("refined", maps["smooth"])
    coords = [(p["x"], p["y"]) for p in points]
    check(len(set(coords)) == COUNT and coords == [(p["x"], p["y"]) for p in maps["smooth"]],
          "두 맵의 출발 좌표 또는 순서가 다릅니다.")
    gt = read(paths["smooth"]/"world_gt.json")
    if "refined" in paths:
        other = read(paths["refined"]/"world_gt.json")
        check(all(gt[g] == other[g] for g in ("rocks", "logs", "litter", "stumps")), "장애물 배치 불일치")
    batches = {}
    for angle in range(0, 360, 45):
        rows = []
        for i, (x, y) in enumerate(coords):
            rows.append(dict(spawn=i, x=x, y=y, direction=angle,
                             yaw=math.atan2(-y, -x)+math.radians(angle), vx=0., vy=0., wz=0.))
        batches[f"yaw_{angle:03}"] = rows
    targets = obstacle_scenarios(points, gt, COUNT, SEED, 9.4)
    unique = {}
    for case in targets:
        unique.setdefault((case["spawn"], case["obstacle_id"]), case)
    batches["obstacles"] = list(unique.values())
    for label, rows in batches.items():
        for i, r in enumerate(rows):
            r.update(id=f"{label}_{i:03}", env_id=i,
                     refined_deg=points[r["spawn"]]["max_slope_deg"] if "refined" in maps else None,
                     smooth_deg=maps["smooth"][r["spawn"]]["max_slope_deg"])
    return batches


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plan = make_plan()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        check(not (args.output/"plan.json").exists(), "기존 결과 보호")
        save(args.output/"plan.json", plan)
    print(f"[준비 완료] Vision model_149.pt · 맵당 {COUNT} × 8 = {COUNT*8}건"
          f" · 별도 장애물 {len(plan['batches']['obstacles'])}건 · 시드 {SEED}")
