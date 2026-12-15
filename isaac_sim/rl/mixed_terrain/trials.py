"""혼합 지형용 150회 모델 두 개 또는 공개 Vision 원본과 출발 자세를 검증하고 결과를 집계한다.
같은 타일과 방향을 한 쌍으로 묶고 자동 초기화 이후의 기록은 받지 않는다.
앱을 띄우지 않고 CPU에서 모델과 입력 파일을 점검할 수 있다.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from compare_blind_rough_flat import COMMANDS, policies

RL = Path(__file__).resolve().parents[1]
ROBOT = RL / ".assets/spot_stowed_rake_lower.usda"
ORIGINAL = Path.home() / "Documents/Fire_Digger_공유/Spot_Vision_평지/v4.0.0/spot_vision.pt"
LOG = Path.home() / "fire_digger_rl_logs/rsl_rl/spot_postfire"
RUNS = {
    "blind": LOG / "2026-12-14_17-06-12_blind_rough_flat_o30v480_",
    "vision": LOG / "2026-12-14_17-39-36_spot_vision_flat_xpf90sh9",
}
SEED = 116
STEPS = 150
DT = 0.02
ROBOT_FRICTION = (1., 1.)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def batches(world, mode):
    """한 번에 타일당 한 대만 놓는다. 방향 순서가 모델마다 달라지지 않게 정렬한다."""
    meta = read(world / "terrain_meta.json")
    if (meta["origin_x"], meta["origin_y"], meta["shape"], meta["resolution"],
            meta["tile_size_m"], meta["limit_from_center_m"]) != (-50, -50, [2001, 2001], .05, 10, 4):
        raise ValueError("100m 혼합 지형 규격 불일치")
    with (world / "tiles.csv").open(encoding="utf-8-sig", newline="") as f:
        tiles = {r["tile"]: r for r in csv.DictReader(f)}
    poses = read(world / "spawn_poses.json")["poses"]
    lookup = {(p["tile"], p["relative_yaw_deg"]): p for p in poses}
    if len(tiles) != 100 or len(poses) != len(lookup) or len(lookup) != 800:
        raise ValueError("타일 또는 방향 중복·누락")
    if mode not in ("pilot", "full"):
        raise ValueError(mode)
    groups = []
    for angle in ([0] if mode == "pilot" else range(0, 360, 45)):
        rows = []
        for name, tile in sorted(tiles.items()):
            if mode == "pilot" and int(tile["level"]) > 2:
                continue
            p = lookup[name, angle]
            center = [float(tile["x_m"]), float(tile["y_m"])]
            xyz, q = p["xyz_m"], p["quat_wxyz"]
            if (len(xyz) != 3 or len(q) != 4 or not all(map(math.isfinite, xyz + q + center))
                    or math.dist(center, xyz[:2]) > .25 or max(map(abs, center)) > 45
                    or abs(math.hypot(*q)-1) > 1e-6 or p["kind"] != tile["kind"]
                    or p["level"] != int(tile["level"])):
                raise ValueError(f"출발 자세 오류 {name}, {angle}°")
            rows.append(dict(case=f"{name}_{angle:03d}", tile=name, level=p["level"], kind=p["kind"],
                             angle=angle, point_id=p["point_id"], center=center, pose=xyz + q))
        if len(rows) != (20 if mode == "pilot" else 100):
            raise ValueError("시험 구역 수 불일치")
        groups.append(rows)
    return groups


def fingerprint(world, mode, original=False):
    manifest = next(r for r in read(world.parent / "verification.json") if r["world"] == world.name)
    for name, expected in manifest["sha256"].items():
        if sha(world / name) != expected:
            raise ValueError(f"검증본과 다른 파일 {world / name}")
    split = read(world / "tile_colliders.json")
    if (split["source"] != manifest["sha256"]["collision_mesh.usd"] or split["tiles"] != 100
            or split["usd"] != sha(world / "tile_colliders.usd")):
        raise ValueError("분할 충돌 메시 검증 실패")
    files = [ROBOT, ROBOT.parent / "spot.usd", ROBOT.parent / "spot_with_arm.usd"]
    if original:
        if world.name != "validation_2116" or mode != "full":
            raise ValueError("공개 Vision 원본은 2116 전체 평가 전용입니다.")
        files.append(ORIGINAL)
    for key, run in (() if original else RUNS.items()):
        status = read(run / "run_status.json")
        if (status["phase"] != "completed" or not status["load_support"]
                or 150 not in status["comparison_steps"] or bool(status.get("vision")) != (key == "vision")
                or Path(status["robot"]).resolve() != ROBOT):
            raise ValueError(f"모델 설정 불일치 {run}")
        files.extend((run / "model_149.pt", run / "run_status.json"))
    plan = dict(world=str(world), mode=mode, seed=SEED, steps=STEPS, dt=DT, commands=[list(c) for c in COMMANDS],
                map_hashes=manifest["sha256"], hashes={str(f): sha(f) for f in files},
                colliders=split, robot_friction=list(ROBOT_FRICTION), groups=batches(world, mode))
    if original:
        plan["original"] = True
    return plan


def actor(key, device):
    if key == "original":
        import torch
        return torch.jit.load(str(ORIGINAL), map_location=device).eval()
    label, net = next(policies(RUNS[key], device, fixed150=True))
    if label != "step_150":
        raise ValueError(label)
    return net


def check(plan):
    import torch

    with torch.inference_mode():
        models = [("original", 235)] if plan.get("original") else [("blind", 48), ("vision", 235)]
        for key, width in models:
            net = actor(key, "cpu")
            sample = torch.randn(len(plan["groups"][0]), width, generator=torch.Generator().manual_seed(SEED))
            actions = net(sample)
            if actions.shape != (len(sample), 12) or not torch.isfinite(actions).all():
                raise ValueError(f"{key} 정책 출력 오류")
            print(f"[CPU 확인] {key} · 입력 {width} · 출력 {tuple(actions.shape)}")
    print(f"[입력 확인] {plan['world']} · 정책당 {sum(map(len,plan['groups']))}건", flush=True)


def summarize(folder, plan):
    cases = [c for group in plan["groups"] for c in group]
    results, stats, commands = {}, [], []
    for key in (["original"] if plan.get("original") else RUNS):
        rows = read(folder / f"{key}.json")
        if [r["case"] for r in rows] != [c["case"] for c in cases]:
            raise ValueError(f"{key} 시험 순서 또는 개수 불일치")
        results[key] = rows
        table(folder / f"{key}.csv", rows)
        remaining = len(rows)
        for name, *_ in COMMANDS:
            failed = [r for r in rows if r["command"] == name]
            commands.append(dict(policy=key, command=name, started=remaining,
                                 completed=remaining-len(failed), failed=len(failed),
                                 first_step_contact=sum(r["step"] == 1 and "body_contact" in r["reason"]
                                                        for r in failed),
                                 body_contact=sum("body_contact" in r["reason"] for r in failed),
                                 tile_exit=sum("tile_exit" in r["reason"] for r in failed),
                                 map_exit=sum("map_exit" in r["reason"] for r in failed)))
            remaining -= len(failed)
        if remaining != sum(r["completed"] for r in rows):
            raise ValueError(f"{key} 구간별 종료 수 불일치")
        for field in ("all", "level", "kind", "angle"):
            values = ["all"] if field == "all" else sorted({r[field] for r in rows})
            for value in values:
                part = [r for r in rows if field == "all" or r[field] == value]
                completed = sum(r["completed"] for r in part)
                stats.append(dict(policy=key, group=field, value=value, trials=len(part), completed=completed,
                                  no_foot_contact=sum(r["first_foot_step"] is None for r in part),
                                  percent=round(100*completed/len(part), 2),
                                  first_step_contact=sum(r["step"] == 1 and "body_contact" in r["reason"] for r in part),
                                  stand_failed=sum(r["command"] == "stand" for r in part),
                                  **{k: sum(k in r["reason"] for r in part) for k in
                                     ("body_contact","tile_exit","map_exit","fell_through","time_out")},
                                  error_xy_mps=mean(r["error_xy_mps"] for r in part),
                                  error_yaw_radps=mean(r["error_yaw_radps"] for r in part)))
        print(f"[{key} 완주] {sum(r['completed'] for r in rows)}/{len(rows)}")
    if not plan.get("original"):
        pairs = []
        for a, b in zip(results["blind"], results["vision"], strict=True):
            pairs.append(dict(case=a["case"], kind=a["kind"], blind=a["reason"], vision=b["reason"],
                              blind_step=a["step"], vision_step=b["step"]))
        table(folder / "paired.csv", pairs)
    table(folder / "commands.csv", commands)
    table(folder / "summary.csv", stats)
    print(f"[비교 완료] {folder / 'summary.csv'}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "prepare", "report"])
    parser.add_argument("world", type=Path)
    parser.add_argument("mode", choices=["pilot", "full"])
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--original", action="store_true")
    args = parser.parse_args()
    plan = fingerprint(args.world.resolve(), args.mode, args.original)
    if args.action == "report":
        if plan != read(args.folder / "plan.json"):
            raise ValueError("평가 입력 변경")
        summarize(args.folder, plan)
    else:
        check(plan)
        if args.action == "prepare":
            write(args.folder / "plan.json", plan)
