"""10×20 공개 Vision 기반 3,000회 저장본을 PostFireWorld에서 시험한다.
기본은 전체 장면이다. 스폰 대조 평가만 기존 277건 완주 시험의 합본 메시를 사용한다.
v2 보행 시험은 통나무와 그루터기를 제외하고 네 발에 맞춰 스폰한다.
화면 재생은 한 대만 사용하며 전체 평가에서는 첫 종료 전까지의 궤적을 보존한다.
야간 평가에서는 실행 계획에 기록한 후보 모델을 로드한다.
"""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np

from vision_floor_plan import COUNT, FILES, MAPS, ROBOT, SEED, check, floor_batches, read, save
from vision_floor_worker import floor_config, rollout

WORLD = MAPS["smooth"]
SOURCE = WORLD / "Spot_STEP2_refined_smooth.usdc"
SCENE = Path(__file__).with_name("postfire_smooth_scene.usda")
WALK = WORLD.with_name("postfire_world_refined_smooth_v2") / "walk"
WALK_SOURCE = WALK.parent / "Spot_STEP2_refined_smooth_v2.usdc"
WALK_SCENE = Path(__file__).with_name("postfire_smooth_v2_walk.usda")
WALK_DEMO = ("yaw_225_014", "yaw_315_004", "yaw_270_058", "obstacles_003", "obstacles_000")
RUN = Path.home() / "fire_digger_rl_logs/rsl_rl/spot_vision_rough/20261215_120810_train_Wlp8qwhx"
MODEL = RUN / "model_2999.pt"
BASELINE = RUN.parent / "20261215_135325_smooth3000_GRjabsNF"
DIGEST = "f28d2ba350437bba491ff33b972de54242c75f531c42e447be6b7318370f2a50"
DEMO = ("yaw_000_000", "yaw_000_031", "obstacles_005", "obstacles_015")


def prepare(ids, spawn_test=None, walk=False):
    from compare_blind_rough_flat import COMMANDS
    check(not (walk and spawn_test), "v2 보행과 기존 스폰 대조 시험은 별도 실행")
    world, source, scene = (WALK, WALK_SOURCE, WALK_SCENE) if walk else (WORLD, SOURCE, SCENE)
    status = read(RUN / "run_status.json")
    check(status["phase"] == "completed" and status["final"] == 3000 and status["vision"]
          and status["load_support"] and Path(status["robot"]) == ROBOT, "학습 기록 불일치")
    paths = [MODEL, ROBOT, ROBOT.parent/"spot.usd", ROBOT.parent/"spot_with_arm.usd",
             *(world/name for name in FILES)]
    if spawn_test != "mesh":
        paths.extend([source, scene])
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    check(hashes[str(MODEL)] == DIGEST, "3,000회 모델 해시 오류")
    check(hashes[str(ROBOT)] == status["hashes"][str(ROBOT)], "장착 로봇 변경 감지")
    batches = floor_batches({"smooth": world})
    targets = 23 if walk else 33
    if walk:
        gt = read(world/"world_gt.json")
        check(not gt["logs"] and not gt["stumps"] and len(gt["rocks"]) == 8 and
              all(c["obstacle_kind"] == "rocks" for c in batches["obstacles"]), "v2 보행 대상 오류")
    lookup = {r["id"]: r for rows in batches.values() for r in rows}
    check(len(lookup) == COUNT*8+targets and len(batches["obstacles"]) == targets, "시험 구성 확인 필요")
    for key in ids:
        check(key in lookup, f"시험 ID 확인 필요 {key}")
    plan = dict(seed=SEED, model=str(MODEL), world=str(world), files=hashes, commands=COMMANDS,
                steps_per_command=150, obstacle_steps=600, batches=batches)
    if spawn_test != "mesh":
        plan["scene"] = str(source)
    if walk:
        plan.update(variant="v2_walk", excluded=["Logs", "Stumps"], scene_layer=str(scene))
    if spawn_test or walk:
        from smooth_spawn import attach
        attach(plan, BASELINE if spawn_test == "mesh" else None)
    return plan, [lookup[k] for k in ids]


def check_scene(walk=False):
    """시뮬레이터 없이 실제 임포트 위치에 장면을 합성해 충돌과 센서 경로를 검사한다."""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateInMemory()
    parent = stage.DefinePrim("/World/ground/terrain", "Xform")
    parent.GetReferences().AddReference(str(WALK_SCENE if walk else SCENE))
    world = parent.GetChild("PostFireWorld")
    scan = parent.GetChild("Scan").GetChild("CollisionMesh")
    check(scan.IsA(UsdGeom.Mesh) and not scan.HasAPI(UsdPhysics.CollisionAPI)
          and UsdGeom.Imageable(scan).ComputeVisibility() == "invisible", "스캔 메시 중복 충돌 또는 표시 오류")
    colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    check(len(colliders) == (11 if walk else 27) and all(p.GetPath().HasPrefix(world.GetPath()) and
          UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() for p in colliders), "전체 장면 충돌체 오류")
    for key, count in (("Rocks", 8), ("Logs", 8), ("Stumps", 8), ("Litter", 2), ("Embers", 8)):
        if walk and key in ("Logs", "Stumps"):
            check(not world.GetChild(key).IsActive(), f"보행 장면에 {key} 잔존")
            continue
        check(len(world.GetChild(key).GetChildren()) == count, f"장면 구성 확인 필요 {key}")
    terrain = world.GetChild("Terrain")
    points = np.asarray(UsdGeom.Mesh(terrain).GetPointsAttr().Get())
    check(UsdGeom.Imageable(terrain).ComputeVisibility() == "inherited" and
          np.array_equal(points, np.asarray(UsdGeom.Mesh(scan).GetPointsAttr().Get())[:len(points)]),
          "시각 지형과 높이 센서 불일치")
    if walk:
        # 센서 삼각형이 정확히 지형과 여덟 돌로만 구성되는지 좌표와 인덱스를 대조한다.
        vertices = np.asarray(scan.GetAttribute("points").Get())
        indices = np.asarray(scan.GetAttribute("faceVertexIndices").Get())
        offset = start = 0
        for p in [terrain] + [r.GetChild("Collider") for r in world.GetChild("Rocks").GetChildren()]:
            transform = np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0))
            v = np.asarray(p.GetAttribute("points").Get())
            f = np.asarray(p.GetAttribute("faceVertexIndices").Get())
            np.testing.assert_allclose(vertices[offset:offset+len(v)], v @ transform[:3,:3]+transform[3,:3],
                                       atol=1e-6, rtol=0)
            np.testing.assert_array_equal(indices[start:start+len(f)], f+offset)
            offset += len(v)
            start += len(f)
        check(offset == len(vertices) and start == len(indices), "센서에 추가 형상 잔존")
        print("[v2 보행] 통나무·그루터기 제외 · 센서 지면 및 돌 8개 일치")
    print(f"[장면 확인] PostFireWorld · 지면 {len(points):,}점 · 물리 충돌체 {len(colliders)}개")


def actor(device, model=MODEL):
    import torch
    from night import network
    net = network(model, device)
    with torch.inference_mode():
        for n in (1, COUNT):
            y = net(torch.zeros(n, 235, device=device))
            check(y.shape == (n, 12) and torch.isfinite(y).all().item(), "정책 출력 오류")
    return net


def motion(row, trace, dt):
    """구간별 명령을 초기 자세부터 누적 적분한다. 재설정 뒤 표본은 제외한다."""
    from spot_metrics import reference_pose
    start = np.array([row["x"], row["y"], row["yaw"]])
    pose = start
    targets = []
    cmd = trace[:, 4:7]
    breaks = np.flatnonzero(np.any(np.diff(cmd, axis=0), axis=1)) + 1
    for segment in np.split(cmd, breaks):
        path = reference_pose(pose, segment[0], np.arange(1, len(segment)+1)*dt)
        targets.append(path)
        pose = path[-1]
    target = np.concatenate(targets)
    errors = np.linalg.norm(trace[:, :2] - target[:, :2], axis=1)
    delta = trace[-1, :2] - start[:2]
    row.update(end_x=float(trace[-1, 0]), end_y=float(trace[-1, 1]),
               displacement_m=float(np.linalg.norm(delta)), mean_path_error_m=float(errors.mean()),
               end_error_m=float(errors[-1]), opposite=None, stop_mps=None)
    if row["completed"] and row["obstacle_id"] is None:
        row["opposite"] = bool(delta @ (pose[:2] - start[:2]) < 0)
        row["stop_mps"] = float(np.linalg.norm(trace[-round(1/dt):, 7:9], axis=1).mean())
    return target


def report(folder, rows, *, walk=False):
    from vision_floor_report import stats
    check(len(rows) == len({r["id"] for r in rows}) == COUNT*8+(23 if walk else 33), "누락 또는 중복 시험")
    summary = stats(rows, {})
    if walk:
        summary.update(variant="v2_walk", excluded=["Logs", "Stumps"])
    ok = [r for r in rows if r["completed"] and r["obstacle_id"] is None]
    summary["opposite"] = sum(r["opposite"] for r in ok)
    for k in ("end_error_m", "mean_path_error_m", "stop_mps"):
        summary["completed_" + k] = float(np.mean([r[k] for r in ok])) if ok else None
    with (folder/"trials.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*rows[0], "crossing_s"])
        writer.writeheader()
        writer.writerows(rows)
    save(folder/"summary.json", summary)
    print(f"[평가 완료] 주행 {len(ok)}/624 · 완주 중 반대 방향 종료 {summary['opposite']}건"
          f" · 장애물 횡단 {summary['crossed']}/{summary['target_count']} · {folder}")


def run(args, app, plan, demo):
    import gymnasium as gym
    import torch
    from spot_evaluation import prepare_trials
    from train_blind_rough_flat import TASK
    play = args.mode == "play"
    count = 1 if play else COUNT
    world = Path(plan["world"])
    cfg = floor_config(world, args.device, count, SEED)
    if "scene" in plan:
        cfg.scene.terrain.usd_path = plan.get("scene_layer", str(SCENE))
        cfg.scene.litter = None  # 장면 내부의 낙엽 두 곳만 사용한다.
        cfg.scene.height_scanner.mesh_prim_paths = [cfg.scene.terrain.prim_path + "/terrain/Scan"]
    else:
        check(Path(cfg.scene.terrain.usd_path) == WORLD/"collision_mesh.usd" and
              Path(cfg.scene.litter.spawn.usd_path) == WORLD/"litter_collision.usd" and
              cfg.scene.height_scanner.mesh_prim_paths == ["/World/ground"], "기준 충돌 설정 불일치")
    if play:
        cfg.viewer.origin_type = "asset_root"
        cfg.viewer.asset_name = "robot"
    raw = gym.make(TASK, cfg=cfg)
    try:
        base = raw.unwrapped
        check(abs(base.step_dt - .02) < 1e-6 and base.max_episode_length > 900, "시험 주기 오류")
        names = [f"{leg}_{axis}" for axis in ("hx", "hy", "kn") for leg in ("fl", "fr", "hl", "hr")]
        check(list(base.scene["robot"].joint_names) == names and cfg.actions.joint_pos.scale == .2
              and cfg.actions.joint_pos.use_default_offset, "관절 또는 행동 순서 오류")
        net = actor(base.device, Path(plan["model"]))
        batches = [(c["id"], [c]) for c in demo] if play else plan["batches"].items()
        all_rows = []
        with torch.inference_mode():
            for label, cases in batches:
                if not app.is_running():
                    raise InterruptedError("시험 중단")
                print(f"[Smooth] {label} · {len(cases)}건", flush=True)
                if play and args.walk_v2:
                    case = cases[0]
                    print(f"[v2] 출발 주변 최대 경사 {case['smooth_deg']:.1f}° · "
                          f"{case.get('obstacle_id', '일반 주행')}", flush=True)
                if play:
                    yaw = cases[0]["yaw"]
                    c, s = math.cos(yaw), math.sin(yaw)
                    base.viewport_camera_controller.update_view_location(
                        (-1.4*c-2.2*s, -1.4*s+2.2*c, 1.05), (0., 0., -.12))
                batch = cases + [cases[-1]]*(count-len(cases))
                prepare_trials(base, batch, str(world))
                if "poses" in plan:
                    from smooth_spawn import install
                    install(base, plan, batch)
                rows = rollout(base, app, net, None, cases, plan, realtime=play)
                meter = base.fd_measurements
                samples = meter.samples[:meter.sample_count].cpu().numpy()
                traces = {}
                for i, row in enumerate(rows):
                    n = round(row["seconds"]/base.step_dt)
                    trace = samples[:n, i, :10]
                    target = motion(row, trace, base.step_dt)
                    traces[row["id"]] = np.column_stack((trace, target))
                if play:
                    r = rows[0]
                    print(f"[결과] {r['reason']} · {r['seconds']}초 · 이동 {r['distance_m']:.2f}m"
                          f" · 속도 오차 {r['error_xy']:.3f}m/s · 횡단 {r['crossed']}")
                    if args.walk_v2:
                        print(f"[추종] 목표 위치 오차 {r['end_error_m']:.2f}m · 최대 기울기 {r['peak_tilt']:.1f}°"
                              + (" · 반대 방향 종료" if r["opposite"] else ""), flush=True)
                else:
                    save(args.output/f"{label}.json", rows)
                    np.savez_compressed(args.output/f"{label}.npz", **traces)
                    all_rows.extend(rows)
                    print(f"[저장] {label} 완주 {sum(r['completed'] for r in rows)}/{len(rows)}")
        if not play:
            report(args.output, all_rows, walk=args.walk_v2)
            if "baseline" in plan:
                from smooth_spawn import compare
                compare(BASELINE, args.output, plan)
    finally:
        raw.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "play", "eval"))
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--spawn-test", choices=("mesh", "scene"))
    parser.add_argument("--walk-v2", action="store_true")
    cpu = sys.argv[1:2] == ["check"]
    if not cpu:
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    world = WALK if args.walk_v2 else WORLD
    os.environ["FIRE_DIGGER_WORLD_DIR"] = str(world)
    plan, demo = prepare(args.cases or (WALK_DEMO if args.walk_v2 else DEMO), args.spawn_test, args.walk_v2)
    print(f"[정책] {MODEL}\n[장면] {plan.get('scene_layer', plan.get('scene', world/'collision_mesh.usd'))}", flush=True)
    if cpu:
        if "scene" in plan:
            check_scene(args.walk_v2)
        if "poses" in plan:
            from smooth_spawn import check_geometry
            check_geometry(world, ROBOT, plan)
        actor("cpu")
        print(f"[CPU 확인] 235 입력 · 12 출력 · 주행 624건 · 장애물 {len(plan['batches']['obstacles'])}건 · 재생",
              *(r["id"] for r in demo))
        return
    if args.mode == "eval":
        check(args.output is not None and not args.cases, "전체 평가 폴더 또는 시험 조건 오류")
        check(all(p.name == "eval.log" for p in args.output.iterdir()), "기존 결과 보호")
        save(args.output/"plan.json", plan)
    app = AppLauncher(args).app
    try:
        run(args, app, plan, demo)
    finally:
        app.close()


if __name__ == "__main__":
    main()
