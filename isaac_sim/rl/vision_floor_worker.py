"""Spot Vision 정책을 한 지면에서 고정된 8방향과 장애물 경로로 평가한다.
spot_evaluation의 리셋 직전 측정과 명령 루프를 지면 비교와 Smooth 재생에서 공유한다.
첫 종료까지만 집계하고 녹화기가 지정된 경우에만 대표 영상을 저장한다.
"""
import argparse
import math
import os
import subprocess
from pathlib import Path
import time
import traceback

from vision_floor_plan import COUNT, MAPS, ROBOT, RUN, check, fingerprints, read, save


def summarize(meter, cases, reasons, dt, commands, steps):
    import numpy as np
    from spot_terrain_evaluation import obstacle_metrics

    samples = meter.samples[:meter.sample_count].cpu().numpy()
    totals = meter.sums.cpu().tolist()
    results = []
    for i, case in enumerate(cases):
        n, xy, yaw, tilt, dist, slip, contacts, _ = totals[i]
        n = int(n)
        check(0 < n <= len(samples) and np.isfinite(samples[:n, i, :10]).all(), "측정 샘플 오류")
        trace = samples[:n, i]
        failed = reasons[i]
        row = dict(id=case["id"], spawn=case["spawn"], direction=case.get("direction"),
                   x=case["x"], y=case["y"], yaw=case["yaw"], refined_deg=case["refined_deg"],
                   smooth_deg=case["smooth_deg"], completed=not failed, reason=failed or "completed",
                   failed_command=commands[(n-1)//steps][0] if failed else "",
                   seconds=round(n*dt, 4), error_xy=xy/n, error_yaw=yaw/n,
                   mean_tilt=tilt/n, tilt_std=float(trace[:, 3].std()),
                   peak_tilt=float(trace[:, 3].max()), distance_m=dist,
                   slip_mps=slip/contacts if contacts else None,
                   obstacle_id=case.get("obstacle_id"), crossed=None)
        if "obstacle_id" in case:
            row.update(obstacle_metrics(trace, case, dt, not failed))
        results.append(row)
    return results


def rollout(base, app, actor, writer, cases, plan, *, realtime=False):
    import torch
    from spot_checkpoint_video import capture_frame
    from spot_evaluation import Measurements
    from spot_vision_flat import check_vision

    obstacle = "obstacle_id" in cases[0]
    commands = [("cross", .4, 0., 0.)] if obstacle else plan["commands"]
    steps = plan["obstacle_steps"] if obstacle else plan["steps_per_command"]
    base.reset(seed=plan["seed"])
    data = base.scene["robot"].data
    torch.testing.assert_close(data.joint_pos, data.default_joint_pos, atol=1e-5, rtol=0)
    torch.testing.assert_close(data.joint_vel, data.default_joint_vel, atol=1e-5, rtol=0)
    torch.testing.assert_close(data.root_pos_w[:, :2], base.fd_start_pose[:, :2], atol=1e-4, rtol=0)
    if "poses" in plan:
        torch.testing.assert_close(data.root_pos_w, base.fd_start_pose[:, :3], atol=1e-4, rtol=0)
        dot = (data.root_quat_w * base.fd_start_pose[:, 3:]).sum(dim=1).abs()
        torch.testing.assert_close(dot, torch.ones_like(dot), atol=1e-5, rtol=0)
    expected = data.heading_w.new_tensor([c["yaw"] for c in cases])
    diff = data.heading_w[:len(cases)] - expected
    check((diff.cos() > .99999).all().item(), "실제 출발 방향과 시험 계획 불일치")
    check_vision(base)
    velocity = base.command_manager.get_command("base_velocity")
    if writer is not None:
        angle = cases[0]["yaw"]
        c, s = math.cos(angle), math.sin(angle)
        offset = (-1.45*c-2.25*s, -1.45*s+2.25*c)
        for _ in range(30):
            frame = capture_frame(base, offset)
            if frame.any():
                writer.append_data(frame)
                break
        else:
            raise RuntimeError("첫 영상 프레임이 비었습니다.")
    meter = base.fd_measurements = Measurements(base)
    reasons = [""] * len(cases)
    for name, vx, vy, wz in commands:
        if realtime:
            print(f"[명령] {name} · {vx} m/s · {wz} rad/s", flush=True)
        velocity[:] = velocity.new_tensor([vx, vy, wz])
        obs = base.observation_manager.compute()
        for tick in range(steps):
            if not app.is_running():
                raise InterruptedError("평가 중단")
            if realtime:
                start = time.monotonic()
            actions = actor(obs["policy"])
            check(torch.isfinite(actions).all().item(), "정책 출력 오류")
            obs, reward, terminated, truncated, _ = base.step(actions)
            done = terminated | truncated
            newly_done = (meter.reason == 0) & done
            manager = base.termination_manager
            for index in newly_done[:len(cases)].nonzero(as_tuple=True)[0].tolist():
                terms = [t for t in manager.active_terms if manager.get_term(t)[index]]
                check(terms and "time_out" not in terms, f"예상치 못한 종료 {terms}")
                reasons[index] = "+".join(terms)
            meter.finish_step(manager, reward)
            check(not (newly_done & (meter.reason == 0)).any().item(), "미분류 종료")
            if writer is not None and not reasons[0] and tick % 2:
                writer.append_data(capture_frame(base, offset))
            if realtime:
                time.sleep(max(0., base.step_dt - (time.monotonic() - start)))
            if all(reasons):
                break
        if all(reasons):
            break
    check(meter.sample_count == steps*len(commands) or all(reasons), "평가 도중 표본 누락")
    return summarize(meter, cases, reasons, base.step_dt, commands, steps)


def floor_config(path, device, count, seed):
    from blind_postfire_test import configure
    from spot_evaluation import measured_timeout
    from train_blind_rough_flat import flat_config

    cfg = flat_config(ROBOT, device, count, seed, True)
    cfg.scene.env_spacing = 25.
    cfg.events.reset_robot_joints.params.update(position_range=(0., 0.), velocity_range=(0., 0.))
    # 지면 이외의 차이를 줄이기 위해 로봇 재질 무작위화를 끈다.
    cfg.events.physics_material = None
    cfg.commands.base_velocity.resampling_time_range = (30., 30.)
    cfg.commands.base_velocity.rel_standing_envs = 0.
    cfg.observations.policy.enable_corruption = False
    cfg.viewer.resolution = (960, 544)
    configure(cfg, path)
    cfg.terminations.time_out.func = measured_timeout
    return cfg


def evaluate(args, app, plan, dest):
    import gymnasium as gym
    import imageio.v2 as imageio
    import torch
    from pxr import UsdGeom
    import omni.usd
    from compare_blind_rough_flat import policies
    from spot_evaluation import prepare_trials
    from spot_vision_postfire import inspect_mesh
    from train_blind_rough_flat import TASK

    path = MAPS[args.floor]
    cfg = floor_config(path, args.device, COUNT, plan["seed"])
    raw = gym.make(TASK, cfg=cfg, render_mode="rgb_array")
    base = raw.unwrapped
    try:
        check(abs(base.step_dt-.02) < 1e-6 and base.max_episode_length > 900, "시험 시간 설정 불일치")
        stage = omni.usd.get_context().get_stage()
        for i in range(1, COUNT):
            prim = stage.GetPrimAtPath(f"/World/envs/env_{i}/Robot")
            if prim.IsValid():
                UsdGeom.Imageable(prim).MakeInvisible()
        inspect_mesh(base, path, dest)
        _, actor = next(policies(RUN, base.device, fixed150=True))
        for label, cases in plan["batches"].items():
            print(f"[시작] {args.floor} {label} · {len(cases)}건", flush=True)
            # 장애물 전용 경로는 78개보다 적다. 여분 환경은 집계에서 제외한다.
            batch = cases + [cases[-1]]*(COUNT-len(cases))
            temp = dest/f"{label}.part.mp4"
            start = time.monotonic()
            with torch.inference_mode(), imageio.get_writer(
                    str(temp), fps=25, codec="libx264", pixelformat="yuv420p", macro_block_size=2) as writer:
                prepare_trials(base, batch, str(path))
                rows = rollout(base, app, actor, writer, cases, plan)
            check(temp.stat().st_size > 0, "영상 저장 실패")
            temp.replace(dest/f"{label}.mp4")
            elapsed = time.monotonic()-start
            save(dest/f"{label}.json", dict(rows=rows, wall_s=elapsed, steps=base.fd_measurements.sample_count))
            print(f"[저장] {label} 완주 {sum(r['completed'] for r in rows)}/{len(rows)} · {elapsed:.1f}초", flush=True)
    finally:
        raw.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--floor", choices=list(MAPS), required=True)
    parser.add_argument("--results", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    plan = read(args.results/"plan.json")
    check(plan["files"] == fingerprints(), "사전 점검 이후 맵 또는 모델이 변경됐습니다.")
    os.environ["FIRE_DIGGER_WORLD_DIR"] = str(MAPS[args.floor])
    dest = args.results/args.floor
    dest.mkdir()
    app = AppLauncher(args).app
    try:
        with (dest/"gpu.csv").open("w") as stream:
            try:
                gpu = subprocess.Popen(["nvidia-smi", "--id=0", "--loop=1",
                    "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    stdout=stream)
            except OSError:
                gpu = None
            try:
                evaluate(args, app, plan, dest)
            finally:
                if gpu:
                    gpu.terminate()
                    gpu.wait(timeout=10)
        print(f"[평가 완료] {args.floor}", flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
