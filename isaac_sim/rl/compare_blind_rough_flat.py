"""공개 Blind Rough·Spot Vision 원본과 중간·최종 정책의 장착 Spot 평지·PostFire 주행을 비교한다.
train_blind_rough_flat의 설정과 spot_checkpoint_video의 추적 카메라를 사용한다.
fixed150에서는 하중 지지 150회 모델의 관절 초기 편차만 제거하고 기존 실패 기록과 대조한다.
첫 에피소드의 초기화 전 몸체 높이·기울기와 종료 시점을 기록하고 0번 환경을 MP4로 저장한다.
"""

import argparse
import csv
import json
from pathlib import Path
import traceback

import spot_vision_flat as vision
from blind_flat_support import posture
from spot_checkpoint_video import capture_frame
from train_blind_rough_flat import TASK, flat_config

COMMANDS = [
    ("stand", 0., 0., 0.),
    ("forward", 0.4, 0., 0.),
    ("left", 0.35, 0., 0.4),
    ("right", 0.35, 0., -0.4),
    ("backward", -0.3, 0., 0.),
    ("stop", 0., 0., 0.),
]


def policies(run, device, fixed150=False):
    import torch
    from rsl_rl.networks import MLP

    status = json.loads((run / "run_status.json").read_text())
    if not fixed150:
        yield "original", torch.jit.load(status["initial_policy"], map_location=device).eval()
    steps = [150] if fixed150 else (status.get("comparison_steps") or [26, 50])
    for step in steps:
        checkpoint = run / f"model_{step - 1}.pt"
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["iter"] != step - 1:
            raise ValueError(checkpoint)
        actor = (MLP(vision.INPUTS, 12, vision.HIDDEN, "elu") if status.get("vision")
                 else MLP(48, 12, [128, 128, 128], "elu"))
        weights = {key.removeprefix("actor."): value for key, value in data["model_state_dict"].items()
                   if key.startswith("actor.")}
        actor.load_state_dict(weights)
        yield f"step_{step}", actor.to(device).eval()


def reset_report(baseline, failures, completed):
    with (baseline / "step_150_failures.csv").open(newline="") as stream:
        previous = list(csv.DictReader(stream))
    with (baseline / "step_150.csv").open(newline="") as stream:
        old_completed = int(list(csv.DictReader(stream))[-1]["completed"])

    def first_contacts(rows):
        return {int(r["env_id"]) for r in rows if r["command"] == "stand"
                and float(r["elapsed_s"]) == 0.02 and str(r["body_contact"]) == "True"}

    old, new = first_contacts(previous), first_contacts(failures)
    return {
        "previous_first_contacts": sorted(old), "fixed_first_contacts": sorted(new),
        "repeated": sorted(old & new), "new": sorted(new - old),
        "previous_ids_failed_later": sorted((old - new) & {r["env_id"] for r in failures}),
        "previous_completed": old_completed, "fixed_completed": completed,
    }


def measure(base, policy, writer, app, seed, fixed150=False):
    import torch

    base.reset(seed=seed)
    robot = base.scene["robot"]
    if fixed150:
        data = robot.data
        torch.testing.assert_close(data.joint_pos, data.default_joint_pos, atol=1e-5, rtol=0)
        torch.testing.assert_close(data.joint_vel, data.default_joint_vel, atol=1e-5, rtol=0)
        print("[관절 초기값 확인] 전체 환경의 각도·속도 기본값 일치", flush=True)
    if fixed150 and "height_scanner" in base.scene.sensors:
        vision.check_vision(base)
    velocity = base.command_manager.get_command("base_velocity")
    active = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    offset = (-1.45, 2.25)
    for _ in range(30):
        frame = capture_frame(base, offset)
        if frame.any():
            writer.append_data(frame)
            break
    else:
        raise RuntimeError("카메라 초기 프레임 수신 실패")

    def terminal_frame():
        frame = capture_frame(base, offset)
        for _ in range(15):
            writer.append_data(frame)

    base.fd_video_terminal = terminal_frame
    rows = []
    failures = []
    try:
        for name, vx, vy, wz in COMMANDS:
            target = velocity.new_tensor([vx, vy, wz])
            velocity[:] = target
            obs = base.observation_manager.compute()
            started = int(active.sum())
            totals = velocity.new_zeros(4)
            contacts = 0
            pose_sum = velocity.new_zeros(2)
            pose_count = 0
            reward_sum = velocity.new_zeros(())
            for step in range(150):
                if not app.is_running():
                    raise InterruptedError("비교 중단")
                actions = policy(obs["policy"])
                if not torch.isfinite(actions).all():
                    raise RuntimeError("정책 출력에 비정상 값이 있습니다.")
                obs, rewards, terminated, truncated, _ = base.step(actions)
                if rewards is not None:
                    reward_sum += rewards[active].sum()
                done = terminated | truncated
                contact = base.termination_manager.get_term("body_contact")
                contacts += int((active & contact).sum())
                # 자동 리셋 직전 값을 사용해 탈락 순간을 포함한다.
                pose = base.fd_posture
                pose_sum += pose[active].sum(dim=0)
                pose_count += int(active.sum())
                for index in (active & done).nonzero(as_tuple=True)[0].tolist():
                    height, tilt = pose[index].tolist()
                    reasons = [term for term in base.termination_manager.active_terms
                               if base.termination_manager.get_term(term)[index]]
                    failures.append(dict(reason="+".join(reasons), command=name, env_id=index, elapsed_s=(step + 1) * base.step_dt,
                                         body_contact=bool(contact[index]), height_m=height, tilt_deg=tilt))
                if active[0] and done[0]:
                    print(f"[영상 종료] {name} 구간 {(step + 1) * base.step_dt:.2f}초", flush=True)
                    base.fd_video_terminal = None
                active &= ~done
                if not active.any():
                    break
                # 자동 초기화된 환경의 속도는 집계에서 제외한다.
                xy = robot.data.root_lin_vel_b[active, :2]
                yaw = robot.data.root_ang_vel_b[active, 2]
                totals[0] += len(xy)
                totals[1] += torch.linalg.vector_norm(xy - target[:2], dim=1).sum()
                totals[2] += (yaw - wz).abs().sum()
                totals[3] += xy[:, 1].abs().sum()
                if active[0] and step % 2 == 1:
                    writer.append_data(capture_frame(base, offset))
            count, linear, angular, lateral = totals.tolist()
            remaining = int(active.sum())
            mean_height, mean_tilt = (pose_sum / pose_count).tolist()
            rows.append(dict(command=name, started=started, completed=remaining, contacts=contacts,
                             samples=int(count), error_xy_mps=linear / count if count else None,
                             error_yaw_radps=angular / count if count else None,
                             lateral_mps=lateral / count if count else None,
                             mean_height_m=mean_height, mean_tilt_deg=mean_tilt,
                             mean_step_reward=reward_sum.item() / pose_count))
            print(f"[{name}] 완료 {remaining}/{started} · 접촉 종료 {contacts}", flush=True)
            if not remaining:
                break
    finally:
        base.fd_video_terminal = None
    return rows, failures


def compare(args, app):
    import gymnasium as gym
    import imageio.v2 as imageio
    import torch
    from isaaclab.managers import DatasetExportMode, RecorderTerm, RecorderTermCfg

    world = str(args.postfire) if args.postfire else None

    class TerminalFrame(RecorderTerm):
        def record_post_step(self):
            height, upright = posture(self._env, world)
            self._env.fd_posture = torch.stack((height, torch.rad2deg(torch.acos(upright))), dim=1)
            return None, None

        def record_pre_reset(self, env_ids):
            capture = getattr(self._env, "fd_video_terminal", None)
            if capture and 0 in env_ids:
                capture()
            return None, None

    cfg = flat_config(args.robot, args.device, args.num_envs, args.seed, args.vision)
    if args.vision:
        from isaaclab.managers import RewardTermCfg
        from blind_flat_support import SUPPORT_PARAMS, load_support
        cfg.rewards.load_support = RewardTermCfg(func=load_support, weight=1., params=SUPPORT_PARAMS.copy())
    fixed150 = args.fixed150_baseline is not None or bool(args.postfire)
    if fixed150 or args.vision:
        # 기존 초기화 함수와 난수 소비 순서를 유지한다.
        cfg.events.reset_robot_joints.params.update(position_range=(0., 0.), velocity_range=(0., 0.))
    cfg.scene.env_spacing = 25.0
    cfg.events.reset_base.params = {"pose_range": {}, "velocity_range": {}}
    cfg.commands.base_velocity.resampling_time_range = (30., 30.)
    cfg.commands.base_velocity.rel_standing_envs = 0.
    cfg.observations.policy.enable_corruption = False
    cfg.viewer.resolution = (960, 544)
    cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_NONE
    cfg.recorders.terminal_frame = RecorderTermCfg(class_type=TerminalFrame)
    if args.postfire:
        from blind_postfire_test import configure
        configure(cfg, args.postfire)
    raw = gym.make(TASK, cfg=cfg, render_mode="rgb_array")
    base = raw.unwrapped
    try:
        if abs(base.step_dt - 0.02) > 1e-6:
            raise ValueError("정책 주기는 50 Hz여야 합니다.")
        runs = policies(args.run, base.device, fixed150)
        if args.postfire:
            from blind_postfire_test import batches
            if args.vision:
                from spot_vision_postfire import inspect_mesh
                inspect_mesh(base, args.postfire, args.output)
            _, actor = next(runs)
            runs = ((name, actor) for name in batches(base, args))
        for label, policy in runs:
            print(f"[비교 시작] {label}", flush=True)
            path = args.output / f"{label}.mp4"
            temp = path.with_suffix(".part.mp4")
            with torch.inference_mode(), imageio.get_writer(
                str(temp), fps=25, codec="libx264", pixelformat="yuv420p", macro_block_size=2
            ) as writer:
                rows, failures = measure(base, policy, writer, app, args.seed, fixed150 or args.vision)
            if not temp.stat().st_size:
                raise RuntimeError(f"빈 영상 파일 {temp}")
            temp.replace(path)
            with (args.output / f"{label}.csv").open("w", newline="") as stream:
                table = csv.DictWriter(stream, fieldnames=list(rows[0]))
                table.writeheader()
                table.writerows(rows)
            with (args.output / f"{label}_failures.csv").open("w", newline="") as stream:
                table = csv.DictWriter(stream, fieldnames=[
                    "command", "env_id", "elapsed_s", "body_contact", "height_m", "tilt_deg", "reason"])
                table.writeheader()
                table.writerows(failures)
            if args.fixed150_baseline:
                result = reset_report(args.fixed150_baseline, failures, rows[-1]["completed"])
                (args.output / "reset_comparison.json").write_text(json.dumps(result, indent=2))
                print(f"[첫 스텝 접촉] 기존 {len(result['previous_first_contacts'])}대, "
                      f"고정 {len(result['fixed_first_contacts'])}대, 반복 번호 {result['repeated']}, "
                      f"신규 번호 {result['new']}", flush=True)
                print(f"[기존 첫 스텝 탈락 중 이후 종료] {result['previous_ids_failed_later']}", flush=True)
            print(f"[영상 저장] {path}", flush=True)
            print(f"[비교 결과] {label} 6구간 완료 {rows[-1]['completed']}/{args.num_envs}", flush=True)
    finally:
        try:
            if hasattr(base, "_rgb_annotator"):
                base._rgb_annotator.detach(base._render_product.path)
                base._render_product.destroy()
        finally:
            raw.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blind-baseline", type=Path, help="동일 조건의 Blind 150회 험지 결과 폴더")
    parser.add_argument("--postfire", type=Path, help="150회 고정 관절 시험용 PostFire 정밀 맵")
    parser.add_argument("--fixed150-baseline", type=Path, help="관절 초기값 고정 시험에 사용할 기존 평가 폴더")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=116)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    status = json.loads((args.run / "run_status.json").read_text())
    args.vision = status.get("vision", False)
    if bool(args.blind_baseline) != bool(args.vision and args.postfire):
        parser.error("Vision 험지 평가에는 --blind-baseline과 --postfire가 함께 필요합니다.")
    if args.vision and (args.fixed150_baseline or not status.get("load_support")):
        parser.error("Vision 하중 지지 평가 설정을 확인하세요.")
    if args.num_envs < 1 or status["phase"] != "completed":
        parser.error("환경 수와 학습 완료 상태를 확인하세요.")
    if status.get("comparison_steps") and Path(status["robot"]) != args.robot.resolve():
        parser.error("학습 모델과 평가 로봇 경로가 다릅니다.")
    if args.postfire:
        if args.fixed150_baseline or not status.get("load_support") or 150 not in status["comparison_steps"]:
            parser.error("하중 지지 150회 모델과 전용 험지 시험을 확인하세요.")
        for name in ("collision_mesh.usd", "litter_collision.usd", "spawn_points.json",
                     "terrain_meta.json", "terrain_height.npy"):
            if not (args.postfire / name).is_file():
                parser.error(f"맵 파일 누락: {name}")
    if args.blind_baseline:
        from spot_vision_postfire import check_inputs, report
        check_inputs(args.blind_baseline, args.postfire, args.robot, args.seed, args.num_envs)
    if args.fixed150_baseline:
        prior = json.loads((args.fixed150_baseline / "comparison.json").read_text())
        if (prior["run"] != str(args.run) or prior["robot"] != str(args.robot)
                or prior["seed"] != args.seed or prior["num_envs"] != args.num_envs
                or not status.get("load_support") or 150 not in prior["steps"]):
            parser.error("150회 대조군의 모델·시드·환경 수를 확인하세요.")
    (args.output / "comparison.json").write_text(json.dumps({
        "run": str(args.run), "robot": str(args.robot), "seed": args.seed,
        "load_support": status.get("load_support", False),
        "num_envs": args.num_envs, "fixed_initial_joints": bool(args.fixed150_baseline or args.postfire or args.vision),
        "vision": args.vision, "blind_baseline": str(args.blind_baseline) if args.blind_baseline else None,
        "world": str(args.postfire) if args.postfire else "plane",
        "steps": [150] if args.fixed150_baseline or args.postfire else (status.get("comparison_steps") or [26, 50]),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    app = AppLauncher(args).app
    try:
        compare(args, app)
        if args.blind_baseline:
            report(args.blind_baseline, args.output)
        print("[험지 평가 완료]" if args.postfire else "[평지 비교 완료]", flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
