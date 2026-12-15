"""혼합 지형에서 장착 Spot의 150회 정책 또는 공개 Vision 원본을 학습 없이 평가한다.
각 타일의 기울어진 출발 자세를 적용하고 주행 구역과 전체 맵 경계를 따로 검사한다.
물리 스텝 직후 상태를 보관해 첫 실패와 6구간 완주만 집계한다.
"""
import argparse
from pathlib import Path

from trials import COMMANDS, DT, ROBOT, ROBOT_FRICTION, RUNS, SEED, STEPS, actor, fingerprint, read, write


def install_starts(env, cases):
    import torch

    if len(cases) != env.num_envs:
        raise ValueError("출발 자세 수와 환경 수 불일치")
    env.mixed_pose = torch.tensor([c["pose"] for c in cases], dtype=torch.float32, device=env.device)
    env.mixed_center = torch.tensor([c["center"] for c in cases], dtype=torch.float32, device=env.device)


def reset_mixed(env, env_ids):
    robot = env.scene["robot"]
    poses = env.mixed_pose[env_ids]
    robot.write_root_pose_to_sim(poses, env_ids=env_ids)
    robot.write_root_velocity_to_sim(poses.new_zeros((len(poses), 6)), env_ids=env_ids)


def tile_exit(env):
    """종료 검사 시점의 위치와 속도를 복사한다. step 반환 시 실패한 환경은 이미 초기화된다."""
    import torch

    d = env.scene["robot"].data
    env.mixed_state = torch.cat((d.root_pos_w, d.root_lin_vel_b[:, :2], d.root_ang_vel_b[:, 2:3]), dim=1)
    if getattr(env, "mixed_record_feet", False):
        sensor = env.scene.sensors["contact_forces"]
        forces = sensor.data.net_forces_w[:, env.mixed_feet]
        env.mixed_force = torch.linalg.vector_norm(forces, dim=-1).amax(dim=1)
    return ((d.root_pos_w[:, :2] - env.mixed_center).abs() >= 4.).any(dim=1)


def map_exit(env):
    return (env.scene["robot"].data.root_pos_w[:, :2].abs() >= 50.).any(dim=1)


def configure(world, device, count, vision):
    from isaaclab.managers import RewardTermCfg, TerminationTermCfg
    from blind_flat_support import SUPPORT_PARAMS, load_support
    from fire_digger_rl import mdp
    from train_blind_rough_flat import flat_config

    cfg = flat_config(ROBOT, device, count, SEED, vision)
    cfg.scene.terrain.terrain_type = "usd"
    cfg.scene.terrain.usd_path = str(world / "tile_colliders.usd")
    if vision:
        cfg.scene.height_scanner.mesh_prim_paths = [cfg.scene.terrain.prim_path + "/terrain/Scan"]
    cfg.events.reset_base.func = reset_mixed
    cfg.events.reset_base.params = {}
    cfg.events.reset_robot_joints.params.update(position_range=(0., 0.), velocity_range=(0., 0.))
    static, dynamic = ROBOT_FRICTION
    cfg.events.physics_material.params.update(static_friction_range=(static, static),
                                             dynamic_friction_range=(dynamic, dynamic),
                                             restitution_range=(0., 0.), num_buckets=1)
    cfg.commands.base_velocity.resampling_time_range = (30., 30.)
    cfg.commands.base_velocity.rel_standing_envs = 0.
    cfg.observations.policy.enable_corruption = False
    cfg.terminations.tile_exit = TerminationTermCfg(func=tile_exit, time_out=True)
    cfg.terminations.map_exit = TerminationTermCfg(func=map_exit, time_out=True)
    lower = read(world / "terrain_meta.json")["height_range_m"][0]
    cfg.terminations.fell_through = TerminationTermCfg(func=mdp.base_below, params={"min_z_m": lower - 1.})
    cfg.rewards.foot_clearance.func = mdp.terrain_foot_clearance
    cfg.rewards.foot_clearance.params["world_dir"] = str(world)
    cfg.rewards.load_support = RewardTermCfg(func=load_support, weight=1.,
                                             params=dict(SUPPORT_PARAMS, world_dir=str(world)))
    return cfg


def check_reset(env, vision):
    import torch

    data = env.scene["robot"].data
    torch.testing.assert_close(data.root_pos_w, env.mixed_pose[:, :3], atol=1e-4, rtol=0)
    # q와 -q는 같은 자세다.
    dot = (data.root_quat_w * env.mixed_pose[:, 3:]).sum(dim=1).abs()
    torch.testing.assert_close(dot, torch.ones_like(dot), atol=1e-5, rtol=0)
    torch.testing.assert_close(data.joint_pos, data.default_joint_pos, atol=1e-5, rtol=0)
    torch.testing.assert_close(data.joint_vel, data.default_joint_vel, atol=1e-5, rtol=0)
    for velocity in (data.root_lin_vel_b, data.root_ang_vel_b):
        torch.testing.assert_close(velocity, torch.zeros_like(velocity), atol=1e-5, rtol=0)
    if vision:
        from spot_vision_flat import check_vision
        check_vision(env)
    if map_exit(env).any() or tile_exit(env).any():
        raise RuntimeError("경계 밖 출발 자세")


def measure(env, net, app, cases, vision, *, on_frame=None):
    import torch

    install_starts(env, cases)
    env.reset(seed=SEED)
    check_reset(env, vision)
    cmd = env.command_manager.get_command("base_velocity")
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    # 각 환경의 첫 에피소드에 해당하는 스텝만 누적한다.
    last = cmd.new_zeros((env.num_envs, 3))
    errors = cmd.new_zeros((env.num_envs, 2))
    steps = torch.zeros_like(alive, dtype=torch.long)
    first_foot = torch.zeros_like(steps)
    env.mixed_feet, feet = env.scene.sensors["contact_forces"].find_bodies(".*_foot")
    if len(feet) != 4:
        raise ValueError(f"발 접촉 센서 확인 필요 {feet}")
    env.mixed_record_feet = True
    if on_frame is not None:
        on_frame(env, alive)
    terms = env.termination_manager
    names = terms.active_terms
    causes = torch.zeros((env.num_envs, len(names)), device=env.device, dtype=torch.bool)
    for name, *target in COMMANDS:
        if not alive.any():
            break
        goal = cmd.new_tensor(target)
        cmd[:] = goal
        obs = env.observation_manager.compute()
        for tick in range(STEPS):
            if not app.is_running():
                raise InterruptedError("사용자 또는 앱 종료로 시험 중단")
            action = net(obs["policy"])
            if not torch.isfinite(action).all():
                raise RuntimeError("유한하지 않은 행동")
            obs, _, terminated, truncated, _ = env.step(action)
            state = env.mixed_state
            last = torch.where(alive[:, None], state[:, :3], last)
            err = state[:, 3:] - goal
            delta = torch.stack((torch.linalg.vector_norm(err[:, :2], dim=1), err[:, 2].abs()), dim=1)
            errors += torch.where(alive[:, None], delta, 0.)
            steps += alive
            touch = alive & (first_foot == 0) & (env.mixed_force > 1.)
            first_foot[touch] = steps[touch]
            done = terminated | truncated
            failed = done & alive
            if failed.any():
                flags = torch.stack([terms.get_term(k) for k in names], dim=1)
                causes[failed] = flags[failed]
                alive &= ~done
                if not alive.any():
                    break
            if on_frame is not None and tick % 2 == 1:
                on_frame(env, alive)
        if name == "stand":
            print(f"[정지 중 발 접촉 감지] {(first_foot > 0).sum().item()}/{env.num_envs}", flush=True)
        print(f"[{name}] 남은 시험 {alive.sum().item()}/{env.num_envs}", flush=True)

    rows = []
    for i, (case, n, ok, flags, xyz, avg) in enumerate(zip(
            cases, steps.tolist(), alive.tolist(), causes.tolist(), last.tolist(),
            (errors / steps[:, None]).tolist(), strict=True)):
        if ok == any(flags) or (ok and n != STEPS * len(COMMANDS)):
            raise RuntimeError(f"종료 집계 불일치 {case['case']}")
        reasons = [k for k, yes in zip(names, flags) if yes]
        row = {k: case[k] for k in ("case", "tile", "level", "kind", "angle", "point_id")}
        row.update(env_id=i, completed=ok, reason="+".join(reasons) or "completed",
                   first_foot_step=int(first_foot[i]) or None, start_z=case["pose"][2],
                   command="completed" if ok else COMMANDS[(n - 1) // STEPS][0],
                   step=n, elapsed_s=round(n * DT, 2), command_s=round(((n - 1) % STEPS + 1) * DT, 2),
                   start_x=case["pose"][0], start_y=case["pose"][1], end_x=xyz[0], end_y=xyz[1],
                   end_z=xyz[2], error_xy_mps=avg[0], error_yaw_radps=avg[1])
        rows.append(row)
    return rows


def run(args, app, plan):
    import gymnasium as gym
    import torch
    from train_blind_rough_flat import TASK

    vision = args.policy in ("vision", "original")
    groups = plan["groups"]
    cfg = configure(Path(plan["world"]), args.device, len(groups[0]), vision)
    raw = gym.make(TASK, cfg=cfg)
    try:
        env = raw.unwrapped
        if abs(env.step_dt - DT) > 1e-6 or env.max_episode_length <= STEPS * len(COMMANDS):
            raise ValueError("50 Hz 또는 시험 시간 설정 오류")
        expected = [f"{leg}_{axis}" for axis in ("hx", "hy", "kn") for leg in ("fl", "fr", "hl", "hr")]
        robot = env.scene["robot"]
        action = cfg.actions.joint_pos
        _, action_names = robot.find_joints(action.joint_names, preserve_order=action.preserve_order)
        if list(robot.joint_names) != expected or list(action_names) != expected:
            raise ValueError("관측·행동 관절 순서 불일치")
        if action.scale != .2 or not action.use_default_offset:
            raise ValueError("Spot 관절 명령 배율 또는 기준각 설정 불일치")
        ref = robot.data.default_joint_pos.new_tensor([.1,-.1,.1,-.1,.9,.9,1.1,1.1] + [-1.5]*4)
        torch.testing.assert_close(robot.data.default_joint_pos[0], ref, rtol=0, atol=1e-6)
        if not {"tile_exit", "map_exit", "body_contact", "fell_through"} <= set(env.termination_manager.active_terms):
            raise ValueError("혼합 지형 종료 조건 누락")
        net = actor(args.policy, env.device)
        rows = []
        with torch.inference_mode():
            for group in groups:
                angle = group[0]["angle"]
                print(f"[{args.policy}] 방향 {angle}° · {len(group)}구역", flush=True)
                batch = measure(env, net, app, group, vision)
                write(args.folder / f"{args.policy}_{angle:03d}.json", batch)
                rows.extend(batch)
        write(args.folder / f"{args.policy}.json", rows)
        print(f"[{args.policy} 완료] 완주 {sum(r['completed'] for r in rows)}/{len(rows)}", flush=True)
    finally:
        raw.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("policy", choices=[*RUNS, "original"])
    parser.add_argument("folder", type=Path)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    plan = read(args.folder / "plan.json")
    if fingerprint(Path(plan["world"]), plan["mode"], args.policy == "original") != plan:
        parser.error("평가 입력이 변경되었습니다.")
    app = AppLauncher(args).app
    try:
        run(args, app, plan)
    finally:
        app.close()
