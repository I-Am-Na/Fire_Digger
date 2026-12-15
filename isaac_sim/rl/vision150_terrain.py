"""장착형 Spot Vision 150회 정책용 NVIDIA 10×20 훈련 환경이다.
기존 지형 외곽 평면에서 기본 보행을 유지하고 험지는 명령 추종 결과로 승급한다.
충돌 지면으로 스폰 자세와 경사·발 높이 보상을 계산하고 출발 지형별 기록을 남긴다.
정책 입력 235개와 행동 12개, 기존 2116 평가 설정은 변경하지 않는다.
"""
import math
import torch
import torch.nn.functional as F

# mixed_terrain/spawn.py의 foot_geometry로 고정 USD의 기본 관절 자세에서 측정한 발 구 중심.
FEET = ((.25233618, .21496148, -.48297796), (.25233618, -.21496148, -.48297796),
        (-.44110279, .21307065, -.46413275), (-.44110279, -.21307065, -.46413275))
PROBES = ((0., 0.), (.3, 0.), (-.3, 0.), (0., .3), (0., -.3))
TYPES = ("pyramid_stairs", "pyramid_stairs_inv", "boxes", "random_rough",
         "hf_pyramid_slope", "hf_pyramid_slope_inv")
PROPORTIONS = (.2, .2, .2, .2, .1, .1)


def sample_commands(first):
    """첫 구간의 50%는 정지. 이후 정지 20%, 후진 20%, 직진 30%, 좌우 회전 각 15%."""
    u, speed, yaw = torch.rand(3, len(first), device=first.device)
    stop = u < torch.where(first, .5, .2)
    moving = torch.where(first, (u - .5) / .5, (u - .2) / .8)
    vx = torch.where(moving < .25, -.15 - .15 * speed, .20 + .20 * speed)
    turn = torch.where(moving < .8125, 1., -1.) * (.15 + .25 * yaw)
    wz = torch.where(moving >= .625, turn, 0.)
    return torch.stack((vx, torch.zeros_like(vx), wz), dim=-1).masked_fill(stop[:, None], 0.)


def ground(env, xy):
    """센서와 동일한 정적 메시를 수직으로 조회한다. 정책 관측에는 추가하지 않는다."""
    from isaaclab.utils.warp import raycast_mesh

    sensor = env.scene["height_scanner"]
    mesh = sensor.meshes[sensor.cfg.mesh_prim_paths[0]]
    starts = torch.cat((xy, torch.full_like(xy[..., :1], 20.)), dim=-1)
    rays = torch.zeros_like(starts)
    rays[..., 2] = -1.
    hits = raycast_mesh(starts, rays, mesh, max_dist=40.)[0]
    return hits[..., 2]


def plane(z):
    """중앙 및 앞뒤·좌우 30cm 표본. 수직 단차를 그대로 경사로 추종하지 않게 제한한다."""
    dx = (z[:, 1] - z[:, 2]) / .6
    dy = (z[:, 3] - z[:, 4]) / .6
    gradient = torch.stack((dx, dy), dim=1)
    gradient = gradient / (gradient.norm(dim=1, keepdim=True) / .5).clamp_min(1.)
    normal = F.normalize(torch.cat((-gradient, torch.ones_like(z[:, :1])), dim=1), dim=1)
    return z.median(dim=1).values, normal


def surface(env):
    """제어 스텝마다 한 번만 조회하고 같은 스텝의 보상 항목들이 공유한다."""
    if getattr(env, "_v150_tick", None) != env.common_step_counter:
        data = env.scene["robot"].data
        foot = data.body_link_pos_w[:, env.v150_feet]
        center = data.root_link_pos_w[:, None, :2] + env.v150_probes
        z = ground(env, torch.cat((center, foot[..., :2]), dim=1))
        # 미감지 표본은 대체해 학습하지 않고 해당 스텝의 수치 오류로 처리한다.
        z = z.masked_fill(~z.isfinite(), float("nan"))
        height, normal = plane(z[:, :5])
        env._v150_surface = (data.root_link_pos_w[:, 2] - height, normal, foot[..., 2] - z[:, 5:])
        env._v150_tick = env.common_step_counter
    return env._v150_surface


def spawn(env, env_ids):
    """기본 관절 자세에서 네 발의 높이 잔차를 줄인다. 경사 열은 중앙 평탄부 밖에서도 출발한다."""
    from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

    robot = env.scene["robot"]
    n = len(env_ids)
    ids = env_ids
    center = env.scene.env_origins[ids, :2]
    angles = torch.randint(8, (n,), device=env.device) * (math.pi / 4)
    jitter = torch.rand_like(center) * .4 - .2
    # 경사 타일의 중심 평탄부를 벗어나되 타일 끝과는 1m 이상 거리를 둔다.
    slope = (env.scene.terrain.terrain_types[ids] >= 16) & (ids >= env.v150_flat)
    side = torch.randint(4, (n,), device=env.device) * (math.pi / 2)
    offset = torch.stack((side.cos(), side.sin()), dim=1) * 2.35
    xy = center + jitter + torch.where(slope[:, None], offset, 0.)
    roll, pitch = torch.zeros_like(angles), torch.zeros_like(angles)
    for k in range(4):
        q = quat_from_euler_xyz(roll, pitch, angles)
        feet = quat_apply(q[:, None].expand(-1, 4, -1).reshape(-1, 4),
                          env.v150_rest.expand(n, -1, -1).reshape(-1, 3)).view(n, 4, 3)
        target = ground(env, xy[:, None, :] + feet[..., :2]) - feet[..., 2]
        if k < 3:
            delta = target @ env.v150_fit
            roll = (roll + .8 * delta[:, 0]).clamp(-.48, .48)
            pitch = (pitch + .8 * delta[:, 1]).clamp(-.48, .48)
    if not torch.isfinite(target).all():
        raise RuntimeError("스폰 지면 감지 실패")
    z = target.amax(dim=1, keepdim=True) + .035 / math.cos(math.radians(25)) + .004
    robot.write_root_pose_to_sim(torch.cat((xy, z, q), dim=1), env_ids=ids)
    robot.write_root_velocity_to_sim(xy.new_zeros(n, 6), env_ids=ids)


def level_change(totals, failed, complete):
    """주행 명령 누적 거리와 같은 방향 진행량, 이동·회전 오차를 사용한다."""
    duration, requested, progress, linear, angular = totals.unbind(dim=1)
    ratio = progress / requested.clamp_min(.01)
    xy = linear / duration.clamp_min(.01)
    yaw = angular / duration.clamp_min(.01)
    enough = requested >= 1.2
    up = complete & ~failed & enough & (ratio >= .70) & (xy <= .15) & (yaw <= .20)
    down = failed | (complete & enough & ((ratio < .40) | (xy > .26) | (yaw > .35)))
    return up.long() - down.long()


def terrain_stats(env):
    """직전 기록 이후 종료한 훈련 에피소드를 출발 지형별로 합산한다."""
    rows = {}
    for index, name in enumerate(("flat", *TYPES)):
        values = env.v150_stats[env.v150_kind == index].sum(dim=0).tolist()
        count, survived, contact, tipped, outside, level, duration, requested, progress, linear, angular = values
        rows[name] = dict(episodes=int(count), survived=int(survived), contact=int(contact),
                          overturn=int(tipped), outside=int(outside), mean_level=level / count if count else None,
                          commanded_m=requested, progress_m=progress, ratio=progress / requested if requested else None,
                          xy=linear / duration if duration else None, yaw=angular / duration if duration else None)
    env.v150_stats.zero_()
    return rows


def curriculum(env, env_ids):
    terrain = env.scene.terrain
    if not hasattr(env, "v150_totals"):
        env.v150_flat = env.num_envs // 4
        idx = torch.arange(env.num_envs, device=env.device)
        terrain.terrain_types[:] = (idx - env.v150_flat).remainder(20)
        terrain.terrain_levels[:env.v150_flat] = 0
        column_kind = [i for i, p in enumerate(PROPORTIONS, 1) for _ in range(round(p * 20))]
        env.v150_kind = idx.new_tensor(column_kind)[terrain.terrain_types]
        env.v150_kind[:env.v150_flat] = 0
        env.v150_stats = torch.zeros(env.num_envs, 11, device=env.device)
        env.v150_totals = torch.zeros(env.num_envs, 5, device=env.device)
        env.v150_probes = env.v150_totals.new_tensor(PROBES)
        env.v150_rest = env.v150_totals.new_tensor(FEET)
        x, y, _ = env.v150_rest.unbind(dim=1)
        env.v150_fit = torch.linalg.pinv(torch.stack((y, -x, torch.ones_like(x)), dim=1)).T
        env.v150_feet, names = env.scene["robot"].find_bodies(".*_foot")
        if len(names) != 4:
            raise RuntimeError(f"발 링크 구성 불일치 {names}")
        env.v150_moves = torch.zeros(2, device=env.device)
    ids = env_ids
    levels = terrain.terrain_levels
    rough = ids >= env.v150_flat
    done = env.termination_manager
    contact = done.get_term("body_contact")[ids]
    tipped = done.get_term("overturn")[ids]
    outside = done.get_term("terrain_out_of_bounds")[ids]
    failed = done.terminated[ids] | outside
    complete = done.get_term("time_out")[ids] & ~failed
    totals = env.v150_totals[ids]
    ended = (failed | complete) & (totals[:, 0] > 0)
    counts = torch.stack((ended, complete, contact, tipped, outside, levels[ids]), dim=1)
    env.v150_stats[ids] += torch.cat((counts.float(), totals), dim=1) * ended[:, None]
    delta = level_change(totals, failed, complete) * (ended & rough).long()
    new = (levels[ids] + delta).clamp(0, 9)
    env.v150_moves += torch.stack(((new > levels[ids]).sum(), (new < levels[ids]).sum()))
    levels[ids] = new
    origins = terrain.terrain_origins[new, terrain.terrain_types[ids]]
    # NVIDIA 80×160m 지형 양 끝의 20m 평면 띠. 실제 험지 타일 200개는 변경하지 않는다.
    flat = torch.stack((torch.where(ids % 2 == 0, -50., 50.),
                        (ids // 2).float().remainder(32) * 4.5 - 69.75,
                        torch.zeros_like(ids, dtype=torch.float32)), dim=1)
    terrain.env_origins[ids] = torch.where(rough[:, None], origins, flat)
    env.v150_totals[ids] = 0.
    return levels[env.v150_flat:].float().mean()


def velocity_reward(env):
    """저속 명령에 민감한 추종 보상. 정지와 역행 시에는 승급용 진행량을 얻지 못한다."""
    cmd = env.command_manager.get_command("base_velocity")
    data = env.scene["robot"].data
    vel = data.root_lin_vel_b[:, :2]
    xy = (vel - cmd[:, :2]).norm(dim=1)
    yaw = (data.root_ang_vel_b[:, 2] - cmd[:, 2]).abs()
    requested = cmd[:, 0].abs()
    progress = torch.minimum(cmd[:, 0].sign() * vel[:, 0], requested)
    env.v150_totals += env.step_dt * torch.stack((torch.ones_like(xy), requested, progress, xy, yaw), dim=1)
    return torch.exp(-xy / .30)


def support(env):
    height, _, _ = surface(env)
    return .5 - 3.5 * ((.42 - height) / .10).clamp(0., 1.).square()


def clearance(env):
    _, _, above = surface(env)
    speed = env.scene["robot"].data.body_link_lin_vel_w[:, env.v150_feet, :2].norm(dim=2)
    return torch.exp(-((above - .10).square() * torch.tanh(2. * speed)).sum(dim=1) / .05)


def relative_tilt(up, normal):
    # 경사에서 수평 유지와 지면 정렬 사이의 자세를 허용하되 횡방향 기울기는 계속 감점한다.
    offset = normal[:, :2]
    along = ((up[:, :2] * offset).sum(1) / offset.square().sum(1).clamp_min(1.e-6)).clamp(0., 1.)
    relative = (up[:, :2] - along[:, None] * offset).norm(dim=1)
    return relative + 2. * (math.cos(math.radians(30)) - up[:, 2]).clamp_min(0.)


def orientation(env):
    from isaaclab.utils.math import quat_apply

    data = env.scene["robot"].data
    up = quat_apply(data.root_link_quat_w, -data.GRAVITY_VEC_W)
    return relative_tilt(up, surface(env)[1])


def motion(env):
    data = env.scene["robot"].data
    vertical = (data.root_link_lin_vel_w * surface(env)[1]).sum(dim=1)
    return .8 * vertical.square() + .2 * data.root_ang_vel_b[:, :2].abs().sum(dim=1)


def slip(env, asset_cfg, sensor_cfg, threshold):
    forces = env.scene[sensor_cfg.name].data.net_forces_w_history[:, :, sensor_cfg.body_ids]
    touching = forces.norm(dim=-1).amax(dim=1) > threshold
    velocity = env.scene[asset_cfg.name].data.body_link_lin_vel_w[:, asset_cfg.body_ids]
    normal = surface(env)[1][:, None]
    tangent = velocity - (velocity * normal).sum(dim=2, keepdim=True) * normal
    return (tangent.norm(dim=2) * touching).sum(dim=1)


def acceleration(env, asset_cfg):
    return env.scene[asset_cfg.name].data.joint_acc[:, asset_cfg.joint_ids].norm(dim=1)


def joint_speed(env, asset_cfg):
    return env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids].norm(dim=1)


def configure(args):
    import isaaclab.envs.mdp as mdp
    from isaaclab.managers import RewardTermCfg, TerminationTermCfg
    from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
    from isaaclab_tasks.utils import parse_env_cfg
    from spot_vision_flat import configure_vision
    from train_blind_rough_flat import TASK

    class Segments(mdp.UniformVelocityCommand):
        def _resample_command(self, env_ids):
            self.vel_command_b[env_ids] = sample_commands(self.command_counter[env_ids] == 0)

    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.scene.robot.spawn.usd_path = str(args.robot)
    terrain = cfg.scene.terrain
    gen = ROUGH_TERRAINS_CFG.replace(seed=args.seed, curriculum=True)
    if ((gen.num_rows, gen.num_cols, tuple(gen.size), gen.border_width) != (10, 20, (8., 8.), 20.)
            or tuple(gen.sub_terrains) != TYPES or gen.border_height <= 0
            or tuple(t.proportion for t in gen.sub_terrains.values()) != PROPORTIONS):
        raise ValueError("10×20 지형 배치 확인 필요")
    terrain.terrain_generator = gen
    terrain.max_init_terrain_level = 1
    terrain.visual_material = None
    terrain.debug_vis = False
    cfg.curriculum.terrain_levels.func = curriculum
    cfg.curriculum.terrain_levels.params = {}
    cfg.episode_length_s = 18.
    configure_vision(cfg)
    cfg.observations.policy.enable_corruption = False
    cfg.events.push_robot = None
    cfg.events.add_base_mass = None
    cfg.events.reset_base.func = spawn
    cfg.events.reset_base.params = {}
    cfg.events.reset_robot_joints.params.update(position_range=(0., 0.), velocity_range=(0., 0.))
    cmd = cfg.commands.base_velocity
    cmd.class_type = Segments
    cmd.debug_vis = False
    cmd.rel_standing_envs = .2
    cmd.resampling_time_range = (3., 3.)
    cmd.ranges.lin_vel_x = (-.30, .40)
    cmd.ranges.lin_vel_y = (0., 0.)
    cmd.ranges.ang_vel_z = (-.40, .40)
    c = cfg.terminations.body_contact.params
    if c["sensor_cfg"].body_names != ["body", ".*leg"] or c["threshold"] != 1.:
        raise ValueError("기존 2116 접촉 기준과 다름")
    cfg.terminations.overturn = TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": math.radians(55)})
    r = cfg.rewards
    r.base_linear_velocity = RewardTermCfg(func=velocity_reward, weight=5.)
    r.base_angular_velocity.params["std"] = .5
    r.foot_clearance = RewardTermCfg(func=clearance, weight=.5)
    r.base_motion = RewardTermCfg(func=motion, weight=-2.)
    r.base_orientation = RewardTermCfg(func=orientation, weight=-3.)
    r.load_support = RewardTermCfg(func=support, weight=1.)
    r.gait.weight = 6.
    r.joint_pos.params["stand_still_scale"] = 1.5
    r.foot_slip.func = slip
    r.joint_acc.func = acceleration
    r.joint_vel.func = joint_speed
    return cfg
