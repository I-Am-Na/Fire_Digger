"""공개 Spot Vision의 보상 12개와 험지 하중 지지 항목을 구성한다.
Isaac Lab의 10×20 ROUGH_TERRAINS_CFG와 기존 장착형 Spot을 연결한다.
고정 손목 하중을 몸체에 합산하고 장기 학습의 접촉 종료 조건은 2116과 맞춘다.
"""
import math

import spot_vision_flat as vision
from train_blind_rough_flat import TASK

# prepare_spot.py가 저장한 body 기준 arm0_link_wr1 원점. 입력 USD 해시는 실행 전 검사한다.
WRIST = (0.3833481015558063, 0., 0.32906486939525864)
PAYLOAD = dict(base_kg=(0., 3.5), wrist_kg=(0., .3),
               com_ranges=((-0.15, .05), (-.03, .03), (-.02, .06)), wrist_xyz=WRIST)


def joint_powers_l1(env):
    data = env.scene["robot"].data
    return (data.applied_torque * data.joint_vel).abs().sum(dim=1)


def load_support(env, min_height, drop_range):
    """가운데 3×3 높이 중앙값으로 단일 돌의 영향을 줄인다. 정상 높이 이상은 동일 점수."""
    import torch

    hits = env.scene["height_scanner"].data.ray_hits_w
    center = hits[..., 2].reshape(-1, 11, 17)[:, 4:7, 7:10].flatten(1)
    ground = center.median(dim=1).values
    height = env.scene["robot"].data.root_link_pos_w[:, 2] - ground
    drop = ((min_height - height) / drop_range).clamp(0., 1.)
    return torch.where(torch.isfinite(ground), .5 - 3.5 * drop.square(), -3.)


def rewards(mdp, term, entity):
    def contact(pattern):
        return entity("contact_forces", body_names=pattern)

    tracking = dict(command_name="base_velocity", std=.5)
    return {
        "rew_lin_vel_xy": term(func=mdp.track_lin_vel_xy_exp, weight=2., params=tracking.copy()),
        "rew_ang_vel_z": term(func=mdp.track_ang_vel_z_exp, weight=1., params=tracking.copy()),
        "rew_feet_air_time": term(func=mdp.feet_air_time, weight=.25, params=dict(
            sensor_cfg=contact(".*_foot"), command_name="base_velocity", threshold=.5)),
        "pen_joint_deviation": term(func=mdp.joint_deviation_l1, weight=-.1,
                                    params=dict(asset_cfg=entity("robot", joint_names=".*"))),
        "pen_undesired_contacts": term(func=mdp.undesired_contacts, weight=-1.,
                                       params=dict(sensor_cfg=contact(".*_uleg"), threshold=1.)),
        "pen_feet_slide": term(func=mdp.feet_slide, weight=-.025, params=dict(
            sensor_cfg=contact(".*_foot"), asset_cfg=entity("robot", body_names=".*_foot"))),
        "pen_lin_vel_z": term(func=mdp.lin_vel_z_l2, weight=-2.),
        "pen_ang_vel_xy": term(func=mdp.ang_vel_xy_l2, weight=-.1),
        "pen_action_rate": term(func=mdp.action_rate_l2, weight=-.05),
        "pen_joint_accel": term(func=mdp.joint_acc_l2, weight=-2.5e-7),
        "pen_joint_powers": term(func=joint_powers_l1, weight=-.001),
        "pen_flat_orientation": term(func=mdp.flat_orientation_l2, weight=-5.),
        "load_support": term(func=load_support, weight=1., params=dict(min_height=.42, drop_range=.10)),
    }


def combine_payload(mass, center, inertia, base, offset, tip, wrist):
    """몸체는 Isaac Lab 방식으로 관성을 질량비로 조정하고 손목 점질량은 평행축 정리로 합산한다."""
    import torch

    body = mass + base
    total = body + tip
    shifted = center + offset
    delta = center.new_tensor(wrist) - shifted
    combined = shifted + (tip / total)[:, None] * delta
    eye = torch.eye(3, device=center.device, dtype=center.dtype)
    parallel = delta.square().sum(1)[:, None, None] * eye - delta[:, :, None] * delta[:, None, :]
    moment = inertia.reshape(-1, 3, 3) * (body / mass)[:, None, None]
    moment += (body * tip / total)[:, None, None] * parallel
    return total, combined, moment.flatten(1)


def randomize_payload(env, env_ids, base_kg, wrist_kg, com_ranges, wrist_xyz):
    import torch

    robot = env.scene["robot"]
    view = robot.root_physx_view
    ids = torch.arange(env.num_envs) if env_ids is None else env_ids.cpu()
    body = robot.body_names.index("body")
    masses = view.get_masses().clone()
    coms = view.get_coms().clone()
    inertia = view.get_inertias().clone()
    ranges = masses.new_tensor([base_kg, wrist_kg, *com_ranges])
    samples = ranges[:, 0] + torch.rand(len(ids), 5, device=masses.device) * (ranges[:, 1] - ranges[:, 0])
    mass, center, tensor = combine_payload(
        masses[ids, body], coms[ids, body, :3], inertia[ids, body],
        samples[:, 0], samples[:, 2:], samples[:, 1], wrist_xyz)
    masses[ids, body], coms[ids, body, :3], inertia[ids, body] = mass, center, tensor
    view.set_masses(masses, ids)
    view.set_coms(coms, ids)
    view.set_inertias(inertia, ids)
    torch.testing.assert_close(view.get_masses()[ids, body], mass, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(view.get_coms()[ids, body, :3], center, rtol=1e-5, atol=1e-5)
    env.payload_samples = samples.tolist()


def configure(args):
    import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
    from isaaclab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
    from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
    from isaaclab.utils.noise import GaussianNoiseCfg
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.scene.robot.spawn.usd_path = str(args.robot)
    terrain = cfg.scene.terrain
    terrain.terrain_generator = ROUGH_TERRAINS_CFG.replace(seed=args.seed, curriculum=True)
    gen = terrain.terrain_generator
    if (gen.num_rows, gen.num_cols) != (10, 20) or cfg.curriculum.terrain_levels is None:
        raise RuntimeError("10×20 지형 또는 커리큘럼 설정 오류")
    terrain.max_init_terrain_level = 1
    terrain.visual_material = None
    terrain.debug_vis = False
    vision.configure_vision(cfg)
    cfg.observations.policy.enable_corruption = True
    cfg.observations.policy.height_map.noise = GaussianNoiseCfg(mean=0., std=.05)
    cfg.scene.contact_forces.track_air_time = True
    cfg.rewards = rewards(mdp, RewardTermCfg, SceneEntityCfg)
    contact = cfg.terminations.body_contact.params
    if getattr(args, "long_run", False):
        # 2116 평가와 같은 SpotFlat 기본 조건을 그대로 사용한다.
        if contact["sensor_cfg"].body_names != ["body", ".*leg"] or contact["threshold"] != 1.0:
            raise ValueError("SpotFlat 몸체·다리 접촉 종료 조건 변경 감지")
    else:
        contact["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names="body")
    cfg.events.add_base_mass = EventTermCfg(func=randomize_payload, mode="startup", params=PAYLOAD.copy())
    cfg.events.reset_base.params["velocity_range"] = {}
    cfg.events.push_robot.params["velocity_range"]["yaw"] = (-math.pi / 6, math.pi / 6)
    cmd = cfg.commands.base_velocity
    cmd.debug_vis = False
    cmd.rel_standing_envs = .02
    cmd.resampling_time_range = (10., 10.)
    cmd.ranges.lin_vel_x = (-1., 1.)
    cmd.ranges.lin_vel_y = (-1., 1.)
    cmd.ranges.ang_vel_z = (-math.pi / 2, math.pi / 2)
    return cfg
