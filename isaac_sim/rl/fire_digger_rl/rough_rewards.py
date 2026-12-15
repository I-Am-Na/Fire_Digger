"""Spot의 험지 비교 학습에 쓸 발 높이, 발 디딤과 몸통 자세 보상을 설정한다.
지형 높이표, 월드 장애물 위치와 Isaac Lab의 발 접촉 센서를 사용한다.
기존 Spot 보상 관리자를 통해 계산하며 실행 정책의 관측 입력을 추가하지 않는다.
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from isaaclab.utils.math import quat_apply_inverse
from isaaclab_tasks.manager_based.locomotion.velocity.config.spot import mdp as spot_mdp

from .mdp import ground_height


def _support_normal(env, data, world_dir):
    xy = data.root_pos_w[:, None, :2]
    # 몸통 주변 수평 0.6 m 간격의 평균 높이 차이로 지지면 방향을 추정한다.
    offsets = xy.new_tensor(((0.3, 0), (-0.3, 0), (0, 0.3), (0, -0.3)))
    heights = ground_height(env, xy + offsets, world_dir)
    dx = (heights[:, 0] - heights[:, 1]) / 0.6
    dy = (heights[:, 2] - heights[:, 3]) / 0.6
    return F.normalize(torch.stack((-dx, -dy, torch.ones_like(dx)), dim=1), dim=1)


def _obstacle_footprints(env, xy, world_dir):
    if not hasattr(env, "fd_obstacle_footprints"):
        world = json.loads((Path(world_dir) / "world_gt.json").read_text())
        obstacles = [obj for group in ("rocks", "logs", "stumps", "litter") for obj in world[group]]
        values = []
        for obj in obstacles:
            yaw = math.radians(obj.get("yaw_deg", 0.0))
            values.append((obj["x"], obj["y"], math.cos(yaw), math.sin(yaw),
                           obj.get("length_m", 0.0) / 2, obj["radius_m"]))
        env.fd_obstacle_footprints = xy.new_tensor(values).reshape(-1, 6)
    return env.fd_obstacle_footprints


def _gait_scale(env, asset_cfg, world_dir):
    if getattr(env, "fd_gait_step", None) == env.common_step_counter:
        return env.fd_gait_scale

    data = env.scene[asset_cfg.name].data
    cmd = env.command_manager.get_command("base_velocity")
    speed = cmd[:, :2].norm(dim=1)
    normal = _support_normal(env, data, world_dir)
    slope = torch.rad2deg(torch.atan2(normal[:, :2].norm(dim=1), normal[:, 2]))
    ease = torch.minimum(((speed - 0.10) / 0.25).clamp(0, 1), (1 - cmd[:, 2].abs() / 0.45).clamp(0, 1))
    ease = torch.minimum(ease, ((15 - slope) / 7).clamp(0, 1))

    xy = data.root_pos_w[:, :2]
    footprints = _obstacle_footprints(env, xy, world_dir)
    if footprints.shape[0]:
        delta = xy[:, None] - footprints[:, :2]
        axis, half_length, radius = footprints[:, 2:4], footprints[:, 4], footprints[:, 5]
        along = (delta * axis).sum(dim=-1).clamp(-half_length, half_length)
        distance = (delta - along[..., None] * axis).norm(dim=-1) - radius
        ease = torch.minimum(ease, ((distance.min(dim=1).values - 0.55) / 0.40).clamp(0, 1))

    env.fd_gait_scale = 0.35 + 0.65 * ease
    env.fd_gait_step = env.common_step_counter
    return env.fd_gait_scale


class RoughGaitReward(spot_mdp.GaitReward):
    """기존 대각선 보행 점수에 속도 명령·지형별 배율을 곱한다."""

    def __call__(self, env, std, max_err, velocity_threshold, synced_feet_pair_names, asset_cfg, sensor_cfg, world_dir):
        reward = super().__call__(env, std, max_err, velocity_threshold, synced_feet_pair_names, asset_cfg, sensor_cfg)
        return reward * _gait_scale(env, asset_cfg, world_dir)


def rough_air_time_variance(env, sensor_cfg, asset_cfg, world_dir):
    return spot_mdp.air_time_variance_penalty(env, sensor_cfg) * _gait_scale(env, asset_cfg, world_dir)


def rough_air_time(env, asset_cfg, sensor_cfg, mode_time, velocity_threshold):
    sensor = env.scene.sensors[sensor_cfg.name]
    stance = sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    air = sensor.data.current_air_time[:, sensor_cfg.body_ids]
    phase = torch.maximum(stance, air) / mode_time
    score = mode_time * phase * torch.exp(1 - phase)

    data = env.scene[asset_cfg.name].data
    cmd = env.command_manager.get_command("base_velocity")
    # 실제 움직임이 명령 방향과 일치할 때만 이동 중 발 디딤 점수를 준다.
    target = torch.cat((cmd[:, :2], 0.4 * cmd[:, 2:3]), dim=1)
    velocity = torch.cat((data.root_lin_vel_b[:, :2], 0.4 * data.root_ang_vel_b[:, 2:3]), dim=1)
    magnitude = target.norm(dim=1)
    progress = ((velocity * target).sum(dim=1) / (0.5 * magnitude.square()).clamp_min(1e-6)).clamp(0, 1)
    moving = (magnitude > 0) | (data.root_lin_vel_b[:, :2].norm(dim=1) > velocity_threshold)
    standing = (stance - air).clamp(-mode_time, mode_time)
    return torch.where(moving[:, None], score * progress[:, None], standing).sum(dim=1)


def rough_base_orientation(env, asset_cfg, world_dir, support_tolerance_deg, upright_tolerance_deg):
    data = env.scene[asset_cfg.name].data
    normal_b = quat_apply_inverse(data.root_quat_w, _support_normal(env, data, world_dir))
    gravity_up = -data.projected_gravity_b
    relative = torch.atan2(normal_b[:, :2].norm(dim=1), normal_b[:, 2])
    upright = torch.atan2(gravity_up[:, :2].norm(dim=1), gravity_up[:, 2])
    relative_excess = (relative - math.radians(support_tolerance_deg)).clamp_min(0)
    upright_excess = (upright - math.radians(upright_tolerance_deg)).clamp_min(0)
    return torch.minimum(relative_excess, upright_excess)


def configure_rough_rewards(rewards):
    """기존 Spot 구성에 1차 험지 비교용 값만 적용한다."""
    ground = {"world_dir": rewards.foot_clearance.params["world_dir"]}
    rewards.foot_clearance.params["high_scale"] = 0.25
    rewards.air_time.func = rough_air_time
    rewards.gait.func = RoughGaitReward
    rewards.gait.params.update(ground)
    rewards.air_time_variance.func = rough_air_time_variance
    rewards.air_time_variance.params.update(ground, asset_cfg=rewards.gait.params["asset_cfg"])
    rewards.base_orientation.func = rough_base_orientation
    rewards.base_orientation.params.update(ground, support_tolerance_deg=15.0, upright_tolerance_deg=6.0)
