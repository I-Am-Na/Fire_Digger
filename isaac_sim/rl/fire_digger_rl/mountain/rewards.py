"""산지 특화 보상 함수 (Spot + 접힌 팔/갈퀴 기준, 기존 강화학습문제점.png 6대 문제 완전 해결).

핵심 개선:
1) slope_aligned_orientation_l2: 월드 수직 대신 직하방 0.6×0.6 m 최소자승 평면 법선(최대 25°) 정렬
2) quantile_base_height_l2: 몸통 직하방 0.55×0.55 m 패치 80% 분위수(h_80%) 기준 Spot 목표 지상고 0.55 m
3) swing_foot_clearance_l2: Raycast 국소 지면(돌·통나무·그루터기 반영) + 단방향 최소 높이(0.14 m) 페널티
4) foot_stumble_penalty: ||F_xy|| > 3 * |F_z| 걸림 충격 페널티
5) feet_air_time_reward: 강제 대각선 gait / air_time_variance 제거, 명령>0.1 m/s 시 0.25~0.45 s 체공 보상
6) joint_acc_l2_indexed / joint_torques_l2_indexed: asset_cfg.joint_ids 정확 슬라이싱 (기존 전체 합산 버그 수정)
7) 초기 0.1× -> 1.0× 정규화 페널티 선형 램프업 지원
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .math_core import (
    compute_foot_stumble_penalty,
    compute_quantile_base_height_l2,
    compute_slope_aligned_orientation_l2,
    compute_swing_foot_clearance_penalty,
    fit_macro_plane_normal,
    make_grid_xy,
)
from .observations import LOCAL_SCAN_LEN_X, LOCAL_SCAN_RES, LOCAL_SCAN_WID_Y

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _get_local_scan_xy_and_hits(env: ManagerBasedRLEnv, sensor_name: str = "height_scanner"):
    sensor = env.scene.sensors[sensor_name]
    hit_w = sensor.data.ray_hits_w  # (N, M, 3)
    base_z = env.scene["robot"].data.root_pos_w[:, 2:3]
    hit_z = torch.where(torch.isfinite(hit_w[..., 2]), hit_w[..., 2], base_z - 0.55)

    xy_local = getattr(env, "_fd_local_grid_xy", None)
    if xy_local is None or xy_local.shape[0] != hit_z.shape[1]:
        xy_local = make_grid_xy(LOCAL_SCAN_LEN_X, LOCAL_SCAN_WID_Y, LOCAL_SCAN_RES, device=env.device)
        env._fd_local_grid_xy = xy_local
    return xy_local, hit_w, hit_z


def _reg_ramp_scale(env: ManagerBasedRLEnv, ramp_steps: int = 12000, min_scale: float = 0.1) -> float:
    """정규화 페널티 초기 0.1× -> 1.0× 선형 램프업 스케일."""
    if ramp_steps <= 0:
        return 1.0
    frac = min(1.0, float(env.common_step_counter) / float(ramp_steps))
    return min_scale + (1.0 - min_scale) * frac


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    std: float = 0.5,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    err = torch.sum((cmd - robot.data.root_lin_vel_b[:, :2]).square(), dim=-1)
    return torch.exp(-err / (std * std))


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv,
    std: float = 0.5,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    cmd_w = env.command_manager.get_command(command_name)[:, 2]
    err = (cmd_w - robot.data.root_ang_vel_b[:, 2]).square()
    return torch.exp(-err / (std * std))


def slope_aligned_orientation_l2(
    env: ManagerBasedRLEnv,
    sensor_name: str = "height_scanner",
    patch_half_m: float = 0.30,
    max_slope_deg: float = 25.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """직하방 0.6×0.6 m 최소자승 평면 피팅 기반 거시 지면 법선 정렬 오차 제곱."""
    xy_local, _, hit_z = _get_local_scan_xy_and_hits(env, sensor_name=sensor_name)
    patch_mask = (xy_local[:, 0].abs() <= patch_half_m + 1e-4) & (xy_local[:, 1].abs() <= patch_half_m + 1e-4)
    normal_w, _ = fit_macro_plane_normal(xy_local[patch_mask], hit_z[:, patch_mask], max_slope_deg=max_slope_deg)
    env._fd_macro_normal_w = normal_w
    robot = env.scene[asset_cfg.name]
    return compute_slope_aligned_orientation_l2(robot.data.root_quat_w, normal_w)


def quantile_base_height_l2(
    env: ManagerBasedRLEnv,
    sensor_name: str = "height_scanner",
    target_height_m: float = 0.55,
    patch_half_m: float = 0.275,
    quantile: float = 0.80,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Spot 배 직하방 0.55×0.55 m 패치 내 지면 스캔 80% 분위수(h_80%) 기준 높이 오차 제곱."""
    xy_local, _, hit_z = _get_local_scan_xy_and_hits(env, sensor_name=sensor_name)
    patch_mask = (xy_local[:, 0].abs() <= patch_half_m + 1e-4) & (xy_local[:, 1].abs() <= patch_half_m + 1e-4)
    base_z = env.scene[asset_cfg.name].data.root_pos_w[:, 2]
    return compute_quantile_base_height_l2(
        base_z=base_z,
        underbelly_ground_z=hit_z[:, patch_mask],
        target_height_m=target_height_m,
        quantile=quantile,
    )


def swing_foot_clearance_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    contact_sensor_cfg: SceneEntityCfg,
    sensor_name: str = "height_scanner",
    target_clearance_m: float = 0.14,
    contact_threshold_n: float = 1.0,
) -> torch.Tensor:
    """유각기 발 단방향 최소 여유 높이 페널티 (Raycast 국소 표면 높이 기반 — 돌·그루터기·통나무 반영)."""
    robot = env.scene[asset_cfg.name]
    foot_pos_w = robot.data.body_pos_w[:, asset_cfg.body_ids, :]  # (N, 4, 3)
    foot_vel_xy = torch.linalg.vector_norm(robot.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)

    _, hit_w, hit_z = _get_local_scan_xy_and_hits(env, sensor_name=sensor_name)
    # 각 발 xy에 가장 가까운 Raycast 히트점의 실제 장애물/지면 높이를 사용
    dist_sq = torch.sum((foot_pos_w[:, :, None, :2] - hit_w[:, None, :, :2]).square(), dim=-1)  # (N, 4, M)
    nearest_idx = torch.argmin(dist_sq, dim=-1)  # (N, 4)
    foot_ground_z = torch.gather(hit_z, dim=1, index=nearest_idx)

    contact_sensor = env.scene.sensors[contact_sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, contact_sensor_cfg.body_ids, :]
    in_contact = torch.linalg.vector_norm(forces, dim=-1) > contact_threshold_n

    # 평가 진단용 최신 상대 발 높이 캐시
    env._fd_last_foot_rel_h = (foot_pos_w[..., 2] - foot_ground_z).detach()
    return compute_swing_foot_clearance_penalty(
        foot_z=foot_pos_w[..., 2],
        foot_ground_z=foot_ground_z,
        foot_xy_speed=foot_vel_xy,
        in_contact=in_contact,
        target_clearance_m=target_clearance_m,
    )


def foot_stumble_penalty(
    env: ManagerBasedRLEnv,
    contact_sensor_cfg: SceneEntityCfg,
    horiz_to_vert_ratio: float = 3.0,
) -> torch.Tensor:
    """발 수평 충격력이 수직 반력을 압도할 때 걸림 페널티."""
    contact_sensor = env.scene.sensors[contact_sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, contact_sensor_cfg.body_ids, :]
    pen = compute_foot_stumble_penalty(forces, horiz_to_vert_ratio=horiz_to_vert_ratio)
    env._fd_last_stumble_count = pen.detach()
    return pen


def feet_air_time_reward(
    env: ManagerBasedRLEnv,
    contact_sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    min_air_time_s: float = 0.25,
    max_air_time_s: float = 0.45,
    cmd_threshold: float = 0.10,
) -> torch.Tensor:
    """명령 속도 > 0.1 m/s일 때 0.25~0.45 s 체공 후 접지 시 보상 (대각선 gait 강제 제거)."""
    sensor = env.scene.sensors[contact_sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt)[:, contact_sensor_cfg.body_ids]
    last_air = sensor.data.last_air_time[:, contact_sensor_cfg.body_ids]
    # 0.25 s 이상 체공 시 양수 보상, 0.45 s 초과는 포화시켜 과도한 점프 방지
    air_score = (last_air.clamp(max=max_air_time_s) - min_air_time_s) * first_contact.float()
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.linalg.vector_norm(cmd[:, :2], dim=-1) > cmd_threshold) | (cmd[:, 2].abs() > cmd_threshold)
    return air_score.sum(dim=-1) * moving.float()


def action_rate_l2_ramped(env: ManagerBasedRLEnv, ramp_steps: int = 12000) -> torch.Tensor:
    scale = _reg_ramp_scale(env, ramp_steps=ramp_steps)
    diff = env.action_manager.action - env.action_manager.prev_action
    return diff.square().sum(dim=-1) * scale


def joint_acc_l2_indexed(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ramp_steps: int = 12000,
) -> torch.Tensor:
    """joint_ids를 정확히 슬라이싱하는 관절 가속도 페널티 (기존 전체 관절 합산 버그 수정)."""
    scale = _reg_ramp_scale(env, ramp_steps=ramp_steps)
    acc = env.scene[asset_cfg.name].data.joint_acc[:, asset_cfg.joint_ids]
    return acc.square().sum(dim=-1) * scale


def joint_torques_l2_indexed(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ramp_steps: int = 12000,
) -> torch.Tensor:
    scale = _reg_ramp_scale(env, ramp_steps=ramp_steps)
    tau = env.scene[asset_cfg.name].data.applied_torque[:, asset_cfg.joint_ids]
    return tau.square().sum(dim=-1) * scale


def normal_lin_vel_z_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ramp_steps: int = 12000,
) -> torch.Tensor:
    """거시 지면 법선 방향 수직 튀어오름 속도 제곱 페널티 (오르막 전진 속도는 감점하지 않음!)."""
    scale = _reg_ramp_scale(env, ramp_steps=ramp_steps)
    robot = env.scene[asset_cfg.name]
    normal_w = getattr(env, "_fd_macro_normal_w", None)
    if normal_w is None:
        v_normal = robot.data.root_lin_vel_b[:, 2]
    else:
        v_normal = (robot.data.root_lin_vel_w * normal_w).sum(dim=-1)
    return v_normal.square() * scale


# ── 상위 10 Hz 목표 주행 전용 보상 함수 ──
def compute_high_level_step_reward(
    prev_goal_dist: torch.Tensor,
    curr_goal_dist: torch.Tensor,
    detrended_grid: torch.Tensor,
    grid_xy: torch.Tensor,
    accum_ang_vel_xy_sq: torch.Tensor,
    accum_stumble_count: torch.Tensor,
    goal_radius_m: float = 0.50,
    fatal_step_m: float = 0.25,
    safe_radius_m: float = 0.65,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """상위 1스텝(하위 5스텝) 보상 계산 -> (total_reward, reached_goal, fatal_obstacle_hit)."""
    # 1) 목표 접근 진행 보상 + 도달 보너스
    progress = (prev_goal_dist - curr_goal_dist).clamp(-1.0, 1.0)
    reached = curr_goal_dist < goal_radius_m
    r_progress = 2.0 * progress + 15.0 * reached.float()

    # 2) 치명 장애물(단차 > 0.25 m: 나무·대바위·높은 그루터기) 안전거리(0.65 m) 반비례 페널티
    radii = torch.linalg.vector_norm(grid_xy, dim=-1).unsqueeze(0)  # (1, M)
    obstacle_mask = detrended_grid > fatal_step_m
    inf_r = torch.where(obstacle_mask, radii.expand_as(detrended_grid), torch.full_like(detrended_grid, 10.0))
    min_obs_dist = inf_r.min(dim=-1).values
    near_mask = min_obs_dist < safe_radius_m
    r_obs = -torch.where(near_mask, (safe_radius_m / min_obs_dist.clamp_min(0.15) - 1.0), torch.zeros_like(min_obs_dist))
    fatal_hit = min_obs_dist < 0.35

    # 3) 하위 자세 불안정 피드백 페널티 (상체 롤·피치 흔들림 에너지 + 발 걸림 충격)
    r_instab = -0.15 * accum_ang_vel_xy_sq - 0.30 * accum_stumble_count

    return r_progress + r_obs + r_instab, reached, fatal_hit
