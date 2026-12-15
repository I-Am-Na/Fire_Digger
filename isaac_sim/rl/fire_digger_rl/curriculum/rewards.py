"""경사 인식 보상 함수 (평지→경사→혼합→실제맵 커리큘럼용).
기존 flat_orientation_l2(월드 수직 기준) + lin_vel_z_l2 조합은 경사에서 '잘 걷는' 로봇을 감점했다:
몸을 경사에 맞추면 orientation 감점, 수평을 유지하면 몸통 z속도 감점 → 둘 중 하나는 반드시 손해.
여기서는 HeightScan 히트점으로 국소 지면 평면(최소자승)을 추정해 지면 법선 기준으로 자세·수직속도를 평가한다.
연동: env_cfg.py (RewardsCfg), height_scanner(RayCaster 1.6×1.0 m @0.1 m).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

MAX_FIT_SLOPE_TAN = 0.70  # 35°: 추정 법선 상한 (이상치 방지)


def terrain_normal_w(env: ManagerBasedRLEnv, sensor_name: str = "height_scanner", radius_m: float = 0.55) -> torch.Tensor:
    """몸통 주변 HeightScan 히트점에 z = a·x + b·y + c 평면을 맞춰 월드 지면 법선 (N,3)을 반환한다. 스텝당 1회 캐시."""
    key = int(env.common_step_counter)
    cache = getattr(env, "_fdc_normal_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1]
    sensor = env.scene.sensors[sensor_name]
    hits = sensor.data.ray_hits_w  # (N, M, 3)
    base = env.scene["robot"].data.root_pos_w  # (N, 3)
    rel = hits[..., :2] - base[:, None, :2]
    z = hits[..., 2]
    valid = torch.isfinite(z) & (rel.square().sum(-1) <= radius_m * radius_m)
    w = valid.float()
    z = torch.where(valid, z, torch.zeros_like(z))
    x, y = torch.where(valid, rel[..., 0], 0.0), torch.where(valid, rel[..., 1], 0.0)
    n = w.sum(-1).clamp_min(1.0)
    mx, my, mz = (x * w).sum(-1) / n, (y * w).sum(-1) / n, (z * w).sum(-1) / n
    cx, cy, cz = (x - mx[:, None]) * w, (y - my[:, None]) * w, (z - mz[:, None]) * w
    sxx, syy, sxy = (cx * cx).sum(-1), (cy * cy).sum(-1), (cx * cy).sum(-1)
    sxz, syz = (cx * cz).sum(-1), (cy * cz).sum(-1)
    det = sxx * syy - sxy * sxy
    ok = (det > 1e-6) & (w.sum(-1) >= 6)
    det_s = torch.where(ok, det, torch.ones_like(det))
    a = torch.where(ok, (sxz * syy - syz * sxy) / det_s, torch.zeros_like(det))
    b = torch.where(ok, (syz * sxx - sxz * sxy) / det_s, torch.zeros_like(det))
    grad = torch.stack((a, b), dim=-1)
    g_norm = torch.linalg.vector_norm(grad, dim=-1, keepdim=True)
    grad = grad * (MAX_FIT_SLOPE_TAN / g_norm.clamp_min(MAX_FIT_SLOPE_TAN)).clamp(max=1.0)
    normal = torch.cat((-grad, torch.ones_like(grad[:, :1])), dim=-1)
    normal = normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
    env._fdc_normal_cache = (key, normal)
    return normal


def terrain_orientation_l2(
    env: ManagerBasedRLEnv, sensor_name: str = "height_scanner", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """몸통 z축과 지면 법선의 어긋남 (평지에서는 flat_orientation_l2 와 동일)."""
    robot = env.scene[asset_cfg.name]
    n_b = quat_apply_inverse(robot.data.root_quat_w, terrain_normal_w(env, sensor_name))
    return n_b[:, 0].square() + n_b[:, 1].square()


def terrain_normal_lin_vel_l2(
    env: ManagerBasedRLEnv, sensor_name: str = "height_scanner", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """지면 법선 방향 속도 제곱 (경사를 따라 오르내리는 속도는 감점하지 않음)."""
    robot = env.scene[asset_cfg.name]
    v_n = (robot.data.root_lin_vel_w * terrain_normal_w(env, sensor_name)).sum(dim=-1)
    return v_n.square()


def joint_power_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """|τ·q̇| 기계 일률 (원본 spot_vision joint_powers_l1). torque² 와 달리 하중을 '버티기만' 하는 것은 감점하지 않는다."""
    robot = env.scene[asset_cfg.name]
    tau = robot.data.applied_torque[:, asset_cfg.joint_ids]
    qd = robot.data.joint_vel[:, asset_cfg.joint_ids]
    return (tau * qd).abs().sum(dim=-1)


def joint_deviation_l1_moving(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "base_velocity",
    stand_scale: float = 1.0,
    move_scale: float = 0.5,
) -> torch.Tensor:
    """기본 자세 편차. 정지 명령에서는 1.0배, 이동 중에는 0.5배 (보폭·경사 대응 다리 자세를 과도하게 막지 않음)."""
    robot = env.scene[asset_cfg.name]
    dev = (robot.data.joint_pos[:, asset_cfg.joint_ids] - robot.data.default_joint_pos[:, asset_cfg.joint_ids]).abs().sum(-1)
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.linalg.vector_norm(cmd[:, :2], dim=-1) > 0.1) | (cmd[:, 2].abs() > 0.1)
    return dev * torch.where(moving, move_scale, stand_scale)


# ───────── 경로 기반 지형 커리큘럼 ─────────
# Isaac Lab 기본 terrain_levels_vel 은 '출발점 직선거리 > 4 m' 일 때만 승급하고 '직선거리 < 0.5·|cmd|·T' 이면 강등한다.
# 회전 명령(ang_vel_z)이 섞이면 잘 걸어도 원을 그려 직선거리가 짧아 → 생존율 99.6% 인데 평균 레벨이 2.5 → 0.8 로 붕괴했다.
# 여기서는 명령 방향으로 실제 진행한 경로 길이 / 명령 경로 길이 비율과 넘어짐 여부로 판정한다.
def path_progress_tracker(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """보상 0 을 반환하며 매 스텝 '명령 방향 진행 경로'와 '명령 경로'를 누적한다 (커리큘럼 판정용)."""
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    c = torch.linalg.vector_norm(cmd, dim=-1)
    along = (robot.data.root_lin_vel_b[:, :2] * cmd).sum(-1) / c.clamp_min(1e-6)
    prog = torch.minimum(along.clamp_min(0.0), c)
    if not hasattr(env, "_fdc_path"):
        env._fdc_path = torch.zeros(env.num_envs, device=env.device)
        env._fdc_cmd_path = torch.zeros(env.num_envs, device=env.device)
    env._fdc_path += prog * env.step_dt
    env._fdc_cmd_path += c * env.step_dt
    return torch.zeros(env.num_envs, device=env.device)


def terrain_levels_path(
    env: ManagerBasedRLEnv,
    env_ids,
    up_ratio: float = 0.70,
    down_ratio: float = 0.40,
    min_cmd_path_m: float = 2.0,
) -> torch.Tensor:
    """넘어지지 않고 명령 경로의 70% 이상 진행 → 승급, 넘어지거나 40% 미만 → 강등."""
    terrain = env.scene.terrain
    if not hasattr(env, "_fdc_path"):
        return torch.mean(terrain.terrain_levels.float())
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    path = env._fdc_path[ids]
    cmd_path = env._fdc_cmd_path[ids]
    fell = env.termination_manager.terminated[ids]
    ratio = path / cmd_path.clamp_min(1e-6)
    active = cmd_path >= min_cmd_path_m
    move_up = (~fell) & active & (ratio >= up_ratio)
    move_down = fell | (active & (ratio < down_ratio))
    move_down &= ~move_up
    terrain.update_env_origins(ids, move_up, move_down)
    env._fdc_path[ids] = 0.0
    env._fdc_cmd_path[ids] = 0.0
    return torch.mean(terrain.terrain_levels.float())
