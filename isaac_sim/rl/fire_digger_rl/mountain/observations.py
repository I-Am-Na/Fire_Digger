"""산지 계층적 강화학습 관측 함수 및 히스토리/스캔 지연 버퍼 (Isaac Lab `isaaclab` 네임스페이스)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .math_core import apply_scan_degradation, detrend_height_grid, make_grid_xy, quat_rotate_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

LOCAL_SCAN_LEN_X = 1.6
LOCAL_SCAN_WID_Y = 1.2
LOCAL_SCAN_RES = 0.1
HIGH_SCAN_LEN_X = 4.0
HIGH_SCAN_WID_Y = 4.0
HIGH_SCAN_RES = 0.2


def _ensure_history_buffer(env: ManagerBasedRLEnv, history_steps: int = 10, prop_dim: int = 45) -> torch.Tensor:
    buf = getattr(env, "_fd_prop_hist", None)
    if buf is None or buf.shape != (env.num_envs, history_steps, prop_dim):
        buf = torch.zeros((env.num_envs, history_steps, prop_dim), dtype=torch.float32, device=env.device)
        env._fd_prop_hist = buf
        env._fd_prop_hist_step = -1
    return buf


def reset_mountain_buffers(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """에피소드 리셋 시 히스토리·스캔 지연·구동기 지연 버퍼를 안전하게 초기화."""
    for attr in ("_fd_prop_hist", "_fd_scan_delay_buf", "_fd_scan_prev_valid", "_fd_action_delay_buf"):
        buf = getattr(env, attr, None)
        if buf is not None:
            buf[env_ids] = 0.0
    if hasattr(env, "_fd_scan_delay_steps"):
        env._fd_scan_delay_steps[env_ids] = 0


def current_proprioceptive_obs(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """현재 고유수용성 관측 o_t ∈ R^45.

    구성: [ang_vel_b(3), projected_gravity_b(3), cmd(3), joint_pos_rel(12), joint_vel(12), last_action(12)]
    """
    robot = env.scene["robot"]
    data = robot.data
    cmd = env.command_manager.get_command(command_name)[:, :3]
    joint_pos_rel = data.joint_pos - data.default_joint_pos
    last_action = env.action_manager.action
    return torch.cat(
        (
            data.root_ang_vel_b,
            data.projected_gravity_b,
            cmd,
            joint_pos_rel,
            data.joint_vel,
            last_action,
        ),
        dim=-1,
    )


def proprioceptive_history_obs(
    env: ManagerBasedRLEnv,
    history_steps: int = 10,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """최근 H=10 스텝(0.20 s) 고유수용성 관측 이력 R^450."""
    o_t = current_proprioceptive_obs(env, command_name=command_name)
    buf = _ensure_history_buffer(env, history_steps=history_steps, prop_dim=o_t.shape[-1])
    if getattr(env, "_fd_prop_hist_step", -1) != env.common_step_counter:
        buf = torch.roll(buf, shifts=-1, dims=1)
        buf[:, -1, :] = o_t
        env._fd_prop_hist = buf
        env._fd_prop_hist_step = env.common_step_counter
    return buf.reshape(env.num_envs, -1)


def _raw_raycast_relative_height(env: ManagerBasedRLEnv, sensor_name: str, clip_m: float = 1.5) -> torch.Tensor:
    """RayCaster 히트 z를 로봇 베이스 z 기준 상대 높이 (base_z - hit_z - 0.55) 형태로 반환."""
    sensor = env.scene.sensors[sensor_name]
    base_z = env.scene["robot"].data.root_pos_w[:, 2:3]
    hit_z = sensor.data.ray_hits_w[..., 2]
    # Ray가 미충돌(inf/nan)인 경우 기본 지면 추정치(base_z - 0.55)로 대체
    fallback_z = base_z - 0.55
    hit_z = torch.where(torch.isfinite(hit_z), hit_z, fallback_z)
    rel = (hit_z - base_z).clamp(-clip_m, clip_m)
    return rel


def local_height_scan_obs(
    env: ManagerBasedRLEnv,
    sensor_name: str = "height_scanner",
    mask_to_zero: bool = False,
    noise_std_m: float = 0.0,
    dropout_prob: float = 0.0,
    max_delay_steps: int = 0,
) -> torch.Tensor:
    """로봇 중심 1.6m × 1.2m @ 0.1m 로컬 상대 높이 스캔 (221D).

    - Phase 1: mask_to_zero=True → 반드시 0.0 텐서 반환
    - Phase 2: 깨끗한 스캔
    - Phase 3: 가우시안 노이즈(0.02 m) + 5% 결측 대체 + 1~2 스텝 지연 적용
    """
    clean = _raw_raycast_relative_height(env, sensor_name=sensor_name)
    if mask_to_zero:
        return torch.zeros_like(clean)

    # 스캔 열화 (Phase 3)
    prev_valid = getattr(env, "_fd_scan_prev_valid", None)
    if prev_valid is None or prev_valid.shape != clean.shape:
        prev_valid = clean.clone()
    degraded = apply_scan_degradation(
        clean,
        noise_std_m=noise_std_m,
        dropout_prob=dropout_prob,
        prev_valid_scan=prev_valid,
    )
    env._fd_scan_prev_valid = degraded.detach().clone()

    # 제어 스텝 지연 버퍼 (1~2 스텝)
    if max_delay_steps <= 0:
        return degraded

    buf_len = max_delay_steps + 1
    dbuf = getattr(env, "_fd_scan_delay_buf", None)
    if dbuf is None or dbuf.shape != (env.num_envs, buf_len, clean.shape[-1]):
        dbuf = degraded.unsqueeze(1).repeat(1, buf_len, 1)
        env._fd_scan_delay_buf = dbuf
        env._fd_scan_delay_steps = torch.randint(1, buf_len, (env.num_envs,), device=env.device)
        env._fd_scan_delay_step = -1

    if getattr(env, "_fd_scan_delay_step", -1) != env.common_step_counter:
        dbuf = torch.roll(dbuf, shifts=-1, dims=1)
        dbuf[:, -1, :] = degraded
        env._fd_scan_delay_buf = dbuf
        env._fd_scan_delay_step = env.common_step_counter

    delays = env._fd_scan_delay_steps.clamp(0, max_delay_steps)
    idx = (buf_len - 1 - delays).view(-1, 1, 1).expand(-1, 1, clean.shape[-1])
    return torch.gather(dbuf, dim=1, index=idx).squeeze(1)


def privileged_critic_obs(
    env: ManagerBasedRLEnv,
    sensor_name: str = "height_scanner",
    contact_sensor_name: str = "contact_forces",
    foot_body_names: str = ".*_foot",
) -> torch.Tensor:
    """Asymmetric Critic 특권 관측 (240D):
    true_lin_vel_b(3) + 4발 3축 접촉력(12) + 실제 지면 마찰계수(1) + 외란 힘(3) + 노이즈 없는 스캔(221).
    """
    robot = env.scene["robot"]
    true_lin_vel_b = robot.data.root_lin_vel_b

    contact_sensor = env.scene.sensors[contact_sensor_name]
    foot_ids = getattr(env, "_fd_priv_foot_ids", None)
    if foot_ids is None:
        foot_ids, _ = contact_sensor.find_bodies(foot_body_names)
        env._fd_priv_foot_ids = foot_ids
    foot_forces = contact_sensor.data.net_forces_w[:, foot_ids, :].reshape(env.num_envs, -1)
    # 발 4개 기준 12D 패딩/정규화 (kN 스케일링)
    if foot_forces.shape[-1] < 12:
        pad = torch.zeros((env.num_envs, 12 - foot_forces.shape[-1]), device=env.device)
        foot_forces = torch.cat((foot_forces, pad), dim=-1)
    foot_forces = (foot_forces[:, :12] / 100.0).clamp(-5.0, 5.0)

    friction = getattr(env, "_fd_env_friction", None)
    if friction is None or friction.shape[0] != env.num_envs:
        friction = torch.full((env.num_envs, 1), 0.7, dtype=torch.float32, device=env.device)

    ext_force = getattr(env, "_fd_last_push_vel", None)
    if ext_force is None or ext_force.shape != (env.num_envs, 3):
        ext_force = torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)

    clean_scan = _raw_raycast_relative_height(env, sensor_name=sensor_name)
    return torch.cat((true_lin_vel_b, foot_forces, friction, ext_force, clean_scan), dim=-1)


def high_level_detrended_step_grid(
    env: ManagerBasedRLEnv,
    sensor_name: str = "nav_height_scanner",
) -> torch.Tensor:
    """상위 10 Hz 정책용 거시 경사 제거 2.5D 국소 단차 그리드 (4.0×4.0 m @ 0.2 m = 21×21 = 441D)."""
    sensor = env.scene.sensors[sensor_name]
    hit_z = sensor.data.ray_hits_w[..., 2]
    base_z = env.scene["robot"].data.root_pos_w[:, 2:3]
    hit_z = torch.where(torch.isfinite(hit_z), hit_z, base_z - 0.55)

    xy_local = getattr(env, "_fd_high_grid_xy", None)
    if xy_local is None or xy_local.shape[0] != hit_z.shape[1]:
        xy_local = make_grid_xy(HIGH_SCAN_LEN_X, HIGH_SCAN_WID_Y, HIGH_SCAN_RES, device=env.device)
        env._fd_high_grid_xy = xy_local
    return detrend_height_grid(xy_local, hit_z).clamp(-1.5, 1.5)


def goal_relative_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """상위 10 Hz 목표 상대 거리·방향 [dist_norm, cos(rel_yaw), sin(rel_yaw)] (3D)."""
    robot = env.scene["robot"].data
    goal_w = getattr(env, "_fd_nav_goal_w", None)
    if goal_w is None:
        goal_w = torch.zeros((env.num_envs, 3), device=env.device)
    delta_w = goal_w - robot.root_pos_w
    delta_b = quat_rotate_inverse(robot.root_quat_w, delta_w)
    dist = torch.linalg.vector_norm(delta_b[:, :2], dim=-1)
    rel_yaw = torch.atan2(delta_b[:, 1], delta_b[:, 0])
    return torch.stack((dist.clamp(0.0, 20.0) / 10.0, torch.cos(rel_yaw), torch.sin(rel_yaw)), dim=-1)
