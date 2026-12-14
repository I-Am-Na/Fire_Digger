"""산지 도메인 무작위화(DR) 및 10단계 지형 커리큘럼 이벤트 (Spot + 접힌 팔/갈퀴 기준).

- 지면/발 실효 마찰계수 μ ∈ [0.25, 1.25] 균등 샘플링 (이끼 바위·젖은 낙엽 슬립 모사)
- 로봇 베이스 질량 ±3.5 kg (3차 소화 탱크 대비 포함), CoM 오프셋, 무작위 외란 푸시(±0.6 m/s)
- Phase 3 구동기 토크 지연 (1~2 물리 스텝) 버퍼 및 스캔 지연/열화
- 지형 커리큘럼 승급/강등: 명령 이동 거리 >= 80% 승급, < 50% 강등
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import randomize_rigid_body_material
from isaaclab.managers import SceneEntityCfg

from .observations import reset_mountain_buffers

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class randomize_friction_and_record(randomize_rigid_body_material):
    """발·링크 마찰계수를 무작위화하고 Critic 특권 관측용 env._fd_env_friction에 기록한다."""

    def __init__(self, cfg, env) -> None:
        cfg.params.setdefault("restitution_range", (0.0, 0.05))
        cfg.params.setdefault("num_buckets", 64)
        cfg.params.setdefault("make_consistent", True)
        super().__init__(cfg, env)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        static_friction_range: tuple[float, float] = (0.25, 1.25),
        dynamic_friction_range: tuple[float, float] = (0.25, 1.25),
        restitution_range: tuple[float, float] = (0.0, 0.05),
        num_buckets: int = 64,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        make_consistent: bool = True,
    ) -> None:
        super().__call__(
            env=env,
            env_ids=env_ids,
            static_friction_range=static_friction_range,
            dynamic_friction_range=dynamic_friction_range,
            restitution_range=restitution_range,
            num_buckets=num_buckets,
            asset_cfg=asset_cfg,
            make_consistent=make_consistent,
        )
        if not hasattr(env, "_fd_env_friction") or env._fd_env_friction.shape[0] != env.num_envs:
            env._fd_env_friction = torch.full((env.num_envs, 1), 0.7, dtype=torch.float32, device=env.device)
        target_ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        lo, hi = static_friction_range
        env._fd_env_friction[target_ids, 0] = torch.empty(len(target_ids), device=env.device).uniform_(lo, hi)


def push_robot_and_record(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """에피소드 중 무작위 외란 속도 푸시(±0.6 m/s) 및 Critic 특권 관측 기록."""
    robot = env.scene[asset_cfg.name]
    vel = robot.data.root_vel_w[env_ids].clone()
    dv = torch.zeros((len(env_ids), 3), dtype=torch.float32, device=env.device)
    for i, key in enumerate(("x", "y", "z")):
        lo, hi = velocity_range.get(key, (0.0, 0.0))
        dv[:, i] = torch.empty(len(env_ids), device=env.device).uniform_(lo, hi)
    vel[:, :3] += dv
    robot.write_root_velocity_to_sim(vel, env_ids=env_ids)

    if not hasattr(env, "_fd_last_push_vel") or env._fd_last_push_vel.shape != (env.num_envs, 3):
        env._fd_last_push_vel = torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)
    env._fd_last_push_vel[env_ids] = dv


def reset_episode_tracking(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """리셋 시 관측 버퍼 초기화 + 커리큘럼용 출발 위치 저장."""
    reset_mountain_buffers(env, env_ids)
    robot = env.scene["robot"]
    if not hasattr(env, "_fd_ep_start_xy") or env._fd_ep_start_xy.shape != (env.num_envs, 2):
        env._fd_ep_start_xy = robot.data.root_pos_w[:, :2].clone()
    env._fd_ep_start_xy[env_ids] = robot.data.root_pos_w[env_ids, :2]
    if hasattr(env, "_fd_last_push_vel"):
        env._fd_last_push_vel[env_ids] = 0.0


def terrain_levels_mountain(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    move_up_ratio: float = 0.80,
    move_down_ratio: float = 0.50,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """명세 2절 지형 커리큘럼 승급/강등 규칙.

    - 에피소드 종료 시 명령 이동 거리의 >= 80% 이상을 전복 없이 주행하면 Level +1 승급
    - < 50% 미만 이동 시 Level -1 강등
    """
    terrain = env.scene.terrain
    if getattr(terrain, "terrain_levels", None) is None:
        return torch.tensor(0.0, device=env.device)

    robot = env.scene[asset_cfg.name]
    start_xy = getattr(env, "_fd_ep_start_xy", terrain.env_origins[:, :2])
    moved_dist = torch.linalg.vector_norm(robot.data.root_pos_w[env_ids, :2] - start_xy[env_ids], dim=-1)

    cmd_speed = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[env_ids, :2], dim=-1)
    cmd_dist = (cmd_speed * env.max_episode_length_s).clamp_min(1.0)

    # 전복/충돌 종료 여부는 time_out 아닌 종료를 실패로 간주
    survived = ~env.termination_manager.terminated[env_ids]
    move_up = survived & (moved_dist >= move_up_ratio * cmd_dist)
    move_down = (moved_dist < move_down_ratio * cmd_dist) & (~move_up)
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


class ActuatorDelayQueue:
    """Phase 3 구동기 토크/행동 지연(1~2 스텝) 시뮬레이션 버퍼."""

    def __init__(self, num_envs: int, action_dim: int, max_delay_steps: int, device: str | torch.device) -> None:
        self.num_envs = num_envs
        self.action_dim = action_dim
        self.max_delay = max(0, int(max_delay_steps))
        self.device = torch.device(device)
        self.buf = torch.zeros((num_envs, self.max_delay + 1, action_dim), dtype=torch.float32, device=self.device)
        self.delays = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.randomize_delays()

    def randomize_delays(self, env_ids: torch.Tensor | None = None) -> None:
        if self.max_delay <= 0:
            self.delays.zero_()
            return
        if env_ids is None:
            self.delays = torch.randint(1, self.max_delay + 1, (self.num_envs,), device=self.device)
        else:
            self.delays[env_ids] = torch.randint(1, self.max_delay + 1, (len(env_ids),), device=self.device)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.buf[env_ids] = 0.0
        self.randomize_delays(env_ids)

    def push_and_pop(self, action: torch.Tensor) -> torch.Tensor:
        if self.max_delay <= 0:
            return action
        self.buf = torch.roll(self.buf, shifts=-1, dims=1)
        self.buf[:, -1, :] = action
        idx = (self.max_delay - self.delays).view(-1, 1, 1).expand(-1, 1, self.action_dim)
        return torch.gather(self.buf, dim=1, index=idx).squeeze(1)
