"""Phase 4~5 상위 10 Hz 산지 목표 주행 환경 설정 및 계층 폐루프 래퍼.

- 동결된 Phase 3 50 Hz 하위 정책 + SafetyCommandLimiter (+ Phase 5 StuckEscapeFSM) 내장
- 상위 1 스텝 = 하위 5 스텝 (10 Hz)
- 관측: 상대 목표 거리·방향(3) + 추정 속도(3) + 각속도(3) + 투영 중력(3) + 직전 명령(3)
        + 거시 경사 제거 2.5D 국소 단차 그리드 (4.0×4.0 m @ 0.2 m = 21×21 = 441D)
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass

from models.history_terrain_ppo import HistoryTerrainActorCritic
from models.safety_limiter import SafetyCommandLimiter, SafetyLimiterConfig
from models.stuck_escape_fsm import StuckEscapeConfig, StuckEscapeFSM

from .low_level_env_cfg import MountainLowLevelSceneCfg, SpotMountainPhase3EnvCfg
from .math_core import make_grid_xy
from .observations import (
    HIGH_SCAN_LEN_X,
    HIGH_SCAN_RES,
    HIGH_SCAN_WID_Y,
    goal_relative_obs,
    high_level_detrended_step_grid,
)
from .rewards import compute_high_level_step_reward
from .terrain_mountain_cfg import make_phase4_forest_terrain_cfg


@configclass
class MountainHighLevelSceneCfg(MountainLowLevelSceneCfg):
    """하위 로컬 스캐너(1.6×1.2 m) + 상위 2.5D 단차 스캐너(4.0×4.0 m @ 0.2 m) 동시 장착."""

    nav_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/body",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        attach_yaw_only=True,
        pattern_cfg=patterns.GridPatternCfg(resolution=0.2, size=[4.0, 4.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class SpotMountainHighLevelEnvCfg(SpotMountainPhase3EnvCfg):
    """Phase 4~5 산지 숲 목표 주행 환경 (나무 기둥 + 대바위/높은 그루터기 + 경사)."""

    scene: MountainHighLevelSceneCfg = MountainHighLevelSceneCfg(num_envs=512, env_spacing=3.0)

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 30.0
        self.scene.terrain.terrain_generator = make_phase4_forest_terrain_cfg()
        self.scene.nav_height_scanner.update_period = self.decimation * self.sim.dt
        self.curriculum = None


class HierarchicalMountainNavWrapper:
    """Frozen 50 Hz 하위 정책 + SafetyCommandLimiter (+ 선택적 StuckEscapeFSM) 기반 10 Hz 상위 환경 래퍼."""

    def __init__(
        self,
        base_env,
        low_policy: HistoryTerrainActorCritic,
        high_decimation: int = 5,
        goal_dist_range: tuple[float, float] = (5.0, 12.0),
        goal_radius_m: float = 0.50,
        use_fsm: bool = False,
        limiter_cfg: Optional[SafetyLimiterConfig] = None,
        fsm_cfg: Optional[StuckEscapeConfig] = None,
    ) -> None:
        self.env = base_env
        self.device = base_env.device
        self.num_envs = base_env.num_envs
        self.high_decimation = int(high_decimation)
        self.goal_dist_range = goal_dist_range
        self.goal_radius_m = float(goal_radius_m)
        self.use_fsm = bool(use_fsm)

        # 하위 정책 완전 동결 (requires_grad=False + eval)
        self.low_policy = low_policy.to(self.device).eval()
        for p in self.low_policy.parameters():
            p.requires_grad_(False)

        self.limiter = SafetyCommandLimiter(
            limiter_cfg or SafetyLimiterConfig(dt=0.02 * self.high_decimation),
            num_envs=self.num_envs,
            device=self.device,
        )
        self.fsm = StuckEscapeFSM(
            fsm_cfg or StuckEscapeConfig(dt=0.02 * self.high_decimation),
            num_envs=self.num_envs,
            device=self.device,
        )

        self._grid_xy = make_grid_xy(HIGH_SCAN_LEN_X, HIGH_SCAN_WID_Y, HIGH_SCAN_RES, device=self.device)
        self._last_cmd = torch.zeros((self.num_envs, 3), device=self.device)
        self._last_v_hat = torch.zeros((self.num_envs, 3), device=self.device)
        self._last_low_obs = None
        self._goal_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._prev_goal_dist = torch.zeros(self.num_envs, device=self.device)

    def _sample_goals(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        root_pos = self.env.scene["robot"].data.root_pos_w[env_ids]
        dist = torch.empty(n, device=self.device).uniform_(*self.goal_dist_range)
        ang = torch.empty(n, device=self.device).uniform_(-math.pi, math.pi)
        goal = root_pos.clone()
        goal[:, 0] += dist * torch.cos(ang)
        goal[:, 1] += dist * torch.sin(ang)
        self._goal_w[env_ids] = goal
        self.env._fd_nav_goal_w = self._goal_w
        self._prev_goal_dist[env_ids] = dist

    def _build_high_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        grid_flat = high_level_detrended_step_grid(self.env, sensor_name="nav_height_scanner")
        goal_rel = goal_relative_obs(self.env)
        data = self.env.scene["robot"].data
        state = torch.cat(
            (goal_rel, self._last_v_hat, data.root_ang_vel_b, data.projected_gravity_b, self._last_cmd),
            dim=-1,
        )
        return torch.cat((state, grid_flat), dim=-1), grid_flat

    def reset(self) -> torch.Tensor:
        obs_dict, _ = self.env.reset()
        self._last_low_obs = obs_dict["policy"]
        all_ids = torch.arange(self.num_envs, device=self.device)
        self._sample_goals(all_ids)
        self._last_cmd.zero_()
        self._last_v_hat.zero_()
        self.limiter.reset()
        self.fsm.reset()
        high_obs, _ = self._build_high_obs()
        return high_obs

    def step(self, raw_high_cmd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """상위 10 Hz 1스텝 실행 (내부적으로 하위 50 Hz 5스텝 실행)."""
        _, grid_flat = self._build_high_obs()
        grid_2d = grid_flat.reshape(self.num_envs, 21, 21)
        front = grid_2d[:, 11:, :]
        left_mean = front[:, :, 11:].clamp_min(0.0).mean(dim=(1, 2))
        right_mean = front[:, :, :10].clamp_min(0.0).mean(dim=(1, 2))

        data = self.env.scene["robot"].data
        tilt_deg = torch.rad2deg(torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)))

        cmd_in = raw_high_cmd
        is_escaping = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if self.use_fsm:
            cmd_in, is_escaping = self.fsm.step_tensor(
                high_cmd=raw_high_cmd,
                root_pos_xy=data.root_pos_w[:, :2],
                tilt_deg=tilt_deg,
                left_front_step_mean=left_mean,
                right_front_step_mean=right_mean,
            )

        safe_cmd = self.limiter.filter_tensor(cmd_in)
        self._last_cmd = safe_cmd.detach().clone()

        # 하위 환경의 속도 명령을 safe_cmd로 덮어쓰고 5스텝 실행
        cmd_term = self.env.command_manager.get_term("base_velocity")
        accum_ang_xy_sq = torch.zeros(self.num_envs, device=self.device)
        accum_stumble = torch.zeros(self.num_envs, device=self.device)
        any_terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        any_truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        with torch.no_grad():
            for _ in range(self.high_decimation):
                cmd_term.vel_command_b[:, :3] = safe_cmd
                low_action, v_hat = self.low_policy.act_inference(self._last_low_obs)
                self._last_v_hat = v_hat
                obs_dict, _, terminated, truncated, _ = self.env.step(low_action)
                self._last_low_obs = obs_dict["policy"]
                accum_ang_xy_sq += self.env.scene["robot"].data.root_ang_vel_b[:, :2].square().sum(dim=-1)
                accum_stumble += getattr(self.env, "_fd_last_stumble_count", torch.zeros(self.num_envs, device=self.device))
                any_terminated |= terminated
                any_truncated |= truncated

        curr_pos = self.env.scene["robot"].data.root_pos_w[:, :2]
        curr_dist = torch.linalg.vector_norm(self._goal_w[:, :2] - curr_pos, dim=-1)
        high_obs, next_grid = self._build_high_obs()

        reward, reached, fatal_hit = compute_high_level_step_reward(
            prev_goal_dist=self._prev_goal_dist,
            curr_goal_dist=curr_dist,
            detrended_grid=next_grid,
            grid_xy=self._grid_xy,
            accum_ang_vel_xy_sq=accum_ang_xy_sq / self.high_decimation,
            accum_stumble_count=accum_stumble,
            goal_radius_m=self.goal_radius_m,
        )
        # 전복/충돌 종료 시 강한 패널티
        reward = reward - 10.0 * any_terminated.float()
        done = any_terminated | any_truncated | reached
        self._prev_goal_dist = curr_dist.detach().clone()

        done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            self._sample_goals(done_ids)
            self.limiter.reset(done_ids)
            self.fsm.reset(done_ids)
            self._last_cmd[done_ids] = 0.0

        info = {
            "reached": reached,
            "fatal_hit": fatal_hit,
            "terminated": any_terminated,
            "truncated": any_truncated,
            "is_escaping": is_escaping,
            "goal_dist": curr_dist,
        }
        return high_obs, reward, done, info
