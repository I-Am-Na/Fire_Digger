"""Isaac Lab 의존성 없는 산지 계층 제어 배포 추론 래퍼.

두 가지 운용 모드를 동일 인터페이스로 지원한다:
1) 외부 플래너 모드 (예: ROS 2 /cmd_vel, Nav2, depth_avoid_nav_node):
   [외부 속도 명령 -> (선택) StuckEscapeFSM -> SafetyCommandLimiter -> Frozen 50 Hz 하위 정책]
2) 통합 계층 자율주행 모드 (Phase 5 배포본):
   [Frozen 10 Hz 상위 정책 -> StuckEscapeFSM -> SafetyCommandLimiter -> Frozen 50 Hz 하위 정책]
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .history_terrain_ppo import (
    HISTORY_STEPS,
    PROP_DIM,
    SCAN_DIM,
)
from .safety_limiter import SafetyCommandLimiter, SafetyLimiterConfig
from .stuck_escape_fsm import StuckEscapeConfig, StuckEscapeFSM

# Spot 12축 기본 기립 자세 (Isaac Lab SPOT_CFG 기준 순서: fl/fr/hl/hr × hx/hy/kn)
SPOT_DEFAULT_JOINT_POS = np.array(
    [
        0.1, -0.1, 0.1, -0.1,      # fl_hx, fr_hx, hl_hx, hr_hx
        0.9, 0.9, 1.1, 1.1,        # fl_hy, fr_hy, hl_hy, hr_hy
        -1.5, -1.5, -1.5, -1.5,    # fl_kn, fr_kn, hl_kn, hr_kn
    ],
    dtype=np.float32,
)


@dataclass
class DeployControllerConfig:
    action_scale: float = 0.25
    low_dt: float = 0.02                 # 50 Hz
    high_decimation: int = 5             # 10 Hz (하위 5스텝당 1회)
    use_fsm: bool = True
    device: str = "cpu"
    limiter_cfg: Optional[SafetyLimiterConfig] = None
    fsm_cfg: Optional[StuckEscapeConfig] = None


class MountainDeployController:
    """[속도 명령 / 상위 정책 -> StuckEscapeFSM -> SafetyCommandLimiter -> Frozen 50 Hz 하위 정책] 래퍼."""

    def __init__(
        self,
        low_policy: torch.nn.Module,
        high_policy: Optional[torch.nn.Module] = None,
        cfg: Optional[DeployControllerConfig] = None,
        default_joint_pos: Optional[np.ndarray] = None,
    ) -> None:
        self.cfg = cfg or DeployControllerConfig()
        self.device = torch.device(self.cfg.device)
        self.low_policy = low_policy.to(self.device).eval()
        self.high_policy = high_policy.to(self.device).eval() if high_policy is not None else None
        for p in self.low_policy.parameters():
            p.requires_grad_(False)
        if self.high_policy is not None:
            for p in self.high_policy.parameters():
                p.requires_grad_(False)

        self.default_joint_pos = (
            np.asarray(default_joint_pos, dtype=np.float32)
            if default_joint_pos is not None
            else SPOT_DEFAULT_JOINT_POS.copy()
        )
        lim_cfg = self.cfg.limiter_cfg or SafetyLimiterConfig(dt=self.cfg.low_dt * self.cfg.high_decimation)
        fsm_cfg = self.cfg.fsm_cfg or StuckEscapeConfig(dt=self.cfg.low_dt * self.cfg.high_decimation)
        self.limiter = SafetyCommandLimiter(lim_cfg, num_envs=1, device=self.device)
        self.fsm = StuckEscapeFSM(fsm_cfg, num_envs=1, device=self.device)

        self._history: deque[np.ndarray] = deque(maxlen=HISTORY_STEPS)
        self._last_action = np.zeros(12, dtype=np.float32)
        self._last_safe_cmd = np.zeros(3, dtype=np.float32)
        self._last_v_hat = np.zeros(3, dtype=np.float32)
        self._step_counter = 0
        self.reset()

    @classmethod
    def from_jit(
        cls,
        low_jit_path: str | Path,
        high_jit_path: Optional[str | Path] = None,
        cfg: Optional[DeployControllerConfig] = None,
    ) -> "MountainDeployController":
        device = (cfg or DeployControllerConfig()).device
        low = torch.jit.load(str(low_jit_path), map_location=device)
        high = torch.jit.load(str(high_jit_path), map_location=device) if high_jit_path is not None else None
        return cls(low_policy=low, high_policy=high, cfg=cfg)

    def reset(self) -> None:
        self._history.clear()
        for _ in range(HISTORY_STEPS):
            self._history.append(np.zeros(PROP_DIM, dtype=np.float32))
        self._last_action.fill(0.0)
        self._last_safe_cmd.fill(0.0)
        self._last_v_hat.fill(0.0)
        self._step_counter = 0
        self.limiter.reset()
        self.fsm.reset()

    def _build_prop_obs(
        self,
        ang_vel_b: np.ndarray,
        projected_gravity_b: np.ndarray,
        safe_cmd: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
    ) -> np.ndarray:
        joint_pos_rel = np.asarray(joint_pos, dtype=np.float32) - self.default_joint_pos
        return np.concatenate(
            (
                np.asarray(ang_vel_b, dtype=np.float32).reshape(3),
                np.asarray(projected_gravity_b, dtype=np.float32).reshape(3),
                np.asarray(safe_cmd, dtype=np.float32).reshape(3),
                joint_pos_rel.reshape(12),
                np.asarray(joint_vel, dtype=np.float32).reshape(12),
                self._last_action.reshape(12),
            )
        ).astype(np.float32)

    @torch.no_grad()
    def step_with_cmd(
        self,
        external_cmd: tuple[float, float, float],
        ang_vel_b: np.ndarray,
        projected_gravity_b: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        local_height_scan: Optional[np.ndarray] = None,
        root_pos_xy: Optional[tuple[float, float]] = None,
        tilt_deg: float = 0.0,
        left_front_step_mean: float = 0.0,
        right_front_step_mean: float = 0.0,
    ) -> dict[str, np.ndarray | bool]:
        """외부 플래너(ROS 2 /cmd_vel 등)로부터 속도 명령을 받아 50 Hz 목표 관절각을 산출한다."""
        is_escaping = False
        if self._step_counter % self.cfg.high_decimation == 0:
            raw_cmd = external_cmd
            if self.cfg.use_fsm and root_pos_xy is not None:
                raw_cmd, is_escaping = self.fsm.step(
                    high_cmd=external_cmd,
                    pos_xy=root_pos_xy,
                    tilt_deg=tilt_deg,
                    left_front_step_mean=left_front_step_mean,
                    right_front_step_mean=right_front_step_mean,
                )
            safe = self.limiter.filter(*raw_cmd)
            self._last_safe_cmd = np.asarray(safe, dtype=np.float32)

        o_t = self._build_prop_obs(ang_vel_b, projected_gravity_b, self._last_safe_cmd, joint_pos, joint_vel)
        self._history.append(o_t)
        hist_flat = np.concatenate(list(self._history), axis=0)
        scan = (
            np.zeros(SCAN_DIM, dtype=np.float32)
            if local_height_scan is None
            else np.asarray(local_height_scan, dtype=np.float32).reshape(SCAN_DIM)
        )
        actor_obs = np.concatenate((o_t, hist_flat, scan), axis=0)[None, :]
        obs_t = torch.from_numpy(actor_obs).to(self.device)

        out = self.low_policy(obs_t)
        if isinstance(out, tuple):
            action_t, v_hat_t = out
        else:
            action_t = out
            v_hat_t = torch.zeros((1, 3), device=self.device)

        action = action_t[0].cpu().numpy().astype(np.float32)
        v_hat = v_hat_t[0].cpu().numpy().astype(np.float32)
        self._last_action = action
        self._last_v_hat = v_hat
        self._step_counter += 1

        target_joint_pos = self.default_joint_pos + self.cfg.action_scale * action
        return {
            "action": action,
            "target_joint_pos": target_joint_pos,
            "safe_cmd": self._last_safe_cmd.copy(),
            "v_hat": v_hat,
            "is_escaping": is_escaping,
        }

    @torch.no_grad()
    def step_autonomous(
        self,
        goal_rel_dist_cos_sin: np.ndarray,
        detrended_step_grid_21x21: np.ndarray,
        ang_vel_b: np.ndarray,
        projected_gravity_b: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        local_height_scan: np.ndarray,
        root_pos_xy: tuple[float, float],
        tilt_deg: float,
    ) -> dict[str, np.ndarray | bool]:
        """상위 10 Hz RL 정책 + FSM + Limiter + 50 Hz 하위 정책 전체 폐루프 추론."""
        if self.high_policy is None:
            raise RuntimeError("high_policy가 로드되지 않았습니다. 외부 명령에는 step_with_cmd()를 사용하세요.")

        grid_2d = np.asarray(detrended_step_grid_21x21, dtype=np.float32).reshape(21, 21)
        # 전방(+x: 상위 행 절반) 기준 좌/우 평균 단차 계산
        front_half = grid_2d[11:, :]
        left_mean = float(np.mean(np.clip(front_half[:, 11:], 0.0, None)))
        right_mean = float(np.mean(np.clip(front_half[:, :10], 0.0, None)))

        high_cmd = tuple(float(v) for v in self._last_safe_cmd)
        if self._step_counter % self.cfg.high_decimation == 0:
            high_state = np.concatenate(
                (
                    np.asarray(goal_rel_dist_cos_sin, dtype=np.float32).reshape(3),
                    self._last_v_hat.reshape(3),
                    np.asarray(ang_vel_b, dtype=np.float32).reshape(3),
                    np.asarray(projected_gravity_b, dtype=np.float32).reshape(3),
                    self._last_safe_cmd.reshape(3),
                )
            )
            high_obs = np.concatenate((high_state, grid_2d.reshape(-1)), axis=0)[None, :]
            cmd_t = self.high_policy(torch.from_numpy(high_obs).to(self.device))
            high_cmd = tuple(float(v) for v in cmd_t[0].cpu().numpy())

        return self.step_with_cmd(
            external_cmd=high_cmd,
            ang_vel_b=ang_vel_b,
            projected_gravity_b=projected_gravity_b,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            local_height_scan=local_height_scan,
            root_pos_xy=root_pos_xy,
            tilt_deg=tilt_deg,
            left_front_step_mean=left_mean,
            right_front_step_mean=right_mean,
        )
