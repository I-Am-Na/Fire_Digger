"""계층 간 안전 속도 제한기 (Safety Command Limiter).

상위 10 Hz 정책이나 외부 플래너(ROS 2 /cmd_vel 등)가 급경사에서 고속 전진과 급회전을
동시에 인가해 측면 전복되는 것을 방지한다.
- 속도-회전 커플링 제한: |v_x| <= v_max * (1 - 0.5 * |w_z| / w_max)
- 가속도 Slew-rate 제한: |Δv_xy| <= 0.4 m/s² * dt, |Δw_z| <= 1.0 rad/s² * dt
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass
class SafetyLimiterConfig:
    """Spot + 접힌 팔/갈퀴(depth_avoid_nav.yaml) 기준 안전 속도·가속도 한계."""

    vx_max: float = 0.80           # 최대 전진 속도 (m/s)
    vx_min: float = -0.50          # 최대 후진 속도 (m/s)
    vy_max: float = 0.30           # 최대 횡이동 속도 (m/s)
    wz_max: float = 0.80           # 최대 요 회전 속도 (rad/s)
    coupling_alpha: float = 0.50   # 회전 시 선속도 감쇠 계수 (0.5 → 최대 회전 시 선속도 50% 제한)
    max_lin_accel: float = 0.40    # 수평 가속도 Slew-rate 상한 (m/s²)
    max_ang_accel: float = 1.00    # 요 각가속도 Slew-rate 상한 (rad/s²)
    dt: float = 0.10               # 기본 호출 주기 (10 Hz = 0.10 s)


class SafetyCommandLimiter:
    """단일 로봇(NumPy) 및 다중 병렬 환경(PyTorch Tensor) 겸용 안전 속도 제한기."""

    def __init__(
        self,
        cfg: Optional[SafetyLimiterConfig] = None,
        num_envs: int = 1,
        device: str | torch.device = "cpu",
    ) -> None:
        self.cfg = cfg or SafetyLimiterConfig()
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self._prev_cmd = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)

    def reset(self, env_ids: Optional[torch.Tensor] = None) -> None:
        if env_ids is None:
            self._prev_cmd.zero_()
        else:
            self._prev_cmd[env_ids] = 0.0

    def _apply_coupling_tensor(self, cmd: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        wz = cmd[:, 2].clamp(-c.wz_max, c.wz_max)
        scale = (1.0 - c.coupling_alpha * (wz.abs() / max(1e-6, c.wz_max))).clamp(0.0, 1.0)
        vx_upper = c.vx_max * scale
        vx_lower = c.vx_min * scale
        vy_limit = c.vy_max * scale
        vx = torch.maximum(vx_lower, torch.minimum(vx_upper, cmd[:, 0]))
        vy = torch.maximum(-vy_limit, torch.minimum(vy_limit, cmd[:, 1]))
        return torch.stack((vx, vy, wz), dim=-1)

    def filter_tensor(self, raw_cmd: torch.Tensor, dt: Optional[float] = None) -> torch.Tensor:
        """배치 속도 명령 (N, 3) -> 안전 제한 적용 (N, 3)."""
        step_dt = float(self.cfg.dt if dt is None else dt)
        cmd = raw_cmd.to(device=self.device, dtype=torch.float32)
        if cmd.ndim == 1:
            cmd = cmd.unsqueeze(0)
        if cmd.shape[0] != self._prev_cmd.shape[0]:
            self.num_envs = cmd.shape[0]
            self._prev_cmd = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)

        # 1) 속도-회전 커플링 제한
        coupled = self._apply_coupling_tensor(cmd)

        # 2) 가속도 Slew-rate 제한 (수평 2D 벡터 노름 기준 + 요 각가속도)
        max_dv_xy = self.cfg.max_lin_accel * step_dt
        max_dwz = self.cfg.max_ang_accel * step_dt

        dv_xy = coupled[:, :2] - self._prev_cmd[:, :2]
        dv_norm = torch.linalg.vector_norm(dv_xy, dim=-1, keepdim=True)
        clip_ratio = torch.clamp(max_dv_xy / dv_norm.clamp_min(1e-8), max=1.0)
        next_v_xy = self._prev_cmd[:, :2] + dv_xy * clip_ratio

        dwz = (coupled[:, 2] - self._prev_cmd[:, 2]).clamp(-max_dwz, max_dwz)
        next_wz = self._prev_cmd[:, 2] + dwz

        # Slew-rate 적용 후 커플링 불변식 재보장
        out = self._apply_coupling_tensor(torch.cat((next_v_xy, next_wz.unsqueeze(-1)), dim=-1))
        self._prev_cmd = out.detach().clone()
        return out

    def filter(
        self,
        vx: float,
        vy: float,
        wz: float,
        dt: Optional[float] = None,
    ) -> tuple[float, float, float]:
        """단일 로봇 스칼라 인터페이스 (ROS 2 /cmd_vel 추론 래퍼용)."""
        t = torch.tensor([[float(vx), float(vy), float(wz)]], dtype=torch.float32, device=self.device)
        out = self.filter_tensor(t, dt=dt)[0]
        return float(out[0].item()), float(out[1].item()), float(out[2].item())

    def filter_numpy(self, raw_cmd: np.ndarray, dt: Optional[float] = None) -> np.ndarray:
        """NumPy (3,) 또는 (N, 3) 편의 인터페이스."""
        arr = np.asarray(raw_cmd, dtype=np.float32)
        squeeze = arr.ndim == 1
        t = torch.from_numpy(arr[None, :] if squeeze else arr)
        out = self.filter_tensor(t, dt=dt).cpu().numpy()
        return out[0] if squeeze else out
