"""최상위 정체 탈출 상태 머신 (Stuck-Escape Deterministic FSM — 10 Hz 감시).

바위 틈이나 나무뿌리에 발이 끼어 넘어지지도 않고 전진도 못 하는 교착 상태(Stuck)를
감지하면 상위 정책/플래너 명령을 일시 가로채어 결정론적 후진·회전 탈출 기동을 수행한다.

트리거 조건:
  ||v_cmd|| > 0.15 m/s AND tilt < 40 deg 상태가 유지되는데,
  최근 3.0 s 슬라이딩 윈도우 동안 실제 수평 변위 Δp_xy < 0.10 m 인 경우 → ESCAPE_MODE

복구 시퀀스:
  1) 1.5 s 직선 후진 (vx = -0.35 m/s, vy = 0.0, wz = 0.0)
  2) 전방 좌/우 스캔 중 평균 장애물 단차가 낮은 쪽으로 1.0 s 제자리 회전 (wz = ±0.6 rad/s)
  3) NORMAL_MODE 복귀 및 슬라이딩 윈도우 리셋
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

MODE_NORMAL = 0
MODE_ESCAPE_BACK = 1
MODE_ESCAPE_TURN = 2


@dataclass
class StuckEscapeConfig:
    dt: float = 0.10                     # 감시 주기 (10 Hz)
    window_sec: float = 3.0              # 정체 판정 슬라이딩 윈도우 (s)
    min_cmd_speed_mps: float = 0.15      # 명령 속도 임계값 (m/s)
    max_tilt_deg: float = 40.0           # 전복 위험이 아닌 정상 자세 상한 (deg)
    min_displacement_m: float = 0.10     # 윈도우 내 최소 수평 변위 (m)
    backup_duration_sec: float = 1.5     # 1단계 직선 후진 시간 (s)
    backup_vx_mps: float = -0.35         # 1단계 후진 속도 (m/s)
    turn_duration_sec: float = 1.0       # 2단계 제자리 회전 시간 (s)
    turn_wz_rad_s: float = 0.60          # 2단계 회전 각속도 크기 (rad/s)
    escape_success_disp_m: float = 0.25  # 탈출 시퀀스 완료 후 이동 성공 판정 기준 (m)


class StuckEscapeFSM:
    """병렬 환경(N) 및 단일 로봇(N=1) 겸용 정체 탈출 상태 머신."""

    def __init__(
        self,
        cfg: Optional[StuckEscapeConfig] = None,
        num_envs: int = 1,
        device: str | torch.device = "cpu",
    ) -> None:
        self.cfg = cfg or StuckEscapeConfig()
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.win_len = max(2, int(round(self.cfg.window_sec / self.cfg.dt)))

        self.mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.phase_timer = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.turn_sign = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)

        # 슬라이딩 윈도우: 위치(N, W, 2), 조건 충족 플래그(N, W), 채워진 길이(N)
        self._pos_hist = torch.zeros((self.num_envs, self.win_len, 2), dtype=torch.float32, device=self.device)
        self._cond_hist = torch.zeros((self.num_envs, self.win_len), dtype=torch.bool, device=self.device)
        self._hist_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._escape_start_pos = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)

        # 누적 벤치마크 통계
        self.trigger_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.escape_success_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def reset(self, env_ids: Optional[torch.Tensor] = None) -> None:
        if env_ids is None:
            self.mode.zero_()
            self.phase_timer.zero_()
            self.turn_sign.fill_(1.0)
            self._pos_hist.zero_()
            self._cond_hist.zero_()
            self._hist_count.zero_()
            self._escape_start_pos.zero_()
        else:
            self.mode[env_ids] = MODE_NORMAL
            self.phase_timer[env_ids] = 0.0
            self.turn_sign[env_ids] = 1.0
            self._pos_hist[env_ids] = 0.0
            self._cond_hist[env_ids] = False
            self._hist_count[env_ids] = 0
            self._escape_start_pos[env_ids] = 0.0

    def reset_stats(self) -> None:
        self.trigger_count.zero_()
        self.escape_success_count.zero_()

    def _clear_window(self, mask: torch.Tensor) -> None:
        if not mask.any():
            return
        self._pos_hist[mask] = 0.0
        self._cond_hist[mask] = False
        self._hist_count[mask] = 0

    def step_tensor(
        self,
        high_cmd: torch.Tensor,
        root_pos_xy: torch.Tensor,
        tilt_deg: torch.Tensor,
        left_front_step_mean: torch.Tensor,
        right_front_step_mean: torch.Tensor,
        dt: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """10 Hz 스텝 실행.

        Args:
            high_cmd: (N, 3) 상위 속도 명령 [vx, vy, wz]
            root_pos_xy: (N, 2) 로봇 현재 수평 월드 좌표 (m)
            tilt_deg: (N,) 현재 몸체 기울기 각도 (deg)
            left_front_step_mean: (N,) 전방 좌측 스캔 평균 단차 (m)
            right_front_step_mean: (N,) 전방 우측 스캔 평균 단차 (m)

        Returns:
            (out_cmd (N, 3), is_escaping (N,) bool)
        """
        step_dt = float(self.cfg.dt if dt is None else dt)
        cmd = high_cmd.to(device=self.device, dtype=torch.float32)
        pos = root_pos_xy.to(device=self.device, dtype=torch.float32)
        tilt = tilt_deg.to(device=self.device, dtype=torch.float32)
        left_s = left_front_step_mean.to(device=self.device, dtype=torch.float32)
        right_s = right_front_step_mean.to(device=self.device, dtype=torch.float32)

        out_cmd = cmd.clone()

        # ── 1. NORMAL_MODE: 슬라이딩 윈도우 업데이트 및 정체 감지 ──
        normal_mask = self.mode == MODE_NORMAL
        if normal_mask.any():
            cmd_speed = torch.linalg.vector_norm(cmd[:, :2], dim=-1)
            cond_ok = (cmd_speed > self.cfg.min_cmd_speed_mps) & (tilt < self.cfg.max_tilt_deg)

            # 롤링 시프트
            self._pos_hist[normal_mask] = torch.roll(self._pos_hist[normal_mask], shifts=-1, dims=1)
            self._pos_hist[normal_mask, -1, :] = pos[normal_mask]
            self._cond_hist[normal_mask] = torch.roll(self._cond_hist[normal_mask], shifts=-1, dims=1)
            self._cond_hist[normal_mask, -1] = cond_ok[normal_mask]
            self._hist_count[normal_mask] = (self._hist_count[normal_mask] + 1).clamp(max=self.win_len)

            window_full = normal_mask & (self._hist_count >= self.win_len)
            all_cond_held = self._cond_hist.all(dim=1)
            disp = torch.linalg.vector_norm(self._pos_hist[:, -1, :] - self._pos_hist[:, 0, :], dim=-1)
            trigger = window_full & all_cond_held & (disp < self.cfg.min_displacement_m)

            if trigger.any():
                self.mode[trigger] = MODE_ESCAPE_BACK
                self.phase_timer[trigger] = 0.0
                self._escape_start_pos[trigger] = pos[trigger]
                # 평균 장애물 단차가 더 낮은 쪽으로 회전 (+1 = 좌회전 CCW, -1 = 우회전 CW)
                self.turn_sign[trigger] = torch.where(
                    left_s[trigger] <= right_s[trigger],
                    torch.ones_like(left_s[trigger]),
                    -torch.ones_like(left_s[trigger]),
                )
                self.trigger_count[trigger] += 1
                self._clear_window(trigger)

        # ── 2. ESCAPE_BACK: 1.5초 직선 후진 ──
        back_mask = self.mode == MODE_ESCAPE_BACK
        if back_mask.any():
            out_cmd[back_mask, 0] = self.cfg.backup_vx_mps
            out_cmd[back_mask, 1] = 0.0
            out_cmd[back_mask, 2] = 0.0
            self.phase_timer[back_mask] += step_dt
            to_turn = back_mask & (self.phase_timer >= self.cfg.backup_duration_sec - 1e-6)
            if to_turn.any():
                self.mode[to_turn] = MODE_ESCAPE_TURN
                self.phase_timer[to_turn] = 0.0
                # 후진 완료 시점에 좌/우 단차를 최신 스캔으로 재판단
                self.turn_sign[to_turn] = torch.where(
                    left_s[to_turn] <= right_s[to_turn],
                    torch.ones_like(left_s[to_turn]),
                    -torch.ones_like(left_s[to_turn]),
                )

        # ── 3. ESCAPE_TURN: 1.0초 제자리 회전 후 NORMAL 복귀 ──
        turn_mask = self.mode == MODE_ESCAPE_TURN
        if turn_mask.any():
            out_cmd[turn_mask, 0] = 0.0
            out_cmd[turn_mask, 1] = 0.0
            out_cmd[turn_mask, 2] = self.turn_sign[turn_mask] * self.cfg.turn_wz_rad_s
            self.phase_timer[turn_mask] += step_dt
            done_escape = turn_mask & (self.phase_timer >= self.cfg.turn_duration_sec - 1e-6)
            if done_escape.any():
                escaped_disp = torch.linalg.vector_norm(pos[done_escape] - self._escape_start_pos[done_escape], dim=-1)
                succeeded = escaped_disp >= self.cfg.escape_success_disp_m
                idx = torch.nonzero(done_escape, as_tuple=False).squeeze(-1)
                self.escape_success_count[idx[succeeded]] += 1
                self.mode[done_escape] = MODE_NORMAL
                self.phase_timer[done_escape] = 0.0
                self._clear_window(done_escape)

        is_escaping = self.mode != MODE_NORMAL
        return out_cmd, is_escaping

    def step(
        self,
        high_cmd: tuple[float, float, float],
        pos_xy: tuple[float, float],
        tilt_deg: float,
        left_front_step_mean: float,
        right_front_step_mean: float,
        dt: Optional[float] = None,
    ) -> tuple[tuple[float, float, float], bool]:
        """단일 로봇 스칼라 인터페이스."""
        out, esc = self.step_tensor(
            high_cmd=torch.tensor([high_cmd], dtype=torch.float32, device=self.device),
            root_pos_xy=torch.tensor([pos_xy], dtype=torch.float32, device=self.device),
            tilt_deg=torch.tensor([tilt_deg], dtype=torch.float32, device=self.device),
            left_front_step_mean=torch.tensor([left_front_step_mean], dtype=torch.float32, device=self.device),
            right_front_step_mean=torch.tensor([right_front_step_mean], dtype=torch.float32, device=self.device),
            dt=dt,
        )
        c = out[0]
        return (float(c[0].item()), float(c[1].item()), float(c[2].item())), bool(esc[0].item())

    def summary(self) -> dict[str, float]:
        triggers = int(self.trigger_count.sum().item())
        successes = int(self.escape_success_count.sum().item())
        rate = float(successes / triggers) if triggers > 0 else 1.0
        return {
            "fsm_triggers": triggers,
            "fsm_escape_successes": successes,
            "fsm_escape_success_rate": rate,
        }
