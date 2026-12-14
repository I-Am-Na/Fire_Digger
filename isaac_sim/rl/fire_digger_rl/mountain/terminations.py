"""산지 특화 종료 조건 및 종료 원인 진단 추적기.

명세 3-3 준수:
1) 월드 Z 좌표 하한 종료 조건 완전 제거 (내리막 진입 시 가짜 리셋 방지)
2) 종아리/정강이(.*_lleg) 접촉을 종료 조건에서 완전 제외 (바위·뿌리 스침 시 복구 학습)
3) 유효 종료 조건:
   - 몸통(body) 접촉 반력 > 50 N
   - 허벅지(.*_uleg) 강한 지면 충돌 > 65 N
   - 몸체 기울기 각도 > 60 deg (cos(theta) < 0.5) 전복 시
   - 에피소드 시간 초과 (20 s)
4) 기존 평가 보고서 누락 문제 해결: 어떤 링크가 부딪혔는지와 종료 순간 발 높이를 기록.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def body_heavy_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold_n: float = 50.0,
) -> torch.Tensor:
    """몸통(body) 접촉 반력이 threshold_n(50 N)을 초과할 때 종료."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    peak = torch.max(torch.linalg.vector_norm(forces, dim=-1), dim=1).values
    hit = torch.any(peak > threshold_n, dim=-1)
    env._fd_term_body_hit = hit.detach()
    return hit


def thigh_heavy_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold_n: float = 65.0,
) -> torch.Tensor:
    """허벅지(.*_uleg)의 강한 지면 충돌 발생 시 종료 (종아리 .*_lleg는 절대 포함하지 않음)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    peak = torch.max(torch.linalg.vector_norm(forces, dim=-1), dim=1).values
    hit = torch.any(peak > threshold_n, dim=-1)
    env._fd_term_thigh_hit = hit.detach()
    return hit


def severe_rollover(
    env: ManagerBasedRLEnv,
    cos_limit: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """몸체 기울기 각도 θ_tilt > 60 deg (cos θ = -projected_gravity_b.z < 0.5) 전복 시 종료."""
    proj_g = env.scene[asset_cfg.name].data.projected_gravity_b
    cos_tilt = -proj_g[:, 2]
    flipped = cos_tilt < cos_limit
    env._fd_term_tilt_hit = flipped.detach()
    return flipped


def collect_termination_diagnostics(env: ManagerBasedRLEnv, done_mask: torch.Tensor) -> dict[str, float]:
    """종료된 환경들의 원인별 카운트 및 종료 직전 평균 발 높이를 집계한다."""
    if not done_mask.any():
        return {"body_hits": 0, "thigh_hits": 0, "tilt_hits": 0, "mean_foot_rel_h_at_done": 0.0}
    body = getattr(env, "_fd_term_body_hit", torch.zeros_like(done_mask)) & done_mask
    thigh = getattr(env, "_fd_term_thigh_hit", torch.zeros_like(done_mask)) & done_mask
    tilt = getattr(env, "_fd_term_tilt_hit", torch.zeros_like(done_mask)) & done_mask
    foot_h = getattr(env, "_fd_last_foot_rel_h", None)
    mean_fh = float(foot_h[done_mask].mean().item()) if foot_h is not None else 0.0
    return {
        "body_hits": int(body.sum().item()),
        "thigh_hits": int(thigh.sum().item()),
        "tilt_hits": int(tilt.sum().item()),
        "mean_foot_rel_h_at_done": mean_fh,
    }
