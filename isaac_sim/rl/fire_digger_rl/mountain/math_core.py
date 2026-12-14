"""산지 4족보행 강화학습 순수 PyTorch 수학 코어 (Isaac Lab 독립 — CPU 단위 테스트 가능).

핵심 수식:
1) 거시 지면 법선 최소자승 평면 피팅 (직하방 0.6×0.6 m, 최대 기울기 25° 클리핑)
2) 거시 경사 제거 2.5D 국소 단차 그리드 (Detrended Step Map, 4.0×4.0 m)
3) 몸통 직하방 80% 분위수 배 걸림 방지 높이 페널티 (Quantile Base Height)
4) 단방향 유각기 발 들기 여유 높이 페널티 (장애물 넘을 때 높이 들어도 감점 없음)
5) 발 걸림(Stumble) 페널티 및 Phase 3 스캔 노이즈/결측 열화
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F


def quat_rotate_inverse(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """월드 벡터 v (..., 3)를 쿼터니언 q=(w,x,y,z) 역회전으로 베이스 좌표계로 변환."""
    w = q_wxyz[..., 0:1]
    xyz = q_wxyz[..., 1:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - w * t + torch.cross(xyz, t, dim=-1)


def fit_macro_plane_normal(
    xy_local: torch.Tensor,
    z_local: torch.Tensor,
    max_slope_deg: float = 25.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """로봇 직하방 스캔 포인트에 최소자승 평면 z = a*x + b*y + c 피팅.

    Args:
        xy_local: (N, M, 2) 또는 (M, 2) 로봇 수평 좌표계 기준 샘플 (x, y)
        z_local: (N, M) 지면 높이 z (월드 또는 로봇 기준 일관된 수직 좌표)
        max_slope_deg: 법선 최대 기울기 클리핑 각도 (deg)

    Returns:
        normal_w: (N, 3) 최대 기울기가 클리핑된 거시 지면 단위 법선 벡터 (+z 상향)
        plane_coeffs: (N, 3) [a, b, c] 평면 계수
    """
    n_envs, m_pts = z_local.shape
    if xy_local.ndim == 2:
        xy = xy_local.unsqueeze(0).expand(n_envs, m_pts, 2)
    else:
        xy = xy_local

    ones = torch.ones((n_envs, m_pts, 1), dtype=z_local.dtype, device=z_local.device)
    A = torch.cat((xy, ones), dim=-1)  # (N, M, 3)
    # 정규방정식 (A^T A + eps I) theta = A^T z
    ata = torch.bmm(A.transpose(1, 2), A)
    eye = torch.eye(3, dtype=z_local.dtype, device=z_local.device).unsqueeze(0) * 1e-5
    atz = torch.bmm(A.transpose(1, 2), z_local.unsqueeze(-1))
    coeffs = torch.linalg.solve(ata + eye, atz).squeeze(-1)  # (N, 3): [a, b, c]

    a = coeffs[:, 0]
    b = coeffs[:, 1]
    # 기울기 크기 tan(theta) = sqrt(a^2 + b^2) 를 tan(max_slope_deg) 로 클리핑
    max_tan = math.tan(math.radians(max_slope_deg))
    grad_norm = torch.hypot(a, b)
    scale = torch.clamp(max_tan / grad_norm.clamp_min(1e-8), max=1.0)
    a_c = a * scale
    b_c = b * scale

    normal = F.normalize(torch.stack((-a_c, -b_c, torch.ones_like(a_c)), dim=-1), dim=-1)
    return normal, coeffs


def detrend_height_grid(xy_local: torch.Tensor, z_local: torch.Tensor) -> torch.Tensor:
    """고도 맵(N, M)에서 거시 경사 평면(z_plane = a*x + b*y + c)을 차감해 순수 국소 단차만 반환."""
    n_envs, m_pts = z_local.shape
    if xy_local.ndim == 2:
        xy = xy_local.unsqueeze(0).expand(n_envs, m_pts, 2)
    else:
        xy = xy_local
    _, coeffs = fit_macro_plane_normal(xy, z_local, max_slope_deg=45.0)
    z_plane = coeffs[:, 0:1] * xy[:, :, 0] + coeffs[:, 1:2] * xy[:, :, 1] + coeffs[:, 2:3]
    return z_local - z_plane


def compute_slope_aligned_orientation_l2(
    root_quat_wxyz: torch.Tensor,
    macro_normal_w: torch.Tensor,
) -> torch.Tensor:
    """거시 지면 법선을 로봇 베이스 좌표계로 회전시킨 목표 +z 방향과 현재 몸체 +z축 정렬 오차 제곱.

    평탄/경사 모두 몸체 z축이 거시 지면 법선과 완벽히 정렬되면 오차 = 0.
    """
    normal_b = quat_rotate_inverse(root_quat_wxyz, macro_normal_w)
    # 베이스 좌표계 목표 +z = (0, 0, 1)과 normal_b의 수평(x, y) 성분 제곱합 (= sin^2(theta))
    return normal_b[:, 0].square() + normal_b[:, 1].square()


def compute_quantile_base_height_l2(
    base_z: torch.Tensor,
    underbelly_ground_z: torch.Tensor,
    target_height_m: float = 0.55,
    quantile: float = 0.80,
) -> torch.Tensor:
    """직하방 패치 지면 높이 상위 80% 분위수(h_80%) 기준 배 걸림 방지 높이 오차 제곱."""
    h_q = torch.quantile(underbelly_ground_z, q=quantile, dim=-1)
    target_z = h_q + target_height_m
    return (base_z - target_z).square()


def compute_swing_foot_clearance_penalty(
    foot_z: torch.Tensor,
    foot_ground_z: torch.Tensor,
    foot_xy_speed: torch.Tensor,
    in_contact: torch.Tensor,
    target_clearance_m: float = 0.14,
) -> torch.Tensor:
    """유각기(비접촉) 발의 단방향 최소 여유 높이 페널티.

    기존 양방향 감점과 달리, 장애물을 넘기 위해 발을 target_clearance_m보다 더 높이 들어도
    감점이 0이 되도록 max(0, h_target - h_rel)^2 를 사용한다.
    """
    rel_h = foot_z - foot_ground_z
    deficit = (target_clearance_m - rel_h).clamp_min(0.0)
    swing_mask = (~in_contact).float()
    return (deficit.square() * foot_xy_speed * swing_mask).sum(dim=-1)


def compute_foot_stumble_penalty(
    foot_forces_xyz: torch.Tensor,
    horiz_to_vert_ratio: float = 3.0,
) -> torch.Tensor:
    """발 접촉 반력 중 수평 충격력이 수직 반력을 압도(||F_xy|| > 3 * |F_z|)할 때 페널티."""
    f_xy = torch.linalg.vector_norm(foot_forces_xyz[..., :2], dim=-1)
    f_z = foot_forces_xyz[..., 2].abs()
    stumble = (f_xy > horiz_to_vert_ratio * f_z) & (f_xy > 5.0)
    return stumble.float().sum(dim=-1)


def apply_scan_degradation(
    clean_scan: torch.Tensor,
    noise_std_m: float = 0.02,
    dropout_prob: float = 0.05,
    prev_valid_scan: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Phase 3 스캔 열화: 가우시안 노이즈(σ=0.02 m) + 5% 무작위 결측(직전 유효값 또는 로컬 평균 대체)."""
    degraded = clean_scan.clone()
    if noise_std_m > 0.0:
        degraded = degraded + torch.randn_like(degraded) * noise_std_m
    if dropout_prob > 0.0:
        drop_mask = torch.rand_like(degraded) < dropout_prob
        if prev_valid_scan is not None:
            replacement = prev_valid_scan
        else:
            # 로컬 행 평균으로 대체
            replacement = degraded.mean(dim=-1, keepdim=True).expand_as(degraded)
        degraded = torch.where(drop_mask, replacement, degraded)
    return degraded


def make_grid_xy(
    length_x: float,
    width_y: float,
    resolution: float,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """로봇 중심 기준 (M, 2) 균일 그리드 (x, y) 좌표 생성."""
    nx = int(round(length_x / resolution)) + 1
    ny = int(round(width_y / resolution)) + 1
    xs = torch.linspace(-length_x * 0.5, length_x * 0.5, nx, device=device)
    ys = torch.linspace(-width_y * 0.5, width_y * 0.5, ny, device=device)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)
