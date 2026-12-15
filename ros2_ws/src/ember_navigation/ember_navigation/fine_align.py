"""NavigateToPose 정밀 접근용 3자유도(vx, vy, wz) Closed-Loop 정렬 모듈 (ROS 비의존).
역할: 목표 (x, y, yaw)에 대해 근거리 직진 도킹 가능 여부 판정 및 base_link 기준 (ex, ey, eyaw)
      비례 제어 + 장애물 안전 정지를 계산한다.
연동: depth_avoid_nav_node.py (/navigate_to_pose), polar_histogram.py, pytest.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ember_navigation.polar_histogram import PolarGrid, sector_min, wrap_angle


@dataclass
class FineAlignConfig:
    """정밀 접근(Fine-Align) 파라미터."""

    pos_tolerance: float = 0.08                 # 위치 수렴 허용 오차 (m)
    yaw_tolerance: float = math.radians(5.0)    # 방향 수렴 허용 오차 (rad, ~5 deg)
    direct_dock_dist: float = 1.0               # 이 거리 이하 + 경로 개방 시 바로 Fine 진입 (m)
    rotate_first_angle: float = math.radians(25.0)  # 이 각도 초과 시 제자리 회전 우선
    kx: float = 0.8                             # 전후 위치 P게인
    ky: float = 0.8                             # 좌우 횡이동 P게인
    kw: float = 1.4                             # 회전 P게인
    max_vx: float = 0.25                        # 정밀 정렬 최대 전후 속도 (m/s)
    max_vy: float = 0.20                        # 정밀 정렬 최대 횡이동 속도 (m/s)
    max_wz: float = 0.50                        # 정밀 정렬 최대 회전 속도 (rad/s)
    obstacle_stop_dist: float = 0.25            # 진행 방향 몸체 여유 거리 안전 정지 기준 (m)
    sector_half_width: float = math.radians(20.0)
    timeout_sec: float = 15.0                   # 정밀 정렬 타임아웃 (s)


@dataclass
class FineAlignResult:
    """Fine-Align 1스텝 출력."""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    done: bool = False
    success: bool = False
    reason: str = ''
    dist_err: float = 0.0
    yaw_err: float = 0.0


def _clamp(val: float, limit: float) -> float:
    return max(-limit, min(limit, val))


def can_direct_dock(
    rx: float,
    ry: float,
    yaw: float,
    gx: float,
    gy: float,
    hist: np.ndarray,
    grid: PolarGrid,
    extent: np.ndarray,
    cfg: FineAlignConfig,
) -> bool:
    """목표가 direct_dock_dist 이내이고 목표 방향에 장애물이 없으면 True."""
    dx = gx - rx
    dy = gy - ry
    dist = math.hypot(dx, dy)
    if dist > cfg.direct_dock_dist:
        return False
    if dist <= cfg.pos_tolerance:
        return True
    rel_angle = wrap_angle(math.atan2(dy, dx) - yaw)
    clearance = sector_min(hist - extent, grid, rel_angle, cfg.sector_half_width)
    required = max(cfg.obstacle_stop_dist, dist - 0.10)
    return clearance >= required


def step_fine_align(
    rx: float,
    ry: float,
    yaw: float,
    gx: float,
    gy: float,
    gyaw: float,
    hist: np.ndarray,
    grid: PolarGrid,
    extent: np.ndarray,
    cfg: FineAlignConfig,
    elapsed_sec: float,
) -> FineAlignResult:
    """base_link 기준 3자유도(ex, ey, eyaw) Closed-Loop 정밀 정렬 1스텝 계산."""
    dx = gx - rx
    dy = gy - ry
    c = math.cos(-yaw)
    s = math.sin(-yaw)
    ex = c * dx - s * dy
    ey = s * dx + c * dy
    dist = math.hypot(ex, ey)
    eyaw = wrap_angle(gyaw - yaw)

    if dist <= cfg.pos_tolerance and abs(eyaw) <= cfg.yaw_tolerance:
        return FineAlignResult(
            done=True,
            success=True,
            reason='fine align converged',
            dist_err=dist,
            yaw_err=eyaw,
        )

    if elapsed_sec >= cfg.timeout_sec:
        return FineAlignResult(
            done=True,
            success=False,
            reason=f'fine align timeout (dist={dist:.2f}m, yaw={math.degrees(eyaw):.1f}deg)',
            dist_err=dist,
            yaw_err=eyaw,
        )

    wz = _clamp(cfg.kw * eyaw, cfg.max_wz)

    # 각도 오차가 크면 먼저 제자리 회전으로 방향 정렬
    if abs(eyaw) > cfg.rotate_first_angle:
        return FineAlignResult(
            vx=0.0,
            vy=0.0,
            wz=wz,
            done=False,
            reason='fine align rotating',
            dist_err=dist,
            yaw_err=eyaw,
        )

    vx = _clamp(cfg.kx * ex, cfg.max_vx)
    vy = _clamp(cfg.ky * ey, cfg.max_vy)

    # 병진 이동 방향의 장애물 안전 감시
    if dist > cfg.pos_tolerance and math.hypot(vx, vy) > 1e-3:
        move_angle = math.atan2(vy, vx)
        clearance = sector_min(hist - extent, grid, move_angle, cfg.sector_half_width)
        if clearance < cfg.obstacle_stop_dist:
            return FineAlignResult(
                vx=0.0,
                vy=0.0,
                wz=0.0,
                done=True,
                success=False,
                reason=f'obstacle blocked during fine align (clearance={clearance:.2f}m)',
                dist_err=dist,
                yaw_err=eyaw,
            )

    return FineAlignResult(
        vx=vx,
        vy=vy,
        wz=wz,
        done=False,
        reason='fine aligning',
        dist_err=dist,
        yaw_err=eyaw,
    )
