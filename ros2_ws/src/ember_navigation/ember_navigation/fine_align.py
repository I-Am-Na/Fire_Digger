"""NavigateToPose 정밀 접근용 3자유도(vx, vy, wz) Closed-Loop 정렬 모듈 (ROS 비의존).
역할: 목표 (x, y, yaw)에 대해 몸체 스윕 영역 기반 근거리 도킹 판정 및
      base_link 기준 (ex, ey, eyaw) 비례 제어·병진/회전 충돌 안전 정지를 계산한다.
연동: depth_avoid_nav_node.py (/navigate_to_pose), polar_histogram.py, pytest.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ember_navigation.polar_histogram import PolarGrid, wrap_angle


@dataclass
class FineAlignConfig:
    """정밀 접근(Fine-Align) 파라미터."""

    pos_tolerance: float = 0.12                 # 위치 수렴 허용 오차 (m, 험지 RL 저속 구간 고려)
    yaw_tolerance: float = math.radians(8.0)    # 방향 수렴 허용 오차 (rad, ~8 deg)
    direct_dock_dist: float = 1.0               # 이 거리 이하 + 경로 개방 시 바로 Fine 진입 (m)
    rotate_first_angle: float = math.radians(25.0)  # 이 각도 초과 시 제자리 회전 우선
    kx: float = 1.2                             # 전후 위치 P게인
    ky: float = 1.2                             # 좌우 횡이동 P게인
    kw: float = 1.6                             # 회전 P게인
    max_vx: float = 0.30                        # 정밀 정렬 최대 전후 속도 (m/s)
    max_vy: float = 0.30                        # 정밀 정렬 최대 횡이동 속도 (m/s)
    max_wz: float = 0.55                        # 정밀 정렬 최대 회전 속도 (rad/s)
    obstacle_stop_dist: float = 0.25            # 진행 방향 최소 안전 여유 거리 (m)
    half_length: float = 0.55                   # 로봇 몸체 반길이 (m)
    half_width: float = 0.25                    # 로봇 몸체 반폭 (m)
    body_margin: float = 0.05                   # 몸체 스윕 충돌 검사 추가 여유 (m)
    sector_half_width: float = math.radians(20.0)
    timeout_sec: float = 15.0                   # 정밀 정렬 타임아웃 (s)
    boost_start_sec: float = 1.5                # 이 시간 경과 후에도 미수렴 시 경사·낙엽 저항 보강 시작 (s)
    boost_rate_mps2: float = 0.10               # 정체 시 초당 추가 전진 속도 (m/s^2)
    max_boost_vx: float = 0.30                  # 최대 추가 전진 속도 (m/s, max_vx + max_boost_vx = 0.60)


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


def _hist_obstacle_xy(hist: np.ndarray, grid: PolarGrid) -> tuple[np.ndarray, np.ndarray]:
    """극좌표 히스토그램의 유효 장애물 칸을 base_link (ox, oy) 배열로 변환."""
    if hist.size == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    # max_range(빈 칸)은 히스토그램 최댓값 또는 inf로 채워지므로, 유한하고 충분히 가까운 점만 추출
    valid = np.isfinite(hist) & (hist > 1e-3) & (hist < 10.0)
    if not np.any(valid):
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    r = hist[valid]
    ang = grid.centers[valid]
    return r * np.cos(ang), r * np.sin(ang)


def _body_half_extents(extent: np.ndarray, grid: PolarGrid, cfg: FineAlignConfig) -> tuple[float, float]:
    """extent 배열이 주어지면 전방/측면 반크기를 반영하고, 아니면 cfg 기본값을 사용."""
    hl = cfg.half_length
    hw = cfg.half_width
    if extent is not None and extent.size == grid.centers.size and extent.size > 0:
        front_idx = int(np.argmin(np.abs(grid.centers)))
        side_idx = int(np.argmin(np.abs(np.abs(grid.centers) - math.pi / 2.0)))
        if np.isfinite(extent[front_idx]) and extent[front_idx] > 0.05:
            hl = float(extent[front_idx])
        if np.isfinite(extent[side_idx]) and extent[side_idx] > 0.05:
            hw = float(extent[side_idx])
    return hl + cfg.body_margin, hw + cfg.body_margin


def _translation_swept_blocked(
    sx: float,
    sy: float,
    ox: np.ndarray,
    oy: np.ndarray,
    hl: float,
    hw: float,
) -> bool:
    """로봇 중심이 (0,0) → (sx,sy)로 이동할 때 몸체 [-hl,hl]×[-hw,hw] 스윕 영역에 장애물이 있는지 검사."""
    if ox.size == 0:
        return False

    def _slab_interval(p: np.ndarray, s: float, half: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if abs(s) < 1e-9:
            inside = np.abs(p) <= half
            return np.zeros_like(p), np.ones_like(p), inside
        t1 = (p - half) / s
        t2 = (p + half) / s
        t_lo = np.minimum(t1, t2)
        t_hi = np.maximum(t1, t2)
        ok = (t_hi >= 0.0) & (t_lo <= 1.0)
        return np.maximum(0.0, t_lo), np.minimum(1.0, t_hi), ok

    tx_lo, tx_hi, ok_x = _slab_interval(ox, sx, hl)
    ty_lo, ty_hi, ok_y = _slab_interval(oy, sy, hw)
    t_enter = np.maximum(tx_lo, ty_lo)
    t_exit = np.minimum(tx_hi, ty_hi)
    return bool(np.any(ok_x & ok_y & (t_enter <= t_exit)))


def _rotation_swept_blocked(
    delta_yaw: float,
    ox: np.ndarray,
    oy: np.ndarray,
    hl: float,
    hw: float,
    step_rad: float = math.radians(3.0),
) -> bool:
    """제자리에서 0 → delta_yaw 회전 시 몸체 [-hl,hl]×[-hw,hw]가 장애물과 겹치는지 검사."""
    if ox.size == 0 or abs(delta_yaw) < 1e-4:
        return False
    # 회전 외접원 반경 바깥의 점은 절대 닿지 않으므로 사전 필터링
    max_r = math.hypot(hl, hw)
    near = (ox * ox + oy * oy) <= (max_r * max_r)
    if not np.any(near):
        return False
    nx = ox[near]
    ny = oy[near]

    n_steps = max(2, int(math.ceil(abs(delta_yaw) / step_rad)) + 1)
    angles = np.linspace(0.0, delta_yaw, n_steps)
    c = np.cos(angles)[:, None]
    s = np.sin(angles)[:, None]
    # 장애물 점을 회전한 로봇 프레임으로 역회전
    rx = c * nx[None, :] + s * ny[None, :]
    ry = -s * nx[None, :] + c * ny[None, :]
    return bool(np.any((np.abs(rx) <= hl) & (np.abs(ry) <= hw)))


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
    """목표가 direct_dock_dist 이내이고 목표까지의 몸체 스윕 경로에 장애물이 없으면 True."""
    dx = gx - rx
    dy = gy - ry
    dist = math.hypot(dx, dy)
    if dist > cfg.direct_dock_dist:
        return False
    if dist <= cfg.pos_tolerance:
        return True

    c = math.cos(-yaw)
    s = math.sin(-yaw)
    ex = c * dx - s * dy
    ey = s * dx + c * dy
    ox, oy = _hist_obstacle_xy(hist, grid)
    hl, hw = _body_half_extents(extent, grid, cfg)
    return not _translation_swept_blocked(ex, ey, ox, oy, hl, hw)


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

    ox, oy = _hist_obstacle_xy(hist, grid)
    hl, hw = _body_half_extents(extent, grid, cfg)
    wz = _clamp(cfg.kw * eyaw, cfg.max_wz)

    # 회전이 필요한 경우(회전 우선 분기 및 위치 수렴 후 yaw 정렬 포함) 몸체 회전 스윕 충돌 검사
    if abs(eyaw) > cfg.yaw_tolerance and _rotation_swept_blocked(eyaw, ox, oy, hl, hw):
        return FineAlignResult(
            vx=0.0,
            vy=0.0,
            wz=0.0,
            done=True,
            success=False,
            reason=f'obstacle blocked during rotation (yaw_err={math.degrees(eyaw):.1f}deg)',
            dist_err=dist,
            yaw_err=eyaw,
        )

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

    # 경사·낙엽 더미 저항으로 정밀 접근이 지연될 때(elapsed > boost_start_sec) 전진 추진력을 서서히 보강
    boost = 0.0
    if dist > cfg.pos_tolerance and elapsed_sec > cfg.boost_start_sec:
        boost = min(cfg.max_boost_vx, (elapsed_sec - cfg.boost_start_sec) * cfg.boost_rate_mps2)
    eff_max_vx = cfg.max_vx + boost
    eff_max_vy = cfg.max_vy + 0.5 * boost
    raw_vx = cfg.kx * ex + (math.copysign(boost, ex) if abs(ex) > 0.05 else 0.0)
    raw_vy = cfg.ky * ey + (math.copysign(0.5 * boost, ey) if abs(ey) > 0.05 else 0.0)
    vx = _clamp(raw_vx, eff_max_vx)
    vy = _clamp(raw_vy, eff_max_vy)

    # 병진 이동 경로의 몸체 폭(스윕 영역) 장애물 안전 감시
    if dist > cfg.pos_tolerance and math.hypot(vx, vy) > 1e-3:
        # 남은 목표 이동 거리와 안전 정지 거리 중 큰 범위까지 몸체 스윕 검사
        speed = math.hypot(vx, vy)
        check_len = max(dist, cfg.obstacle_stop_dist)
        sx = (vx / speed) * check_len
        sy = (vy / speed) * check_len
        if _translation_swept_blocked(sx, sy, ox, oy, hl, hw):
            return FineAlignResult(
                vx=0.0,
                vy=0.0,
                wz=0.0,
                done=True,
                success=False,
                reason='obstacle blocked during fine align translation',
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
