"""NavigateToPose 정밀 정렬(fine_align.py) 단위 테스트.
역할: 근거리 직진 도킹 판정, 마찰로 휘어진 포즈에서의 3자유도 Closed-Loop 수렴,
      회전 우선, 장애물 안전 정지, 타임아웃을 검증한다.
연동: ember_navigation/fine_align.py, polar_histogram.py (pytest).
"""
import math
import numpy as np

from ember_navigation.fine_align import (
    FineAlignConfig,
    can_direct_dock,
    step_fine_align,
)
from ember_navigation.polar_histogram import PolarGrid, body_extent


def _open_env(num_bins: int = 72, max_range: float = 15.0):
    grid = PolarGrid(num_bins)
    extent = body_extent(grid.centers, half_length=0.55, half_width=0.25)
    hist = np.full(num_bins, max_range, dtype=float)
    return grid, extent, hist


def test_can_direct_dock_open_and_blocked():
    grid, extent, hist = _open_env()
    cfg = FineAlignConfig(direct_dock_dist=1.0, obstacle_stop_dist=0.25)

    # 1차 굴착 후 0.55m 뒤로 밀린 상태 + 개방 → 바로 Fine 도킹 허용
    assert can_direct_dock(3.75, 1.70, math.radians(18.0), 4.20, 2.00, hist, grid, extent, cfg) is True

    # 2.0m 멀리 떨어진 목표 → Coarse 회피 필요
    assert can_direct_dock(2.0, 2.0, 0.0, 4.20, 2.00, hist, grid, extent, cfg) is False

    # 전방에 나무 장애물(몸체 중심 기준 0.70m → 여유 0.15m < 0.25m) → 직진 도킹 금지
    blocked = hist.copy()
    front_bin = int(np.argmin(np.abs(grid.centers)))
    blocked[front_bin] = 0.70
    assert can_direct_dock(3.60, 2.00, 0.0, 4.20, 2.00, blocked, grid, extent, cfg) is False


def test_fine_align_converges_from_drifted_pose():
    """1차 후진 마찰로 옆으로 휘고 yaw가 틀어진 상태에서 1차 목표 포즈로 수렴하는지 검증."""
    grid, extent, hist = _open_env()
    cfg = FineAlignConfig()

    # 가정 상황: 1차 목표 (4.20, 2.00, 0°) 대비 현재 (3.75, 1.70, +18°)
    rx, ry, yaw = 3.75, 1.70, math.radians(18.0)
    gx, gy, gyaw = 4.20, 2.00, 0.0
    dt = 1.0 / 15.0
    elapsed = 0.0
    res = None

    for _ in range(150):  # 최대 10초
        res = step_fine_align(rx, ry, yaw, gx, gy, gyaw, hist, grid, extent, cfg, elapsed)
        if res.done:
            break
        # 로봇 운동학 적분 (base_link vx, vy → world)
        c, s = math.cos(yaw), math.sin(yaw)
        rx += (c * res.vx - s * res.vy) * dt
        ry += (s * res.vx + c * res.vy) * dt
        yaw += res.wz * dt
        elapsed += dt

    assert res is not None and res.done is True and res.success is True
    assert math.hypot(gx - rx, gy - ry) <= cfg.pos_tolerance
    assert abs(yaw - gyaw) <= cfg.yaw_tolerance


def test_fine_align_rotates_first_when_yaw_error_large():
    grid, extent, hist = _open_env()
    cfg = FineAlignConfig(rotate_first_angle=math.radians(25.0))

    res = step_fine_align(3.75, 1.70, math.radians(60.0), 4.20, 2.00, 0.0, hist, grid, extent, cfg, 0.5)
    assert res.done is False
    assert res.vx == 0.0 and res.vy == 0.0
    assert res.wz < 0.0  # +60° → 0° 로 시계방향 회전


def test_fine_align_stops_on_obstacle_and_timeout():
    grid, extent, hist = _open_env()
    cfg = FineAlignConfig(obstacle_stop_dist=0.25, timeout_sec=5.0)

    # 전방 장애물로 막힘 → 즉시 중단 실패
    blocked = hist.copy()
    front_bin = int(np.argmin(np.abs(grid.centers)))
    blocked[front_bin] = 0.70  # extent=0.55 → clearance=0.15 < 0.25
    res_obs = step_fine_align(3.70, 2.00, 0.0, 4.20, 2.00, 0.0, blocked, grid, extent, cfg, 0.5)
    assert res_obs.done is True and res_obs.success is False
    assert 'obstacle' in res_obs.reason

    # 타임아웃
    res_to = step_fine_align(3.70, 2.00, 0.0, 4.20, 2.00, 0.0, hist, grid, extent, cfg, 5.1)
    assert res_to.done is True and res_to.success is False
    assert 'timeout' in res_to.reason
