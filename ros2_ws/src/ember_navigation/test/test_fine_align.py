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


def test_fine_align_blocks_rotation_collision():
    """장애물 (0.40, 0.42) 근처에서 CCW 회전 시 몸체 충돌을 사전에 차단하는지 검증."""
    grid, extent, hist = _open_env()
    cfg = FineAlignConfig(rotate_first_angle=math.radians(25.0))

    obs_angle = math.atan2(0.42, 0.40)
    obs_dist = math.hypot(0.40, 0.42)
    obs_bin = int(np.argmin(np.abs(grid.centers - obs_angle)))
    blocked = hist.copy()
    blocked[obs_bin] = obs_dist

    # 1) 회전 우선 분기 (+60° 회전)
    res_rot = step_fine_align(0.0, 0.0, 0.0, 0.0, 0.0, math.radians(60.0), blocked, grid, extent, cfg, 0.2)
    assert res_rot.done is True and res_rot.success is False
    assert 'rotation' in res_rot.reason

    # 2) 위치 수렴 후 소각도(+24°) yaw 정렬 분기
    res_small = step_fine_align(0.0, 0.0, 0.0, 0.0, 0.0, math.radians(24.0), blocked, grid, extent, cfg, 0.2)
    assert res_small.done is True and res_small.success is False
    assert 'rotation' in res_small.reason


def test_fine_align_blocks_lateral_body_sweep_but_allows_clear_strafe():
    """횡이동 경로(0,0)->(0,0.6)에서 몸체 폭에 걸리는 대각선 장애물 (0.40,0.42)을 차단하고, 밖은 허용."""
    grid, extent, hist = _open_env()
    cfg = FineAlignConfig()

    # 몸체 반길이 0.55 안쪽의 대각선 장애물 (0.40, 0.42) → 횡이동 시 모서리 충돌
    obs_angle = math.atan2(0.42, 0.40)
    obs_dist = math.hypot(0.40, 0.42)
    blocked = hist.copy()
    blocked[int(np.argmin(np.abs(grid.centers - obs_angle)))] = obs_dist

    assert can_direct_dock(0.0, 0.0, 0.0, 0.0, 0.60, blocked, grid, extent, cfg) is False
    res_blk = step_fine_align(0.0, 0.0, 0.0, 0.0, 0.60, 0.0, blocked, grid, extent, cfg, 0.2)
    assert res_blk.done is True and res_blk.success is False
    assert 'translation' in res_blk.reason

    # 몸체 반길이+여유(0.60m) 바깥의 장애물 (0.85, 0.42) → 횡이동 허용
    clear_angle = math.atan2(0.42, 0.85)
    clear_dist = math.hypot(0.85, 0.42)
    clear_hist = hist.copy()
    clear_hist[int(np.argmin(np.abs(grid.centers - clear_angle)))] = clear_dist

    assert can_direct_dock(0.0, 0.0, 0.0, 0.0, 0.60, clear_hist, grid, extent, cfg) is True
    res_ok = step_fine_align(0.0, 0.0, 0.0, 0.0, 0.60, 0.0, clear_hist, grid, extent, cfg, 0.2)
    assert res_ok.done is False and res_ok.vy > 0.0
