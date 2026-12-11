"""
polar_histogram 단위 테스트 (ROS 불필요): 칸 인덱스, 하위 분위수 대표값, 각도 팽창, 몸체 거리, 장애물 기억.
"""
import math

import numpy as np

from ember_navigation.polar_histogram import (
    ObstacleMemory, PolarGrid, body_extent, build_histogram, inflate_histogram, sector_min,
    world_to_robot,
)

G = PolarGrid(72)


def test_grid_index_and_centers():
    assert G.index(0.0) == 36          # 0 rad은 칸 36의 시작 경계
    assert G.index(-math.pi) == 0
    assert G.index(math.pi - 1e-6) == 71
    assert abs(G.centers[36] - G.increment / 2) < 1e-12


def test_empty_bins_are_max_range():
    h = build_histogram(np.empty((0, 2)), G, 15.0)
    assert np.all(h == 15.0)


def test_low_percentile_rejects_outlier():
    rng = np.random.default_rng(1)
    r = np.concatenate([rng.uniform(2.0, 2.2, 200), [0.5]])   # 근거리 노이즈 1점
    xy = np.stack([r * np.cos(0.02), r * np.sin(0.02)], axis=1)
    h = build_histogram(xy, G, 15.0, percentile=0.05, min_points=2)
    assert 1.9 < h[G.index(0.02)] < 2.1


def test_min_points_threshold():
    h = build_histogram(np.array([[3.0, 0.01]]), G, 15.0, min_points=2)
    assert h[G.index(0.0)] == 15.0


def test_inflation_widens_near_obstacle_more():
    h = np.full(72, 15.0)
    near = G.index(0.02)
    h[near] = 1.0
    inf_near = inflate_histogram(h, G, 0.5, 15.0)
    h2 = np.full(72, 15.0)
    h2[near] = 5.0
    inf_far = inflate_histogram(h2, G, 0.5, 15.0)
    assert (inf_near < 15.0).sum() > (inf_far < 15.0).sum()
    # asin(0.5/1.0) = 30° → 중심 ±6칸까지 같은 거리
    assert inf_near[(near + 6) % 72] == 1.0 and inf_near[(near - 6) % 72] == 1.0
    assert inf_near[(near + 8) % 72] == 15.0


def test_inflation_wraps_around_pi():
    h = np.full(72, 15.0)
    h[0] = 1.0
    out = inflate_histogram(h, G, 0.5, 15.0)
    assert out[71] == 1.0 and out[1] == 1.0


def test_body_extent():
    e = body_extent(np.array([0.0, math.pi / 2, math.pi, math.atan2(0.25, 0.55)]), 0.55, 0.25)
    np.testing.assert_allclose(e[:3], [0.55, 0.25, 0.55], atol=1e-9)
    assert abs(e[3] - math.hypot(0.55, 0.25)) < 1e-6


def test_sector_min():
    v = np.arange(72, dtype=float)
    assert sector_min(v, G, 0.0, math.radians(30)) == 30.0


def test_memory_expires_and_world_to_robot():
    mem = ObstacleMemory(1.5)
    mem.add('front', 0.0, np.array([[5.0, 0.0]]))
    mem.add('back', 1.0, np.array([[0.0, 5.0]]))
    assert mem.points(1.2).shape[0] == 2
    assert mem.points(2.0).shape[0] == 1
    rel = world_to_robot(np.array([[1.0, 1.0]]), 1.0, 0.0, math.pi / 2)
    np.testing.assert_allclose(rel, [[1.0, 0.0]], atol=1e-9)   # 로봇이 +Y를 보면 (1,1)은 정면 1 m
