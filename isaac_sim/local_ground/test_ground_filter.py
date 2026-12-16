"""국소 지면 필터를 평지·경사·단차·고립 표본에서 검증한다.
odom 기준의 합성 포인트를 사용한다. ROS, 지형 파일, Isaac Sim 없이 실행한다.
기존 높이 범위와 입력 순서 보존도 확인한다.
"""
import numpy as np
import pytest

from ground_filter import filter_local_ground


def select(points, base=(0., 0., 0.5)):
    return filter_local_ground(np.asarray(points, dtype=float), np.asarray(base), 0.5, 0.1, 1.5)


def test_empty_and_invalid():
    assert select(np.empty((0, 3))).shape == (0, 3)
    assert select([[np.inf, 1, 2], [2, np.nan, 0], [1, 2, np.nan]]).shape == (0, 3)


@pytest.mark.parametrize('angle', [-18, -14, 0, 14, 18])
@pytest.mark.parametrize('height', [-1.3, 0., 1.4])
def test_sloped_ground_and_vertical_face(angle, height):
    x, y = np.mgrid[0.75:3.1:0.045, -1:1:0.04].reshape(2, -1)
    z = height + (0.8 * x - 0.6 * y) * np.tan(np.deg2rad(angle))
    floor = np.column_stack([x, y, z])
    wall = floor[::100] + [0., 0., 0.35]
    points = np.vstack([floor, wall])
    before = points.copy()
    np.testing.assert_array_equal(select(points, (0., 0., height + 0.5)), wall)
    np.testing.assert_array_equal(points, before)


def test_height_limits_and_wall_without_adjacent_cells():
    pts = np.array([[1., 0., z] for z in [0., 0.09, 0.1, 1.5, 1.51]])
    np.testing.assert_array_equal(select(pts), pts[2:4])


def test_sparse_incline_and_single_return():
    # 3칸 간격. 두 점 모두 발밑보다 높지만 이웃 간 차이는 작다.
    pts = [[1.2, 0., 0.24], [1.44, 0., 0.288], [1., -1., 0.40]]
    np.testing.assert_array_equal(select(pts), pts[-1:])


def test_negative_ground_and_lateral_step():
    pts = [[1., 0., -1.2], [1.07, 0., -1.02], [1.14, 0., -1.02]]
    np.testing.assert_array_equal(select(pts, (0., 0., -0.7)), pts[1:])


def test_height_offset_and_point_order():
    cloud = np.array([[2., 2., 0.], [2., 2., 0.25], [2.04, 2., 0.55]])
    delta = np.array([100., -30., -2.5])
    shifted = cloud[::-1] + delta
    np.testing.assert_array_equal(select(shifted, delta + [0., 0., 0.5]), shifted[:2])
