"""
depth_projection 단위 테스트 (ROS 불필요): 픽셀→3D 투영, 기울어진 카메라, 바닥 제거, 자기 몸체 제거.
fake_sim_node의 ray-casting 렌더러로 만든 depth를 다시 투영해 왕복 정확도를 확인한다.
"""
import math

import numpy as np

from ember_navigation.depth_projection import (
    CameraModel, base_to_world, filter_obstacle_height, remove_self_points, rpy_to_matrix,
)

W, H = 160, 120
FX = (W / 2.0) / math.tan(math.radians(45.0))
BASE_Z = 0.5


def make_cam(rpy=(0.0, 0.0, 0.0), xyz=(0.45, 0.0, 0.05), stride=1):
    cam = CameraModel(name='t', xyz=np.array(xyz), rpy=np.array(rpy), stride=stride)
    cam.update_intrinsics(FX, FX, (W - 1) / 2.0, (H - 1) / 2.0, W, H)
    return cam


def render(cam, trees=()):
    """지면 z=0 + 원기둥(x, y, r) ray-casting (fake_sim_node와 같은 방식, base_link=world)."""
    o = cam.xyz + np.array([0.0, 0.0, BASE_Z])
    d = cam.rays_base
    t = np.full(d.shape[0], np.inf)
    down = d[:, 2] < 0
    t[down] = -o[2] / d[down, 2]
    for cx, cy, r in trees:
        ox, oy = o[0] - cx, o[1] - cy
        a = d[:, 0] ** 2 + d[:, 1] ** 2
        b = 2 * (d[:, 0] * ox + d[:, 1] * oy)
        c = ox ** 2 + oy ** 2 - r ** 2
        disc = b * b - 4 * a * c
        with np.errstate(invalid='ignore'):
            tc = (-b - np.sqrt(disc)) / (2 * a)
        ok = (disc >= 0) & (tc > 0)
        t = np.where(ok & (tc < t), tc, t)
    return t.reshape(H, W)


def obstacles(cam, depth):
    pts = cam.project(depth, 0.15, 15.0)
    world = base_to_world(pts, np.eye(3), np.array([0.0, 0.0, BASE_Z]))
    return filter_obstacle_height(world, 0.0, 0.1, 1.5)


def test_rpy_matches_ros_convention():
    r = rpy_to_matrix(0.0, 0.0, math.pi / 2.0)
    np.testing.assert_allclose(r @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-9)
    # pitch 양수 = X축이 아래(-Z)로 숙여짐
    r = rpy_to_matrix(0.0, 0.3, 0.0)
    assert (r @ [1.0, 0.0, 0.0])[2] < 0.0


def test_optical_axis_points_forward():
    cam = make_cam()
    depth = np.full((H, W), np.nan, dtype=np.float32)
    depth[int(round((H - 1) / 2)), int(round((W - 1) / 2))] = 3.0
    pts = cam.project(depth, 0.15, 15.0)
    np.testing.assert_allclose(pts[0], [0.45 + 3.0, 0.0, 0.05], atol=0.05)


def test_flat_ground_produces_no_obstacles():
    for rpy in [(0.0, 0.0, 0.0), (0.0, 0.35, 0.0), (0.0, 0.26, math.pi / 2.0)]:
        cam = make_cam(rpy=rpy)
        assert obstacles(cam, render(cam)).shape[0] == 0, rpy


def test_tree_position_recovered_with_tilted_camera():
    """15° 아래로 기울어진 카메라에서도 정면 3 m 나무의 표면 거리가 맞아야 한다."""
    cam = make_cam(rpy=(0.0, 0.26, 0.0))
    obs = obstacles(cam, render(cam, trees=[(3.0, 0.0, 0.3)]))
    assert obs.shape[0] > 50
    near = obs[np.argmin(np.hypot(obs[:, 0], obs[:, 1]))]
    assert abs(near[0] - 2.7) < 0.05 and abs(near[1]) < 0.1
    # 높이 필터 범위를 벗어난 점은 없어야 함
    assert obs[:, 2].min() >= 0.1 and obs[:, 2].max() <= 1.5


def test_side_camera_yaw():
    cam = make_cam(rpy=(0.0, 0.0, math.pi / 2.0), xyz=(0.0, 0.15, 0.05))
    obs = obstacles(cam, render(cam, trees=[(0.0, 2.0, 0.2)]))
    assert obs.shape[0] > 0
    assert np.all(obs[:, 1] > 1.5) and np.all(np.abs(obs[:, 0]) < 0.5)


def test_invalid_depth_filtered():
    cam = make_cam()
    depth = np.array([[np.nan, np.inf, 0.05, 20.0] * (W // 4)] * H, dtype=np.float32)
    assert cam.project(depth, 0.15, 15.0).shape[0] == 0


def test_stride_and_size_mismatch():
    cam = make_cam(stride=4)
    assert cam.rays_base.shape[0] == (W // 4) * (H // 4)
    try:
        cam.project(np.zeros((H // 2, W // 2)), 0.15, 15.0)
    except ValueError:
        pass
    else:
        raise AssertionError('size mismatch must raise')


def test_remove_self_points():
    pts = np.array([[0.3, 0.1, 0.0], [0.9, 0.0, 0.0], [0.0, 0.5, 0.0]])
    out = remove_self_points(pts, 0.55, 0.25, 0.1)
    np.testing.assert_allclose(out, pts[1:])
