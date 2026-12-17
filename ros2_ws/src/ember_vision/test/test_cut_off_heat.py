"""잘린 열(열원이 화면 밖이거나 능선·물체 뒤라 번진 열만 보이는 경우)을 가려내는 테스트 (ROS 없이 실행).

detection 의 depth_edges, is_cut_off 가 대상이다. 기울어진 지면·벽·능선의 깊이와 거리에 따라
식는 온도차로 장면을 만들어, 온전히 보이는 열원은 통과하고 잘린 열만 걸러지는지 확인한다.
"""
import numpy as np
import pytest

from ember_vision.detection import ThresholdDetector, depth_edges, is_cut_off, occluder_edges
from ember_vision.fake_scene import make_intrinsics
from ember_vision.geometry import depth_to_points, look_down_camera_rotation

K = make_intrinsics()
HEIGHT, PITCH = 0.62, np.radians(15.0)
R = look_down_camera_rotation(PITCH)
T = np.array([0.0, 0.0, HEIGHT])


def ground():
    """x 축 앞을 15도 내려다보는 카메라가 본 평지의 깊이. 하늘은 0."""
    v, u = np.mgrid[:K.height, :K.width]
    down = -(R @ np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones(u.shape)]).reshape(3, -1))[2]
    z = np.where(down > 1e-3, HEIGHT / np.maximum(down, 1e-3), 0.0).reshape(u.shape)
    return np.where(z < 40.0, z, 0.0).astype(np.float32)


def detect(depth, source, peak=265.0, length=0.3):
    """source(x, y) 에서 퍼진 열을 보이는 표면에 칠하고 탐지한다 -> [(blob, 잘렸는지)]."""
    pts = depth_to_points(np.where(depth > 0, depth, np.nan), K, R, T)
    r = np.linalg.norm(pts - np.array([*source, 0.0]), axis=-1)
    dt = np.nan_to_num(peak * np.exp(-r / length)).astype(np.float32)
    _, dt, blobs = ThresholdDetector().detect(20.0 + dt, depth > 0)
    edges = occluder_edges(depth)
    return [(b, is_cut_off(b, dt, edges)) for b in blobs]


@pytest.mark.parametrize('source', [(1.5, 0.0), (3.0, 0.8), (5.0, -1.0)])
def test_source_in_full_view_is_not_cut_off(source):
    found = detect(ground(), source)
    assert len(found) == 1 and found[0][1] is False


@pytest.mark.parametrize('u, cut', [(2, True), (637, True), (60, False)])
def test_hotspot_half_outside_the_frame_is_cut_off(u, cut):
    depth = ground()
    vv, uu = np.mgrid[:K.height, :K.width]
    temps = 20.0 + 60.0 * np.exp(-((uu - u) ** 2 + (vv - 300) ** 2) / 200.0).astype(np.float32)
    _, dt, blobs = ThresholdDetector().detect(temps, depth > 0)
    assert len(blobs) == 1 and is_cut_off(blobs[0], dt, occluder_edges(depth)) is cut


def test_heat_around_an_object_that_hides_the_source_is_cut_off():
    depth = ground()
    depth[60:262, 290:350] = 2.6                    # 3 m 앞 열원을 가리는 그루터기
    found = detect(depth, (3.0, 0.0))
    assert found and all(cut for _, cut in found)


def test_heat_seen_over_a_ridge_is_cut_off():
    depth = ground()
    v = np.arange(K.height)[:, None]
    ridge = int(np.argmin(np.abs(depth[:, 320] - 4.0)))
    depth = np.where(v < ridge, 0.0, depth).astype(np.float32)      # 4 m 능선 너머는 안 보임
    found = detect(depth, (4.4, 0.0))
    assert found and all(cut for _, cut in found)


def test_source_next_to_an_object_but_fully_visible_is_kept():
    depth = ground()
    depth[60:262, 380:440] = 2.6
    found = detect(depth, (3.0, 0.0))
    assert any(not cut for _, cut in found)


def test_flat_ground_has_no_depth_edges_but_objects_do():
    depth = ground()
    assert not depth_edges(depth)[depth > 0][5000:].any()
    depth[60:262, 290:350] = 2.6
    assert depth_edges(depth)[150, 288:293].any()


def test_smoke_only_blob_without_position_is_not_judged():
    found = detect(ground(), (3.0, 0.0))
    blob = found[0][0]
    blob.core_mask = np.zeros_like(blob.core_mask)
    assert is_cut_off(blob, np.zeros((K.height, K.width), np.float32), depth_edges(ground())) is False


def test_source_under_leaf_litter_is_not_cut_off():
    """낙엽 때문에 깊이가 몇 cm 씩 들쭉날쭉해도 열원을 가려진 것으로 보지 않는다."""
    rng = np.random.default_rng(0)
    leaves = np.kron(rng.uniform(-0.08, 0.08, (K.height // 4, K.width // 4)), np.ones((4, 4)))
    depth = ground()
    depth = np.where(depth > 0, depth + leaves, 0.0).astype(np.float32)
    found = detect(depth, (1.8, 0.0))
    assert found and any(not cut for _, cut in found)
    assert depth_edges(depth).mean() > occluder_edges(depth).mean()
