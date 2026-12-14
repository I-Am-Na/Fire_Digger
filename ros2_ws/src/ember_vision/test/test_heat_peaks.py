"""열 확산(heat_spread)으로 주변까지 데워진 화면에서 열원을 찾는지 테스트 (ROS 없이 실행).

detection.ThresholdDetector 의 봉우리 탐지와, 이를 쓰는 연기 YOLO 의 열 확인이 대상이다.
fake_scene 장면에 나무줄기·화면 밖 열원을 더해 탐지 개수와 map 좌표를 확인한다.
"""
import numpy as np
import pytest

from ember_vision.detection import ThresholdDetector
from ember_vision.fake_scene import make_intrinsics, render_scene
from ember_vision.geometry import (apply_rt, backproject, depth_to_points, project, robust_depth)
from ember_vision.thermal_model import HeatSpreadParams, ThermalParams, ThermalSimulator
from ember_vision.yolo_utils import smoke_boxes_to_blobs

K = make_intrinsics()


def render(objects, length_m, trunk_px=None, hidden=()):
    """(scene, temps, valid). length_m=None 이면 열 확산 끔. trunk_px=(u1, u2, v_base, 거리 m)."""
    sc = render_scene(K, cam_height=0.7, pitch_down_deg=22.0, objects=objects)
    labels = {k: v.lower() for k, v in sc['labels'].items()}
    if trunk_px:
        u1, u2, base, z = trunk_px
        sc['seg'][:base, u1:u2], sc['depth'][:base, u1:u2] = 90, z
        labels[90] = 'tree'
    valid = np.isfinite(sc['depth'])
    pts = depth_to_points(sc['depth'], K, sc['R_map_opt'], sc['t_map_opt'])
    gts = [{'label': o[0], 'position': [o[1], o[2], 0.0]} for o in (*objects, *hidden)]
    spread = HeatSpreadParams(length_m is not None, length_m or 1.0, 5.0, {'tree': 0.8})
    sim = ThermalSimulator(ThermalParams(ambient_c=20.0, seed=1, heat_spread=spread))
    return sc, sim.render(sc['seg'], labels, valid, pts, gts), valid


def positions(sc, blobs):
    out = []
    for b in blobs:
        p = backproject(b.u, b.v, robust_depth(sc['depth'], b.core_mask), K)
        out.append(apply_rt(sc['R_map_opt'], sc['t_map_opt'], p)[:2])
    return out


def assert_found(found, expected, tol=0.15):
    assert len(found) == len(expected), found
    for e in expected:
        assert min(np.linalg.norm(p - e) for p in found) < tol, (e, found)


SCENE = [('exposed_ember', 2.0, 0.6, 0.2), ('buried_ember_zone', 3.4, -1.0, 0.25),
         ('exposed_ember', 4.2, 1.0, 0.3)]


@pytest.mark.parametrize('length_m', [None, 0.1, 0.3, 0.5])
def test_every_source_is_found_at_its_position(length_m):
    sc, temps, valid = render(SCENE, length_m)
    _, _, blobs = ThresholdDetector().detect(temps, valid)
    assert_found(positions(sc, blobs), [o[1:3] for o in SCENE])


def test_exposed_embers_are_found_even_when_heat_covers_the_whole_view():
    """length_m=1 이면 지중 열원(중심 141°C)은 옆 불씨의 열(0.6 m 밖 155°C)에 묻혀 봉우리가 없다."""
    sc, temps, valid = render(SCENE, 1.0)
    _, _, blobs = ThresholdDetector().detect(temps, valid)
    assert_found(positions(sc, blobs), [o[1:3] for o in SCENE if o[0] == 'exposed_ember'])


@pytest.mark.parametrize('label', ['buried_ember_zone', 'hotspot_3cm'])
def test_buried_source_alone_is_found_with_widest_spread(label):
    sc, temps, valid = render([(label, 2.6, -0.5, 0.25)], 1.0)
    _, _, blobs = ThresholdDetector().detect(temps, valid)
    assert_found(positions(sc, blobs), [(2.6, -0.5)])


def test_background_estimate_is_not_raised_by_spread_heat():
    _, temps, valid = render(SCENE, 0.5)
    ambient, _, _ = ThresholdDetector().detect(temps, valid)
    assert ambient < 30.0 < np.median(temps[valid])


def test_wide_warm_area_without_a_peak_is_not_a_source():
    """햇볕 받은 땅처럼 넓고 평평하게 따뜻한 곳은 기존처럼 열원이 아니다."""
    rng = np.random.default_rng(0)
    temps = 20.0 + rng.normal(0, 0.08, (480, 640)).astype(np.float32)
    temps[:, :280] += 10.0
    assert ThresholdDetector().detect(temps)[2] == []


def test_heat_seen_on_both_sides_of_a_trunk_is_one_source():
    sc, temps, valid = render([('exposed_ember', 2.6, 0.5, 0.2)], 0.5, trunk_px=(275, 315, 330, 1.8))
    _, _, blobs = ThresholdDetector().detect(temps, valid)
    assert_found(positions(sc, blobs), [(2.6, 0.5)])


@pytest.mark.parametrize('length_m', [0.3, 0.5, 1.0])
def test_heat_from_a_source_outside_the_view_is_not_reported(length_m):
    _, temps, valid = render([], length_m, hidden=[('exposed_ember', 2.5, 2.4, 0.3)])
    assert (temps[valid] > 23.5).sum() > 30                  # 열은 화면에 들어와 있다
    assert ThresholdDetector().detect(temps, valid)[2] == []


def test_partly_visible_hotspot_without_spread_is_still_reported():
    _, temps, valid = render([('exposed_ember', 2.0, 1.35, 0.2)], None)
    assert len(ThresholdDetector().detect(temps, valid)[2]) == 1


def test_smoke_on_ground_warmed_by_another_ember_stays_smoke_only():
    """옆 불씨가 데운 땅 위의 연기는 열 확인(confirmed)이 아니라 연기만 본 의심이어야 한다."""
    sc, temps, valid = render([('exposed_ember', 2.5, 0.9, 0.2)], 1.0)
    boxes = []
    for x, y in ((2.5, 0.9), (2.5, -0.4)):
        to_px = [project(sc['R_map_opt'].T @ (np.array([x + dx, y + dy, z]) - sc['t_map_opt']), K)
                 for dx in (-.17, .17) for dy in (-.17, .17) for z in (0.02, 0.47)]
        us, vs = zip(*to_px)
        boxes.append((min(us), min(vs), max(us), max(vs), 0.9 - 0.1 * len(boxes), 0))
    _, dt, hot = ThresholdDetector().detect(temps, valid)
    on_ember, beside = smoke_boxes_to_blobs(temps, dt, boxes, {0}, sc['depth'], K.fx, hot)
    assert on_ember.source == 'thermal' and on_ember.peak_c > 250
    assert beside.source == 'smoke'
    assert_found(positions(sc, [on_ember, beside]), [(2.5, 0.9), (2.5, -0.4)])
