"""열원 거리에 따른 열 확산(heat_spread) 테스트 (ROS 없이 실행).

thermal_model 의 순수 함수·ThermalSimulator, geometry.depth_to_points, evaluation.load_gt_file 이 대상이다.
거리 감쇠·합산·지중 감쇠·흡수 계수, 꺼져 있을 때 기존 출력과 동일한지, 열원 위치 선택을 검증한다.
"""
import json
import math
import os

import numpy as np
import pytest

from ember_vision.evaluation import is_true_source, load_gt_file
from ember_vision.fake_scene import make_intrinsics, render_scene
from ember_vision.geometry import depth_to_points
from ember_vision.thermal_model import (HeatSpreadParams, ThermalParams, ThermalSimulator,
                                        absorption_map, buried_surface_delta, heat_spread_delta)


def line(*xs):
    """x 축 위의 점들을 1×N×3 픽셀 좌표로."""
    return np.array([[[x, 0.0, 0.0] for x in xs]], np.float64)


# --- 순수 함수 ---------------------------------------------------------------
def test_delta_at_source_is_peak_and_follows_exponential():
    d = heat_spread_delta(line(0.0, 1.0, 2.5), [(0, 0, 0, 100.0, 0.0)], length_m=1.0)
    assert d.shape == (1, 3) and d.dtype == np.float32
    assert d[0] == pytest.approx([100.0, 100 * math.exp(-1), 100 * math.exp(-2.5)], rel=1e-5)


def test_delta_decreases_with_distance_and_is_zero_outside_max_radius():
    xs = np.linspace(0.0, 8.0, 81)
    d = heat_spread_delta(line(*xs), [(0, 0, 0, 100.0, 0.0)], length_m=1.0, max_radius_m=5.0)[0]
    inside = xs <= 5.0
    assert (np.diff(d[inside]) < 0).all() and (d[inside] > 0).all()
    assert (d[~inside] == 0).all()


def test_distance_is_three_dimensional():
    p = np.array([[[0.0, 0.0, 2.0]]])
    assert heat_spread_delta(p, [(0, 0, 0, 50.0, 0.0)])[0, 0] == pytest.approx(50 * math.exp(-2))


def test_two_sources_add_up():
    p = line(0.0, 0.5, 1.0)
    a, b = (0, 0, 0, 100.0, 0.0), (1.0, 0, 0, 40.0, 0.0)
    assert np.allclose(heat_spread_delta(p, [a, b]),
                       heat_spread_delta(p, [a]) + heat_spread_delta(p, [b]))


def test_buried_source_is_weaker_by_buried_surface_delta_ratio():
    p = line(0.0, 1.0)
    exposed = heat_spread_delta(p, [(0, 0, 0, 100.0, 0.0)])
    buried = heat_spread_delta(p, [(0, 0, 0, 100.0, 3.0)])
    deeper = heat_spread_delta(p, [(0, 0, 0, 100.0, 5.0)])
    assert (deeper < buried).all() and (buried < exposed).all()
    assert buried[0, 0] == pytest.approx(
        100.0 * buried_surface_delta(3.0) / buried_surface_delta(0.0), rel=1e-5)


def test_absorption_scales_delta_per_label():
    seg = np.array([[1, 2, 3, 4, 5]])
    labels = {1: 'grass', 2: 'tree', 3: 'rock', 4: 'sky', 5: 'soil_cover'}
    k = absorption_map(seg, labels, {'grass': 1.0, 'tree': 0.8, 'rock': 0.5, 'sky': 0.0})
    assert k[0].tolist() == pytest.approx([1.0, 0.8, 0.5, 0.0, 1.0])   # 목록에 없으면 1.0
    d = heat_spread_delta(line(*[1.0] * 5), [(0, 0, 0, 100.0, 0.0)], absorption=k)
    assert d[0] == pytest.approx(100 * math.exp(-1) * k[0], rel=1e-5)


def test_pixels_without_position_and_no_sources_give_zero():
    p = np.full((1, 2, 3), np.nan)
    assert (heat_spread_delta(p, [(0, 0, 0, 100.0, 0.0)]) == 0).all()
    assert (heat_spread_delta(line(0.0, 1.0), []) == 0).all()


@pytest.mark.parametrize('kw', [{'length_m': 0.0}, {'length_m': -1.0}, {'max_radius_m': 0.0}])
def test_invalid_spread_parameters_are_rejected(kw):
    with pytest.raises(ValueError):
        HeatSpreadParams(**kw)


# --- 좌표 --------------------------------------------------------------------
def test_depth_to_points_gives_map_coordinates():
    K = make_intrinsics()
    sc = render_scene(K)
    p = depth_to_points(sc['depth'], K, sc['R_map_opt'], sc['t_map_opt'])
    assert p.shape == (480, 640, 3)
    ground = np.isfinite(sc['depth'])
    assert np.abs(p[ground][:, 2]).max() < 0.06                  # 평지 z = 0 (픽셀 반 칸 오차)
    for label, x, y, _ in sc['objects']:
        m = sc['seg'] == next(i for i, v in sc['labels'].items() if v == label)
        assert np.linalg.norm(p[m].mean(axis=0)[:2] - [x, y]) < 0.06


def test_depth_to_points_marks_sky_as_nan():
    p = depth_to_points(np.array([[np.inf, 0.0, np.nan, 2.0]]), make_intrinsics(4, 1),
                        np.eye(3), np.zeros(3))
    assert np.isnan(p[0, :3]).all() and np.isfinite(p[0, 3]).all()


# --- 열화상에 적용 ------------------------------------------------------------
def scene(objects):
    K = make_intrinsics()
    sc = render_scene(K, objects=objects)
    labels = {k: v.lower() for k, v in sc['labels'].items()}
    pts = depth_to_points(sc['depth'], K, sc['R_map_opt'], sc['t_map_opt'])
    return sc, labels, pts, np.isfinite(sc['depth'])


def at(sc, pts, x, y):
    d = np.linalg.norm(np.nan_to_num(pts[..., :2], nan=1e6) - [x, y], axis=-1)
    return np.unravel_index(int(np.argmin(d)), d.shape)


def quiet(**spread):
    return ThermalParams(ambient_c=20.0, ground_variation_k=0.0, noise_k=0.0,
                         heat_spread=HeatSpreadParams(**spread))


EMBER = [('exposed_ember', 2.0, 0.0, 0.1), ('rock', 2.0, 0.8, 0.15)]


def test_disabled_output_is_identical_to_previous_version():
    """꺼져 있으면 좌표를 넘겨도 난수 순서까지 기존과 같아 픽셀 값이 완전히 같다."""
    sc, labels, pts, valid = scene(None)
    for tod in ('night', 'day'):
        base = ThermalSimulator(ThermalParams(time_of_day=tod, seed=3))
        sim = ThermalSimulator(ThermalParams(time_of_day=tod, seed=3))
        assert sim.p.heat_spread.enabled is False
        for _ in range(2):
            assert np.array_equal(base.render(sc['seg'], labels, valid),
                                  sim.render(sc['seg'], labels, valid, points=pts))


def test_enabled_adds_spread_before_noise():
    sc, labels, pts, valid = scene(EMBER)
    kw = {'seed': 3, 'ambient_c': 20.0}
    off = ThermalSimulator(ThermalParams(**kw)).render(sc['seg'], labels, valid)
    on = ThermalSimulator(ThermalParams(heat_spread=HeatSpreadParams(enabled=True), **kw)).render(
        sc['seg'], labels, valid, points=pts)
    v, u = at(sc, pts, 3.0, 0.0)                                  # 열원에서 1 m, 노이즈는 같음
    assert on[v, u] - off[v, u] == pytest.approx(265 * math.exp(-1), rel=0.03)


def test_source_heat_is_not_counted_twice():
    sc, labels, pts, valid = scene(EMBER)
    t = ThermalSimulator(quiet(enabled=True)).render(sc['seg'], labels, valid, points=pts)
    assert t[at(sc, pts, 2.0, 0.0)] == pytest.approx(20 + 265, abs=8)
    assert t.max() <= 20 + 265 + 1e-3


def test_neighbour_assets_heat_up_by_absorption():
    sc, labels, pts, valid = scene(EMBER)
    t = {a: ThermalSimulator(quiet(enabled=True, absorption={'rock': a})).render(
        sc['seg'], labels, valid, points=pts) for a in (0.0, 0.5, 1.0)}
    rock = at(sc, pts, 2.0, 0.8)
    full = t[1.0][rock] - t[0.0][rock]
    assert full == pytest.approx(265 * math.exp(-0.8), rel=0.03)
    assert t[0.5][rock] - t[0.0][rock] == pytest.approx(full / 2, rel=0.01)
    assert (t[1.0][~valid] == 10.0).all()                        # 하늘은 그대로


def test_ground_truth_position_heats_ground_even_if_source_is_not_visible():
    sc, labels, pts, valid = scene([])
    gts = [{'label': 'exposed_ember', 'position': [2.0, 0.0, 0.0]},
           {'label': 'rock', 'position': [2.0, 1.5, 0.0]}]        # 바위는 열원이 아님
    t = ThermalSimulator(quiet(enabled=True)).render(sc['seg'], labels, valid, points=pts,
                                                    ground_truth=gts)
    assert t[at(sc, pts, 3.0, 0.0)] == pytest.approx(20 + 265 * math.exp(-1), rel=0.03)
    off = ThermalSimulator(quiet(enabled=True)).render(sc['seg'], labels, valid, points=pts)
    assert off[valid].max() == 20.0                              # 정답도 hot 픽셀도 없으면 변화 없음


def test_without_ground_truth_each_visible_ember_is_its_own_source():
    """같은 라벨(같은 semantic ID) 불씨 둘의 가운데가 아니라 각각의 중심이 열원이어야 한다."""
    sc, labels, pts, valid = scene([('exposed_ember', 2.0, -0.8, 0.1), ('exposed_ember', 2.0, 0.8, 0.1)])
    seg = np.where(sc['seg'] == 3, 2, sc['seg'])
    src = sorted(ThermalSimulator(quiet(enabled=True)).heat_sources(seg, labels, pts),
                 key=lambda s: s[1])
    assert len(src) == 2
    for s, y in zip(src, (-0.8, 0.8)):
        assert np.linalg.norm(np.array(s[:2]) - [2.0, y]) < 0.05
        assert s[3] == pytest.approx(265.0) and s[4] == 0.0


def test_ember_split_by_grass_is_one_source():
    sc, labels, pts, _ = scene([('exposed_ember', 2.0, 0.0, 0.15)])
    seg = sc['seg'].copy()
    u = int(np.nonzero(seg == 2)[1].mean())
    seg[:, u - 1:u + 2] = 1                                       # 앞을 가리는 얇은 풀잎
    assert len(ThermalSimulator(quiet(enabled=True)).heat_sources(seg, labels, pts)) == 1


@pytest.mark.parametrize('label', ['hotspot_3cm', 'buried_ember_zone'])
def test_buried_source_matches_its_label_surface_temperature(label):
    sim = ThermalSimulator(quiet(enabled=True))
    gt = [{'label': label, 'position': [0.0, 0.0, 0.0]}]
    d = heat_spread_delta(line(0.0), sim.heat_sources(None, {}, None, gt))
    assert d[0, 0] == pytest.approx(sim.rule_for(label).delta_k, rel=1e-5)
    sim.p.dug_all = True                                          # 굴착하면 노출 열원이 됨
    dug = sim.heat_sources(None, {}, None, gt)[0]
    assert dug[4] == 0.0 and dug[3] == sim.rule_for(label).delta_k


# --- 정답 파일 ----------------------------------------------------------------
def test_load_gt_file_reads_yaml_and_simulator_json(tmp_path):
    here = os.path.dirname(os.path.abspath(__file__))
    gts = load_gt_file(os.path.join(here, '..', 'config', 'fake_ground_truth.yaml'))
    assert gts[0] == {'label': 'hotspot_3cm', 'position': [2.0, 0.3, 0.0]}

    f = tmp_path / 'embers_gt.json'                               # isaac_sim/embers_gt.json 형식
    f.write_text(json.dumps({'frame': 'map', 'label': 'exposed_ember', 'embers': [
        {'id': 'Ember_00', 'x': 2.37, 'y': -8.075, 'z': 0.042, 'temp_c': 229},
        {'id': 'Ember_01', 'x': 1.0, 'y': 2.0, 'z': 0.0, 'label': 'buried_ember_zone'}]}))
    assert load_gt_file(str(f)) == [
        {'label': 'exposed_ember', 'position': [2.37, -8.075, 0.042]},
        {'label': 'buried_ember_zone', 'position': [1.0, 2.0, 0.0]}]


def test_spec_ember_labels_count_as_true_sources():
    assert is_true_source('exposed_ember') and is_true_source('buried_ember_zone')
    assert is_true_source('hotspot_3cm') and not is_true_source('rock')


def test_vision_yaml_defaults():
    import yaml
    with open(os.path.join(os.path.dirname(__file__), '..', 'config', 'vision.yaml'),
              encoding='utf-8') as f:
        hs = yaml.safe_load(f)['thermal_sim_node']['ros__parameters']['heat_spread']
    assert hs['enabled'] is False and hs['length_m'] == 1.0 and hs['max_radius_m'] == 5.0
    assert {'grass:1.0', 'tree:0.8', 'rock:0.5', 'sky:0.0'} <= set(hs['absorption'])
