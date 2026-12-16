"""ROS 없이 돌아가는 핵심 로직 테스트: python3 -m pytest test/ -q"""
import math

import numpy as np

from ember_vision.detection import make_detector
from ember_vision.fake_scene import make_intrinsics, render_scene
from ember_vision.geometry import (apply_rt, backproject, project, quat_to_rot,
                                      robust_depth, rot_to_quat)
from ember_vision.image_utils import imgmsg_to_numpy
from ember_vision.thermal_model import (ThermalParams, ThermalSimulator,
                                           buried_surface_delta, parse_semantic_labels)
from ember_vision.tracking import SuspectRegistry
from ember_vision.verification import judge, measure_roi


def _pipeline(time_of_day='night', dug=False):
    K = make_intrinsics()
    sc = render_scene(K)
    sim = ThermalSimulator(ThermalParams(time_of_day=time_of_day, dug_all=dug, seed=1))
    temps = sim.render(sc['seg'], sc['labels'], valid_mask=np.isfinite(sc['depth']))
    det = make_detector('threshold', delta_threshold_k=3.0, min_area_px=30)
    ambient, _, blobs = det.detect(temps, np.isfinite(sc['depth']))
    pts = []
    for b in blobs:
        z = robust_depth(sc['depth'], b.core_mask)
        p_map = apply_rt(sc['R_map_opt'], sc['t_map_opt'], backproject(b.u, b.v, z, K))
        pts.append((b, p_map))
    return K, sc, temps, ambient, pts


def _near(pts, x, y, tol=0.2):
    return [p for p in pts if math.hypot(p[1][0] - x, p[1][1] - y) < tol]


def test_buried_model_matches_report():
    assert abs(buried_surface_delta(1.0) - 21.0) < 0.01
    assert abs(buried_surface_delta(5.0) - 5.0) < 0.01


def test_parse_isaac_labels():
    m = parse_semantic_labels({'0': {'class': 'BACKGROUND'}, '2': {'class': 'Hotspot_3cm,foo'},
                               '4': 'temperature:314 class:exposed_ember',
                               '5': 'class:Tree temperature:20',
                               '6': 'temperature:80;class:buried_ember_zone',
                               '7': 'exposed_ember',
                               'time_stamp': {'sec': 1}})
    assert m == {0: 'background', 2: 'hotspot_3cm', 4: 'exposed_ember',
                 5: 'tree', 6: 'buried_ember_zone', 7: 'exposed_ember'}
    sim = ThermalSimulator(ThermalParams())
    assert sim.rule_for(m[4]).kind == 'exposed'
    assert sim.rule_for(m[4]).delta_k == ThermalParams().spec_exposed_delta_k


def test_parse_isaac_labels_class_with_bare_attributes():
    # 실제 Isaac /camera/semantic_labels: class 값 뒤에 다른 semantic type 이 "k:v" 로 붙어 온다
    m = parse_semantic_labels({'2': {'class': 'soil_cover temperature:20'},
                               '6': {'class': 'rock temperature:21'},
                               '7': {'class': 'exposed_ember temperature:314'},
                               '8': 'temperature:80 buried_ember_zone'})
    assert m == {2: 'soil_cover', 6: 'rock', 7: 'exposed_ember', 8: 'buried_ember_zone'}
    assert ThermalSimulator(ThermalParams()).rule_for(m[7]).kind == 'exposed'


def test_night_detects_only_hotspots_with_correct_3d():
    _, _, _, _, pts = _pipeline('night')
    assert _near(pts, 2.0, 0.3), pts
    assert _near(pts, 3.5, 0.9), pts
    assert not _near(pts, 2.6, -0.7), '밤에는 바위가 잡히면 안 됨'
    for _, p in pts:
        assert abs(p[2]) < 0.05   # 지면 위


def test_day_rock_false_positive_then_cleared_by_dig():
    K, sc, temps_before, amb_b, pts = _pipeline('day')
    rock = _near(pts, 2.6, -0.7)
    hot = _near(pts, 2.0, 0.3)
    assert rock and hot, '낮에는 바위도 의심 지점으로 잡혀야 함'

    _, _, temps_after, amb_a, _ = _pipeline('day', dug=True)

    def meas(temps, amb, p_map):
        p_opt = sc['R_map_opt'].T @ (p_map - sc['t_map_opt'])
        u, v = project(p_opt, K)
        return measure_roi(temps, amb, u, v, K.fx * 0.3 / p_opt[2])

    for target, expected in ((hot[0][1], 'confirmed'), (rock[0][1], 'cleared')):
        verdict, _ = judge(meas(temps_before, amb_b, target), meas(temps_after, amb_a, target))
        assert verdict == expected


def test_registry_merges_and_promotes():
    r = SuspectRegistry(merge_radius_m=0.5, min_hits=3)
    for i in range(3):
        s = r.update([1.0 + 0.05 * i, 0, 0], 8.0, 25.0, float(i))
    assert len(r.all()) == 1 and s.state == 'suspect'
    r.set_state(s.id, 'cleared')
    r.update([1.1, 0.1, 0], 8.0, 25.0, 5.0)
    assert len(r.all()) == 1 and r.get(s.id).state == 'cleared'


def test_quaternion_roundtrip():
    from ember_vision.geometry import look_down_camera_rotation
    R = look_down_camera_rotation(0.6, 0.4)
    assert np.allclose(quat_to_rot(*rot_to_quat(R)), R, atol=1e-9)


def test_imgmsg_roundtrip_with_row_padding():
    class Msg:
        pass
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    m = Msg()
    m.height, m.width, m.encoding, m.is_bigendian = 3, 4, '32FC1', 0
    m.step = 4 * 4 + 8   # 행마다 8바이트 패딩
    m.data = b''.join(row.tobytes() + b'\x00' * 8 for row in arr)
    assert np.array_equal(imgmsg_to_numpy(m), arr)


def test_evaluation_recall_fp_and_error():
    from ember_vision.evaluation import (FrameErrorAccumulator, evaluate_suspects,
                                            parse_gt_strings, world_to_map)
    gts = parse_gt_strings(['hotspot_3cm:2.0,0.3,0.0', 'rock:2.6,-0.7,0', 'hotspot_1cm:3.5,0.9,0'])
    sus = [{'id': 1, 'state': 'suspect', 'position': [2.03, 0.3, 0.0]},
           {'id': 2, 'state': 'cleared', 'position': [2.6, -0.68, 0.0]}]
    r = evaluate_suspects(gts, sus, 1.0)
    assert r['detected'] == 1 and r['true_sources'] == 2 and r['false_positive'] == 1
    assert abs(r['err_xy_mean_m'] - 0.03) < 1e-6
    acc = FrameErrorAccumulator(gts)
    acc.add([2.0, 0.4, 0.0])
    assert abs(acc.summary()['mean_m'] - 0.1) < 1e-6
    assert np.allclose(world_to_map([1.0, 2.0, 0.0], [1.0, 0.0, 0.0, 90.0]), [2.0, 0.0, 0.0])


def test_perf_stats():
    from ember_vision.perf import PerfStats
    p = PerfStats(window_s=10)
    for i in range(11):
        p.add(0.01, 0.02, now=i * 0.1)
    s = p.summary(now=1.0)
    assert abs(s['fps'] - 10.0) < 1e-6 and abs(s['proc_ms_mean'] - 10.0) < 1e-6


def test_spec_thermal_intensity_follows_interface_spec_2_2():
    from ember_vision.image_utils import spec_thermal_intensity
    t = np.array([[18.0, 28.0, 55.0, 95.0, 220.0, 380.0, 900.0, np.nan]], np.float32)
    out = spec_thermal_intensity(t)
    assert out.dtype == np.uint8
    assert out[0, :7].tolist() == [20, 50, 110, 170, 220, 255, 255]
    assert out[0, 7] == 0


def test_configured_ambient_is_inside_spec_background_range():
    import os
    import yaml
    path = os.path.join(os.path.dirname(__file__), '..', 'config', 'vision.yaml')
    with open(path, encoding='utf-8') as f:
        p = yaml.safe_load(f)['thermal_sim_node']['ros__parameters']
    margin = 1.5 * p['ground_variation_k']
    assert 18.0 <= p['ambient_c'] - margin and p['ambient_c'] + margin <= 28.0
