"""분사 진압 반영 시험: 열화상에서 진압 지점이 식고 AFTER_SUPPRESS 가 판정하는지 확인한다.
연동: ember_vision/thermal_model.py, vision_spec_adapter_node.SpecAdapterCore.
"""
import numpy as np

from ember_vision.thermal_model import HeatSpreadParams, ThermalParams, ThermalSimulator
from ember_vision.vision_spec_adapter_node import SpecAdapterCore


def _render(extinguished):
    sim = ThermalSimulator(ThermalParams(noise_k=0.0, ground_variation_k=0.0,
                                         heat_spread=HeatSpreadParams(enabled=True)))
    seg = np.zeros((60, 80), np.int32)
    seg[25:35, 35:45] = 1
    u, v = np.meshgrid(np.arange(80), np.arange(60))
    points = np.stack([(u - 40) * 0.02, (v - 30) * 0.02, np.zeros_like(u, float)], axis=-1)
    truth = [{'label': 'exposed_ember', 'position': (0.0, 0.0, 0.0)}]
    return sim.render(seg, {1: 'exposed_ember'}, None, points, truth, None, extinguished)


def test_extinguished_spot_cools_down():
    assert _render(None).max() > 200.0
    assert _render([(0.0, 0.0, 0.0)])[30, 40] < 25.0


def test_other_place_stays_hot():
    assert _render([(5.0, 5.0, 0.0)]).max() > 200.0


def test_after_suppress_verdict():
    core = SpecAdapterCore()

    def verify(temp):
        return core.handle_capture_verify(
            mode='AFTER_SUPPRESS', mission_id='m', suspect_xyz=(1.0, 2.0, 0.0), max_temp_c=temp,
            peak_dt_k=temp - 20.0, rgb_path='r.jpg', thermal_path='t.jpg', measurement_method='projected')

    ok, verified, _, payload = verify(25.0)
    assert ok and verified and payload is None
    assert verify(280.0)[:2] == (True, False)


def test_extinguished_points_follow_impact_result():
    from ember_vision.thermal_sim_node import extinguished_points
    done = {'state': 'DONE', 'target_map_xyz': [1, 2, 0]}
    assert extinguished_points(done) == [(1.0, 2.0, 0.0)]
    assert extinguished_points({**done, 'extinguished': []}) == []
