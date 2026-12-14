"""시간에 따라 열이 퍼지는 열 확산(heat_spread.time_constant_s) 테스트 (ROS 없이 실행).

thermal_model 의 heat_spread_delta, ThermalSimulator.render, HeatClock 이 대상이다.
열전도 방정식의 수치 해와 비교하고, 오래 지나면 거리만 쓰는 기존 공식과 같아지는지 확인한다.
"""
import math
import os

import numpy as np
import pytest

from ember_vision.thermal_model import (HeatClock, HeatSpreadParams, ThermalParams,
                                        ThermalSimulator, heat_spread_delta)

XS = np.array([0.0, 0.1, 0.3, 0.6, 1.0, 1.5])
SRC = [(0, 0, 0, 100.0, 0.0)]
BURIED = [(0, 0, 0, 100.0, 3.0)]


def line(xs):
    return np.array([[[x, 0.0, 0.0] for x in xs]], np.float64)


def spread(t, sources=SRC, xs=XS, length_m=0.3, tau=60.0):
    return heat_spread_delta(line(xs), sources, length_m=length_m, elapsed_s=t,
                             time_constant_s=tau)[0]


def test_matches_numerical_solution_of_heat_equation():
    """dT/dt = a * d2T/dx2 - T / tau (a = L^2 / tau) 를 차분으로 푼 값과 같아야 한다."""
    length, tau, t_end = 0.3, 60.0, 30.0
    dx = 0.01
    a = length ** 2 / tau
    n = 2000
    dt = t_end / n
    assert a * dt / dx ** 2 < 0.5                       # 차분이 안정한 조건
    T = np.zeros(601)
    T[0] = 100.0
    for _ in range(n):
        T[1:-1] += dt * (a * (T[2:] - 2 * T[1:-1] + T[:-2]) / dx ** 2 - T[1:-1] / tau)
    expected = [T[int(round(x / dx))] for x in XS]
    assert spread(t_end) == pytest.approx(expected, abs=0.3)


def test_heat_rises_with_time_and_near_ground_warms_first():
    d = np.array([spread(t) for t in (0.0, 5.0, 20.0, 60.0, 200.0)])
    assert (d[0, 1:] == 0).all()                        # 처음에는 주변으로 안 퍼졌다
    assert (np.diff(d[:, 1:4], axis=0) > 0).all()       # 시간이 갈수록 오른다
    ratio = d[2] / spread(1e6)
    assert (np.diff(ratio) < 0).all()                   # 가까운 곳이 먼저 다 데워진다


def test_long_time_equals_distance_only_formula():
    steady = heat_spread_delta(line(XS), SRC, length_m=0.3)[0]
    assert spread(1e6) == pytest.approx(steady, rel=1e-3)


def test_time_constant_zero_keeps_previous_values():
    steady = heat_spread_delta(line(XS), BURIED, length_m=0.3)
    off = heat_spread_delta(line(XS), BURIED, length_m=0.3, elapsed_s=1.0, time_constant_s=0.0)
    assert np.array_equal(steady, off)


def test_exposed_ember_is_hot_at_once_but_buried_surface_warms_slowly():
    assert spread(0.0)[0] == pytest.approx(100.0)
    full = spread(1e6, BURIED)[0]
    early = [spread(t, BURIED)[0] for t in (0.0, 0.1, 1.0, 10.0)]
    assert early[0] == 0.0 and (np.diff(early) > 0).all() and early[-1] < full


def test_extreme_values_stay_finite():
    for length, t in ((0.001, 1.0), (0.001, 1e9), (50.0, 1e-6), (0.3, 1e12)):
        d = spread(t, length_m=length, tau=10.0)
        assert np.isfinite(d).all() and (d >= 0).all() and (d <= 100.0 + 1e-3).all()


# --- 열화상에 적용 ------------------------------------------------------------
def strip(label):
    """x 축을 따라 놓인 지면. 가운데(원점) 픽셀들이 열원."""
    xs = np.linspace(-2, 2, 201)
    pts = np.zeros((41, 201, 3), np.float32)
    pts[..., 0], pts[..., 1] = np.meshgrid(xs, np.linspace(-0.4, 0.4, 41))
    seg = np.where(np.hypot(pts[..., 0], pts[..., 1]) < 0.1, 2, 1)
    return seg, {1: 'ground', 2: label}, pts


def render(label, t, **hs):
    seg, names, pts = strip(label)
    p = ThermalParams(ambient_c=20.0, ground_variation_k=0.0, noise_k=0.0,
                      heat_spread=HeatSpreadParams(enabled=True, length_m=0.3, **hs))
    return ThermalSimulator(p).render(
        seg, names, points=pts, elapsed_s=t,
        ground_truth=[{'label': label, 'position': [0.0, 0.0, 0.0]}])


def test_rendered_ground_warms_and_settles_at_steady_value():
    far = [render('exposed_ember', t, time_constant_s=60.0)[20, 130] for t in (0, 10, 60, 1e6)]
    assert far[0] == pytest.approx(20.0, abs=0.01) and (np.diff(far) > 0).all()
    assert far[-1] == pytest.approx(render('exposed_ember', None)[20, 130], abs=0.1)


def test_rendered_buried_source_itself_starts_cold():
    t = [render('buried_ember_zone', s, time_constant_s=60.0)[20, 100] for s in (0, 1, 1e6)]
    assert t[0] == pytest.approx(20.0, abs=0.01) and t[0] < t[1] < t[2]
    assert t[2] == pytest.approx(20 + 60, abs=1.0)
    assert render('exposed_ember', 0, time_constant_s=60.0)[20, 100] > 20 + 200


def test_buried_source_does_not_jump_when_one_frame_has_no_positions():
    """깊이가 늦어 확산을 건너뛴 프레임에서도 묻힌 열원은 그 시각의 온도여야 한다."""
    seg, names, pts = strip('buried_ember_zone')
    p = ThermalParams(ambient_c=20.0, ground_variation_k=0.0, noise_k=0.0,
                      heat_spread=HeatSpreadParams(enabled=True, length_m=0.3, time_constant_s=60.0))
    sim = ThermalSimulator(p)
    with_pts, without = (sim.render(seg, names, points=q, elapsed_s=0.5)[20, 100] for q in (pts, None))
    assert without == pytest.approx(with_pts, abs=0.5) and without < 20 + 50


def test_without_time_constant_render_ignores_elapsed_time():
    for label in ('exposed_ember', 'buried_ember_zone'):
        assert np.array_equal(render(label, None), render(label, 3.0))


def test_negative_time_constant_is_rejected():
    with pytest.raises(ValueError):
        HeatSpreadParams(time_constant_s=-1.0)


# --- 경과 시간 ----------------------------------------------------------------
def test_clock_counts_from_first_active_frame():
    c = HeatClock()
    assert c.elapsed(100.0, active=True) == 0.0
    assert c.elapsed(107.5, active=True) == 7.5


def test_clock_restarts_when_turned_off_or_when_simulator_time_goes_back():
    c = HeatClock()
    c.elapsed(100.0, active=True)
    assert c.elapsed(110.0, active=False) is None
    assert c.elapsed(120.0, active=True) == 0.0
    assert c.elapsed(130.0, active=True) == 10.0
    assert c.elapsed(2.0, active=True) == 0.0           # Isaac stop/play
    assert c.elapsed(5.0, active=True) == 3.0


def test_vision_yaml_keeps_time_effect_off_by_default():
    import yaml
    with open(os.path.join(os.path.dirname(__file__), '..', 'config', 'vision.yaml'),
              encoding='utf-8') as f:
        hs = yaml.safe_load(f)['thermal_sim_node']['ros__parameters']['heat_spread']
    assert hs['time_constant_s'] == 0.0
    assert math.isclose(HeatSpreadParams().time_constant_s, 0.0)
