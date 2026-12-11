"""
avoid_planner 단위 테스트 (ROS 불필요): 방향 선택, 감속·제자리 회전, ARRIVED, ESCAPE/tabu, 정체·진척 FAILED, 가속 제한.
히스토그램은 로봇 중심 기준 칸별 거리(팽창 전)를 직접 만들어 넣는다.
"""
import math

import numpy as np

from ember_navigation.avoid_planner import (
    ARRIVED, AVOID, ESCAPE, FAILED, GO_TO_GOAL, IDLE, AvoidPlanner, PlannerConfig,
    VelocityLimiter,
)
from ember_navigation.polar_histogram import PolarGrid

G = PolarGrid(72)
MAX = 15.0


def empty():
    return np.full(72, MAX)


def put(h, angle_deg, dist, width_deg=0.0):
    """angle_deg ± width_deg 범위 칸에 거리 dist 장애물 배치."""
    diff = np.abs((G.centers - math.radians(angle_deg) + math.pi) % (2 * math.pi) - math.pi)
    h[diff <= math.radians(width_deg) + G.increment / 2] = dist
    return h


def planner(**kw):
    p = AvoidPlanner(PlannerConfig(**kw))
    p.set_goal(10.0, 0.0)
    return p


def test_idle_without_goal():
    p = AvoidPlanner()
    out = p.step(empty(), 0, 0, 0, 0.0)
    assert out.state == IDLE and out.vx == 0.0


def test_free_path_goes_straight():
    p = planner()
    out = p.step(empty(), 0, 0, 0, 0.0)
    assert out.state == GO_TO_GOAL
    assert abs(out.heading) < 1e-9 and out.vx > 0.4 and abs(out.wz) < 1e-9


def test_tree_ahead_triggers_avoid_and_steers_aside():
    p = planner()
    out = p.step(put(empty(), 0, 2.5), 0, 0, 0, 0.0)
    assert out.state == AVOID
    assert abs(out.heading) > math.radians(10) and abs(out.wz) > 0.0


def test_far_tree_does_not_block():
    p = planner()
    out = p.step(put(empty(), 0, 6.0), 0, 0, 0, 0.0)
    assert out.state == GO_TO_GOAL


def test_hysteresis_keeps_side():
    p = planner()
    h = put(empty(), 0, 2.5)
    first = p.step(h, 0, 0, 0, 0.0).heading
    for k in range(5):
        assert np.sign(p.step(h, 0, 0, 0, 0.1 * (k + 1)).heading) == np.sign(first)


def test_slowdown_and_stop_near_front_obstacle():
    p = planner()
    # 전방 0.55(몸체)+0.2 → 여유 0.2 < stop_dist 0.3: 전진 금지
    out = p.step(put(empty(), 0, 0.75, 10), 0, 0, 0, 0.0)
    assert out.vx == 0.0


def test_rotate_in_place_when_goal_behind():
    p = AvoidPlanner()
    p.set_goal(-5.0, 0.0)
    out = p.step(empty(), 0, 0, 0, 0.0)
    assert out.vx == 0.0 and abs(out.wz) == p.cfg.wz_max


def test_arrival():
    p = planner()
    out = p.step(empty(), 9.8, 0.0, 0, 0.0)
    assert out.state == ARRIVED
    assert p.step(empty(), 9.8, 0.0, 0, 0.1).vx == 0.0


def test_escape_moves_backward_without_rotation_and_records_tabu():
    p = planner()
    h = empty()
    put(h, 0, 0.7, 35)
    put(h, 90, 0.4, 35)
    put(h, -90, 0.4, 35)
    out = p.step(h, 0, 0, 0, 0.0)
    assert out.state == ESCAPE
    assert out.vx < 0.0 and out.wz == 0.0
    assert len(p.tabu) == 1 and p.tabu[0][0] > 0.5        # 전방 1 m에 기록


def test_escape_exits_when_side_opens():
    p = planner()
    h = empty()
    put(h, 0, 0.7, 35)
    put(h, 90, 0.4, 35)
    put(h, -90, 0.4, 35)
    p.step(h, 0, 0, 0, 0.0)
    out = p.step(put(empty(), 0, 0.7, 35), -1.0, 0, 0, 0.5)
    assert out.state in (AVOID, GO_TO_GOAL)


def test_escape_timeout_fails():
    p = planner(escape_timeout=2.0)
    h = empty()
    put(h, 0, 0.7, 35)
    put(h, 90, 0.4, 35)
    put(h, -90, 0.4, 35)
    p.step(h, 0, 0, 0, 0.0)
    assert p.step(h, 0, 0, 0, 3.0).state == FAILED


def test_tabu_blocks_goal_direction():
    p = planner()
    p.tabu.append((3.0, 0.0))
    out = p.step(empty(), 0, 0, 0, 0.0)
    assert out.state == AVOID and abs(out.heading) > math.asin(1.5 / 3.0) - G.increment


def test_dead_end_records_tabu():
    """U자 안: 전방과 양옆이 lookahead 안에서 막혀 목표 반대로 돌아서야 하면 tabu 기록."""
    p = planner()
    h = put(empty(), 0, 1.8, 100)
    out = p.step(h, 0, 0, 0, 0.0)
    assert out.state == AVOID and abs(out.heading) > 2.0
    assert len(p.tabu) == 1


def test_stall_fails_only_while_moving_states():
    p = planner(stall_time=3.0)
    h = put(empty(), 0, 2.5)
    for k in range(40):
        out = p.step(h, 0, 0, 0, 0.1 * k)
    assert out.state == FAILED


def test_stall_timer_reset():
    p = planner(stall_time=3.0)
    h = put(empty(), 0, 2.5)
    p.step(h, 0, 0, 0, 0.0)
    p.step(h, 0, 0, 0, 2.0)
    p.reset_stall()
    assert p.step(h, 0, 0, 0, 4.0).state != FAILED


def test_progress_timeout_catches_oscillation():
    p = planner(progress_timeout=5.0)
    for k in range(80):
        x = 0.5 * (k % 2)          # 0.5 m 왕복: 위치 정체 감지는 계속 리셋됨
        out = p.step(empty(), x, 0, 0, 0.1 * k)
    assert out.state == FAILED and 'progress' in p.reason


def test_new_goal_resets_terminal_state():
    p = planner()
    p.step(empty(), 9.9, 0, 0, 0.0)
    assert p.state == ARRIVED
    p.set_goal(0.0, 5.0)
    assert p.state == GO_TO_GOAL and p.tabu == []


def test_velocity_limiter():
    lim = VelocityLimiter(ax=1.0, ay=1.0, aw=2.0)
    vx, vy, wz = lim(2.0, 1.0, -3.0, 0.1)
    assert (vx, vy, wz) == (0.1, 0.1, -0.2)
    for _ in range(50):
        vx, vy, wz = lim(2.0, 1.0, -3.0, 0.1)
    assert (vx, vy, wz) == (0.8, 0.3, -0.8)


def test_tabu_outweighs_angle_cost():
    """U자 안쪽 대각선(열림 판정)보다 tabu 없는 후방 출구가 우선돼야 한다 (dead_end 회귀)."""
    p = planner()
    p.tabu.append((1.0, 0.0))
    h = put(empty(), 180, MAX)           # 전 방향 열림, 단 전방 반구는 tabu
    out = p.step(h, 0, 0, 0, 0.0)
    assert abs(out.heading) > math.pi / 2


def test_avoid_to_goal_hysteresis():
    """팽창을 끈 상태에서: 목표 칸만 열리고 옆 칸이 막혀 있으면 margin=1은 AVOID 유지, margin=0은 복귀."""
    results = {}
    for margin in (0, 1):
        p = planner(half_width=0.01, inflation_margin=0.0, goal_free_margin_bins=margin)
        p.step(put(empty(), 2.5, 2.5, 3), 0, 0, 0, 0.0)
        assert p.state == AVOID
        h = put(empty(), 7.5, 2.5)        # 목표 칸(중심 2.5°)은 열림, 옆 칸(7.5°)은 막힘
        results[margin] = p.step(h, 0, 0, 0, 0.1).state
    assert results == {0: GO_TO_GOAL, 1: AVOID}
