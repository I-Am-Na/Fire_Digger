"""sim_clock(ClockStallMonitor, sim_step_dt) 단위 테스트.
역할: /clock 정지 감지와 sim time 증분 계산이 시뮬레이터 정지·저속·시간 역행에서 올바른지 검증한다.
연동: ember_mission/sim_clock.py (excavate_ember_server_node, mission_manager_node 에서 사용).
"""

from ember_mission.sim_clock import ClockStallMonitor, sim_step_dt


class FakeWall:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_stall_detected_when_sim_time_frozen():
    wall = FakeWall()
    mon = ClockStallMonitor(3.0, wall_fn=wall)
    mon.reset(10.0)
    for _ in range(29):
        wall.t += 0.1
        assert not mon.update(10.0)
    wall.t += 0.15
    assert mon.update(10.0)


def test_slow_sim_is_not_stall():
    # 시뮬레이터가 실시간의 1/10 속도라도 늘고 있으면 정지가 아니다
    wall = FakeWall()
    mon = ClockStallMonitor(3.0, wall_fn=wall)
    mon.reset(0.0)
    sim = 0.0
    for _ in range(200):
        wall.t += 0.1
        sim += 0.01
        assert not mon.update(sim)


def test_no_clock_received_counts_as_stall():
    # use_sim_time 인데 /clock 미수신이면 시간이 0 에 머문다 → 정지로 판정
    wall = FakeWall()
    mon = ClockStallMonitor(3.0, wall_fn=wall)
    mon.reset(0.0)
    wall.t += 3.5
    assert mon.update(0.0)


def test_backward_jump_is_not_progress_and_disabled_monitor():
    wall = FakeWall()
    mon = ClockStallMonitor(3.0, wall_fn=wall)
    mon.reset(50.0)
    wall.t += 4.0
    assert mon.update(1.0)          # 시뮬레이터 리셋(시간 역행)은 진행으로 보지 않음
    off = ClockStallMonitor(0.0, wall_fn=wall)
    off.reset(5.0)
    wall.t += 100.0
    assert not off.update(5.0)


def test_sim_step_dt_clamps():
    assert sim_step_dt(1.0, 1.05) == 1.05 - 1.0
    assert sim_step_dt(5.0, 1.0) == 0.0
    assert sim_step_dt(0.0, 10.0) == 0.5
