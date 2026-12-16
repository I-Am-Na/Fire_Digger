"""sim time 기반 타임아웃과 /clock 정지(시뮬레이터 일시정지·종료) 감지 공통 유틸 (ROS 의존 없음).
역할: 타임아웃은 sim time 으로 세고, 실제 시간으로 stall_sec 동안 sim time 이 전혀 늘지 않으면 정지로 판정한다.
연동: excavate_ember_server_node(FSM dt/경과시간), mission_manager_node(_wait_future 마감) — 노드가 get_clock() 값을 넣어준다.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

DEFAULT_CLOCK_STALL_SEC = 3.0


class ClockStallMonitor:
    """sim time 이 실제 시간 stall_sec 이상 멈춰 있는지 감지한다.

    update(sim_now) 를 주기적으로 호출한다. sim time 이 늘어나면 기준 실제 시각을 갱신하고,
    늘지 않은 채(같거나 뒤로 감) 실제 시간 stall_sec 가 지나면 True(정지)를 반환한다.
    stall_sec <= 0 이면 감지를 끈다.
    """

    def __init__(self, stall_sec: float = DEFAULT_CLOCK_STALL_SEC,
                 wall_fn: Callable[[], float] = time.monotonic) -> None:
        self.stall_sec = float(stall_sec)
        self._wall_fn = wall_fn
        self._last_sim: Optional[float] = None
        self._last_advance_wall = wall_fn()

    def reset(self, sim_now: Optional[float] = None) -> None:
        self._last_sim = sim_now
        self._last_advance_wall = self._wall_fn()

    def stalled_for_sec(self) -> float:
        return self._wall_fn() - self._last_advance_wall

    def update(self, sim_now: float) -> bool:
        if self._last_sim is None or sim_now > self._last_sim:
            self._last_sim = sim_now
            self._last_advance_wall = self._wall_fn()
            return False
        return self.stall_sec > 0.0 and self.stalled_for_sec() >= self.stall_sec


def sim_step_dt(prev_sim: float, now_sim: float, max_dt: float = 0.5) -> float:
    """FSM 에 넣을 sim time 증분. 시간이 뒤로 가면 0, 순간 점프는 max_dt 로 제한."""
    return min(max(0.0, now_sim - prev_sim), max_dt)
