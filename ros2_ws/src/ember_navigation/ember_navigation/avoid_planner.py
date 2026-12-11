"""
Nav2 없는 국소 회피 플래너 (ROS 비의존): 극좌표 히스토그램 → 진행 방향·속도·상태 머신.
상태: IDLE → GO_TO_GOAL ↔ AVOID → ESCAPE → ARRIVED / FAILED (tabu 리스트, 정체 감지, 가속 제한 포함).
depth_avoid_nav_node가 15Hz로 step()을 호출하고 결과를 /cmd_vel, /avoid/state로 발행한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ember_navigation.polar_histogram import (
    PolarGrid, body_extent, inflate_histogram, sector_min, wrap_angle,
)

IDLE = 'IDLE'
GO_TO_GOAL = 'GO_TO_GOAL'
AVOID = 'AVOID'
ESCAPE = 'ESCAPE'
ARRIVED = 'ARRIVED'
FAILED = 'FAILED'

MOVING_STATES = (GO_TO_GOAL, AVOID)
ACTIVE_STATES = (GO_TO_GOAL, AVOID, ESCAPE)
TERMINAL_STATES = (IDLE, ARRIVED, FAILED)


@dataclass
class PlannerConfig:
    """플래너 파라미터. 거리 임계값(stop/safe/lookahead/escape)은 모두 '몸체 표면 기준 여유 거리'(m)."""

    num_bins: int = 72
    max_range: float = 15.0
    # 로봇 몸체 (Spot 기준 약 1.1 m × 0.5 m)
    half_length: float = 0.55
    half_width: float = 0.25
    inflation_margin: float = 0.25      # 측면 여유. 팽창 반경 = half_width + inflation_margin
    # 거리 임계값
    stop_dist: float = 0.3              # 이보다 가까우면 전진 금지
    safe_dist: float = 1.0              # 이보다 멀면 전속, 사이는 선형 감속
    lookahead_dist: float = 2.5         # 진행 방향 선택 시 이 거리 안에 장애물이 있으면 막힘
    goal_tolerance: float = 0.3
    goal_slowdown_dist: float = 1.0
    # 속도 제한 (INTERFACE_SPEC /cmd_vel 안전 범위)
    v_max: float = 0.5
    vx_min: float = -0.5
    vx_max: float = 0.8
    vy_max: float = 0.3
    wz_max: float = 0.8
    k_yaw: float = 1.2
    rotate_in_place_angle: float = np.pi / 2.0
    # 방향 비용
    w_prev: float = 0.3
    goal_free_margin_bins: int = 1      # AVOID→GO_TO_GOAL 복귀 시 목표 칸 양옆 이 개수만큼도 열려 있어야 함 (상태 떨림 방지)
    # ESCAPE
    escape_trigger_dist: float = 0.3    # 전방·좌·우 섹터가 모두 이 거리 이내면 진입
    escape_exit_side_dist: float = 1.2  # 좌/우 섹터 중 하나가 이 거리 이상 열리면 AVOID 복귀
    escape_speed: float = 0.3
    escape_timeout: float = 8.0
    escape_back_bonus: float = 0.5      # 후방 반구 선호 가중 (m 단위 가산점)
    sector_half_width: float = np.radians(30.0)
    # tabu
    tabu_radius: float = 1.5
    tabu_penalty: float = 4.0           # rad 단위 비용 가산. π보다 커야 tabu 아닌 열린 방향이 항상 우선
    tabu_consider_dist: float = 6.0
    tabu_max: int = 20
    tabu_offset: float = 1.0            # 막다른 지점 = 로봇 위치에서 막힌 방향으로 이 거리만큼 앞
    dead_end_angle: float = 2.0         # 목표와 이 각도(rad) 이상 반대로 돌아서야 하면 막다른 곳으로 기록
    # 정체 감지 (GO_TO_GOAL/AVOID에서만)
    stall_time: float = 10.0
    stall_dist: float = 0.1
    # 진척 감시: 목표까지 거리가 progress_dist 이상 줄지 않은 채 progress_timeout이 지나면 FAILED
    # (같은 자리를 왕복하는 진동은 위치 정체 감지로 잡히지 않으므로 보완)
    progress_timeout: float = 40.0
    progress_dist: float = 0.3


@dataclass
class PlannerOutput:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    state: str = IDLE
    heading: float | None = None        # 로봇 기준 선택 진행 방향 (rad)
    inflated: np.ndarray | None = None  # 디버그: 팽창 히스토그램
    reason: str = ''


@dataclass
class _Stall:
    x: float = 0.0
    y: float = 0.0
    t: float = 0.0


class AvoidPlanner:
    """목표 1개에 대한 국소 회피 상태 머신. 웨이포인트 큐는 노드가 관리한다."""

    def __init__(self, cfg: PlannerConfig | None = None):
        self.cfg = cfg or PlannerConfig()
        self.grid = PolarGrid(self.cfg.num_bins)
        self.extent = body_extent(self.grid.centers, self.cfg.half_length, self.cfg.half_width)
        self.state = IDLE
        self.reason = ''
        self.goal: tuple[float, float] | None = None
        self.tabu: list[tuple[float, float]] = []
        self._prev_heading_world: float | None = None
        self._stall: _Stall | None = None
        self._escape_start = 0.0
        self._best: tuple[float, float] | None = None   # (최소 목표거리, 갱신 시각)

    # ------------------------------------------------------------------ 목표 관리
    def set_goal(self, x: float, y: float) -> None:
        """새 목표 설정. tabu는 이전 목표와 무관하므로 초기화한다."""
        self.goal = (float(x), float(y))
        self.tabu.clear()
        self._prev_heading_world = None
        self._stall = None
        self._best = None
        self._set_state(GO_TO_GOAL, 'new goal')

    def clear_goal(self, reason: str = 'cleared') -> None:
        self.goal = None
        self._stall = None
        self._set_state(IDLE, reason)

    def reset_stall(self) -> None:
        """센서 복구 등 외부 요인으로 정지했다 재개할 때 정체·진척 타이머 초기화."""
        self._stall = None
        self._best = None

    def _set_state(self, state: str, reason: str) -> None:
        self.state = state
        self.reason = reason

    # ------------------------------------------------------------------ 메인 스텝
    def step(self, hist: np.ndarray, x: float, y: float, yaw: float, now: float) -> PlannerOutput:
        """hist: 로봇 중심 기준 칸별 장애물 거리(팽창 전). 반환: 제한 적용 전 속도 명령과 상태."""
        cfg = self.cfg
        if self.state in TERMINAL_STATES or self.goal is None:
            return PlannerOutput(state=self.state, reason=self.reason)

        gx, gy = self.goal
        dist = float(np.hypot(gx - x, gy - y))
        if dist < cfg.goal_tolerance:
            self._set_state(ARRIVED, f'within {cfg.goal_tolerance:.2f} m of goal')
            return PlannerOutput(state=ARRIVED, reason=self.reason)
        if self._check_progress(dist, now):
            return PlannerOutput(state=FAILED, reason=self.reason)

        # 원본 기준 몸체 표면 여유 거리 (안전 섹터 판정용)
        raw_clear = hist - self.extent
        front = sector_min(raw_clear, self.grid, 0.0, cfg.sector_half_width)
        left = sector_min(raw_clear, self.grid, np.pi / 2.0, cfg.sector_half_width)
        right = sector_min(raw_clear, self.grid, -np.pi / 2.0, cfg.sector_half_width)

        if self.state == ESCAPE:
            if now - self._escape_start > cfg.escape_timeout:
                self._set_state(FAILED, 'escape timeout')
                return PlannerOutput(state=FAILED, reason=self.reason)
            if max(left, right) >= cfg.escape_exit_side_dist:
                self._set_state(AVOID, 'escape done: side opened')
                self._stall = None
            else:
                return self._escape_motion(raw_clear)
        elif (front < cfg.escape_trigger_dist and left < cfg.escape_trigger_dist
              and right < cfg.escape_trigger_dist):
            self._enter_escape(x, y, yaw, now)
            return self._escape_motion(raw_clear)

        return self._navigate(hist, x, y, yaw, now, dist)

    # ------------------------------------------------------------------ 일반 주행
    def _navigate(self, hist, x, y, yaw, now, dist) -> PlannerOutput:
        cfg = self.cfg
        gx, gy = self.goal
        goal_angle = float(wrap_angle(np.arctan2(gy - y, gx - x) - yaw))

        inflated = inflate_histogram(hist, self.grid, cfg.half_width + cfg.inflation_margin,
                                     cfg.max_range)
        clear = inflated - self.extent
        thr = max(cfg.stop_dist, min(cfg.lookahead_dist, dist))
        free = clear >= thr
        tabu_cost = self._tabu_cost(x, y, yaw)

        goal_bin = int(self.grid.index(goal_angle))
        margin = cfg.goal_free_margin_bins if self.state == AVOID else 0
        around = (goal_bin + np.arange(-margin, margin + 1)) % self.grid.num_bins
        if np.all(free[around]) and np.all(tabu_cost[around] == 0.0):
            heading, state = goal_angle, GO_TO_GOAL
        elif np.any(free):
            cost = np.abs(wrap_angle(self.grid.centers - goal_angle)) + tabu_cost
            if self._prev_heading_world is not None:
                cost += cfg.w_prev * np.abs(
                    wrap_angle(self.grid.centers + yaw - self._prev_heading_world))
            cost = np.where(free, cost, np.inf)
            heading, state = float(self.grid.centers[int(np.argmin(cost))]), AVOID
        else:
            # 열린 칸이 없으면 가장 여유 있는 쪽으로 제자리 회전
            heading, state = float(self.grid.centers[int(np.argmax(clear))]), AVOID

        if state != self.state:
            self._set_state(state, 'goal direction free' if state == GO_TO_GOAL
                            else 'goal direction blocked')
        self._prev_heading_world = float(wrap_angle(heading + yaw))
        if state == AVOID and abs(float(wrap_angle(heading - goal_angle))) > cfg.dead_end_angle:
            # U자 안쪽처럼 목표 반대로 돌아서야 하는 상황 → 목표 방향 앞쪽을 막다른 곳으로 기록
            self._add_tabu(x, y, goal_angle + yaw)

        if self._check_stall(x, y, now):
            return PlannerOutput(state=FAILED, reason=self.reason, inflated=inflated)

        # 속도: 회전은 비례 제어, 전진은 전방 여유·각도오차·목표 근접도로 감속
        wz = float(np.clip(cfg.k_yaw * heading, -cfg.wz_max, cfg.wz_max))
        front_clear = float(clear[int(self.grid.index(0.0))])
        span = max(cfg.safe_dist - cfg.stop_dist, 1e-3)
        clear_scale = float(np.clip((front_clear - cfg.stop_dist) / span, 0.0, 1.0))
        goal_scale = float(np.clip(dist / max(cfg.goal_slowdown_dist, 1e-3), 0.2, 1.0))
        if abs(heading) > cfg.rotate_in_place_angle or not np.any(free):
            vx = 0.0
        else:
            vx = cfg.v_max * np.cos(heading) * clear_scale * goal_scale
        return PlannerOutput(vx=float(vx), wz=wz, state=self.state, heading=heading,
                             inflated=inflated, reason=self.reason)

    def _tabu_cost(self, x: float, y: float, yaw: float) -> np.ndarray:
        """막다른 지점(반경 tabu_radius)을 향하는 방향 칸에 비용 가산."""
        cfg = self.cfg
        cost = np.zeros(self.grid.num_bins)
        for tx, ty in self.tabu:
            r = float(np.hypot(tx - x, ty - y))
            if r > cfg.tabu_consider_dist or r < 0.2:
                continue
            half = np.pi / 2.0 if r <= cfg.tabu_radius else float(np.arcsin(cfg.tabu_radius / r))
            ang = np.arctan2(ty - y, tx - x) - yaw
            mask = np.abs(wrap_angle(self.grid.centers - ang)) <= half
            cost[mask] += cfg.tabu_penalty
        return cost

    def _check_stall(self, x: float, y: float, now: float) -> bool:
        """GO_TO_GOAL/AVOID에서 stall_time 동안 stall_dist 미만 이동이면 FAILED."""
        cfg = self.cfg
        if self._stall is None or np.hypot(x - self._stall.x, y - self._stall.y) >= cfg.stall_dist:
            self._stall = _Stall(x, y, now)
            return False
        if now - self._stall.t > cfg.stall_time:
            self._set_state(FAILED, f'no progress for {cfg.stall_time:.0f} s')
            return True
        return False

    def _check_progress(self, dist: float, now: float) -> bool:
        cfg = self.cfg
        if self._best is None or dist < self._best[0] - cfg.progress_dist:
            self._best = (dist, now)
            return False
        if now - self._best[1] > cfg.progress_timeout:
            self._set_state(FAILED, f'no progress toward goal for {cfg.progress_timeout:.0f} s')
            return True
        return False

    # ------------------------------------------------------------------ ESCAPE
    def _add_tabu(self, x: float, y: float, blocked_dir_world: float) -> None:
        """막힌 방향으로 tabu_offset 앞 지점을 tabu에 추가 (기존 점과 가까우면 생략)."""
        cfg = self.cfg
        tx = x + cfg.tabu_offset * np.cos(blocked_dir_world)
        ty = y + cfg.tabu_offset * np.sin(blocked_dir_world)
        if any(np.hypot(tx - ax, ty - ay) < cfg.tabu_radius * 0.5 for ax, ay in self.tabu):
            return
        self.tabu.append((float(tx), float(ty)))
        if len(self.tabu) > cfg.tabu_max:
            self.tabu.pop(0)

    def _enter_escape(self, x: float, y: float, yaw: float, now: float) -> None:
        self._add_tabu(x, y, yaw)   # 전방이 막혀 진입하므로 로봇 전방을 막다른 곳으로 기록
        self._escape_start = now
        self._stall = None
        self._set_state(ESCAPE, 'front/left/right blocked')

    def _escape_motion(self, raw_clear: np.ndarray) -> PlannerOutput:
        """몸을 돌리지 않고 가장 열린 방향(후방 선호)으로 vx/vy 평행 이동."""
        cfg = self.cfg
        rear = np.abs(self.grid.centers) > np.pi / 2.0
        score = raw_clear + cfg.escape_back_bonus * rear
        score = np.where(raw_clear > cfg.stop_dist, score, -np.inf)
        if not np.isfinite(score.max()):
            return PlannerOutput(state=ESCAPE, reason='escape: no open direction')
        ang = float(self.grid.centers[int(np.argmax(score))])
        vx, vy = cfg.escape_speed * np.cos(ang), cfg.escape_speed * np.sin(ang)
        # 방향을 유지한 채 축별 한계 안으로 축소
        scale = 1.0
        if vx < cfg.vx_min:
            scale = min(scale, cfg.vx_min / vx)
        if vx > cfg.vx_max:
            scale = min(scale, cfg.vx_max / vx)
        if abs(vy) > cfg.vy_max:
            scale = min(scale, cfg.vy_max / abs(vy))
        return PlannerOutput(vx=float(vx * scale), vy=float(vy * scale), state=ESCAPE,
                             heading=ang, reason=self.reason)


@dataclass
class VelocityLimiter:
    """축별 가속도 제한 + 최종 속도 클램프. RL 보행 정책이 급격한 명령에 넘어지지 않게 한다."""

    ax: float = 0.6
    ay: float = 0.6
    aw: float = 1.5
    vx_min: float = -0.5
    vx_max: float = 0.8
    vy_max: float = 0.3
    wz_max: float = 0.8
    _last: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def reset(self) -> None:
        self._last = np.zeros(3)

    def __call__(self, vx: float, vy: float, wz: float, dt: float) -> tuple[float, float, float]:
        target = np.array([
            np.clip(vx, self.vx_min, self.vx_max),
            np.clip(vy, -self.vy_max, self.vy_max),
            np.clip(wz, -self.wz_max, self.wz_max),
        ])
        dt = max(float(dt), 0.0)
        step = np.array([self.ax, self.ay, self.aw]) * dt
        self._last = self._last + np.clip(target - self._last, -step, step)
        return float(self._last[0]), float(self._last[1]), float(self._last[2])
