"""2차 경로 계획 순수 알고리즘 모듈 (TSP 최단 경로 최적화 · ㄹ자 Boustrophedon 커버리지).
역할: World(m) 좌표 기준 Nearest Neighbor + 2-opt TSP 경로 정렬과
      기탐색 구역(visited_points) 제외 옵션을 지원하는 ㄹ자 커버리지 경로를 생성한다.
연동: web/backend/main.py (POST /api/path/optimize-tsp, POST /api/path/generate-coverage).
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _route_distance(
    start: Optional[tuple[float, float]],
    ordered: Sequence[tuple[float, float]],
    return_to_start: bool = False,
) -> float:
    if not ordered:
        return 0.0
    total = 0.0
    if start is not None:
        total += _dist(start, ordered[0])
    for i in range(len(ordered) - 1):
        total += _dist(ordered[i], ordered[i + 1])
    if return_to_start and start is not None:
        total += _dist(ordered[-1], start)
    return round(total, 2)


def optimize_tsp(
    start: tuple[float, float],
    points: Sequence[tuple[float, float]],
    return_to_start: bool = False,
) -> tuple[list[dict[str, Optional[float]]], float]:
    """Nearest Neighbor + 2-opt로 다중 지점 최단 순회 경로를 계산한다."""
    if not points:
        return [], 0.0

    # 1) Nearest Neighbor 초기 경로
    remaining = list(range(len(points)))
    order: list[int] = []
    cur = start
    while remaining:
        best_idx = min(remaining, key=lambda idx: _dist(cur, points[idx]))
        order.append(best_idx)
        remaining.remove(best_idx)
        cur = points[best_idx]

    # 2) 2-opt 국소 최적화 (start는 고정, points 순서만 개선)
    n = len(order)
    if n >= 3:
        improved = True
        max_iters = 200
        it = 0
        while improved and it < max_iters:
            improved = False
            it += 1
            for i in range(n - 1):
                prev_pt = start if i == 0 else points[order[i - 1]]
                for j in range(i + 1, n):
                    next_pt = (
                        start
                        if (j == n - 1 and return_to_start)
                        else (points[order[j + 1]] if j + 1 < n else None)
                    )
                    cur_cost = _dist(prev_pt, points[order[i]])
                    new_cost = _dist(prev_pt, points[order[j]])
                    if next_pt is not None:
                        cur_cost += _dist(points[order[j]], next_pt)
                        new_cost += _dist(points[order[i]], next_pt)
                    if new_cost + 1e-9 < cur_cost:
                        order[i : j + 1] = reversed(order[i : j + 1])
                        improved = True

    ordered_pts = [points[idx] for idx in order]
    waypoints = [{"x": round(p[0], 3), "y": round(p[1], 3), "yaw": None} for p in ordered_pts]
    if return_to_start:
        waypoints.append({"x": round(start[0], 3), "y": round(start[1], 3), "yaw": None})
    total_dist = _route_distance(start, ordered_pts, return_to_start=return_to_start)
    return waypoints, total_dist


def _is_visited(
    x: float,
    y: float,
    visited: Sequence[tuple[float, float]],
    radius_sq: float,
) -> bool:
    for vx, vy in visited:
        dx = x - vx
        dy = y - vy
        if dx * dx + dy * dy <= radius_sq:
            return True
    return False


MAX_COVERAGE_LANES = 200
MAX_COVERAGE_SPAN_M = 1000.0
MAX_LANE_SAMPLES = 2000


def _filter_lane_segments(
    y: float,
    x_start: float,
    x_end: float,
    visited: Sequence[tuple[float, float]],
    radius_m: float,
    sample_step_m: float,
) -> list[tuple[float, float]]:
    """단일 수평 레인(x_start -> x_end)에서 기탐색 구간을 제외한 미탐색 세그먼트 끝점들을 반환."""
    if not visited or radius_m <= 0.0:
        if abs(x_end - x_start) < 1e-6:
            return [(x_start, y)]
        return [(x_start, y), (x_end, y)]

    radius_sq = radius_m * radius_m
    length = abs(x_end - x_start)
    n_samples = min(MAX_LANE_SAMPLES, max(2, int(math.ceil(length / max(0.1, sample_step_m))) + 1))
    xs = [x_start + (x_end - x_start) * (k / (n_samples - 1)) for k in range(n_samples)]

    out_pts: list[tuple[float, float]] = []
    seg_start: Optional[float] = None
    seg_end: Optional[float] = None
    for x in xs:
        if not _is_visited(x, y, visited, radius_sq):
            if seg_start is None:
                seg_start = x
            seg_end = x
        else:
            if seg_start is not None and seg_end is not None:
                out_pts.append((seg_start, y))
                if abs(seg_end - seg_start) > 1e-3:
                    out_pts.append((seg_end, y))
                seg_start = None
                seg_end = None
    if seg_start is not None and seg_end is not None:
        out_pts.append((seg_start, y))
        if abs(seg_end - seg_start) > 1e-3:
            out_pts.append((seg_end, y))
    return out_pts


def generate_boustrophedon_coverage(
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
    lane_spacing_m: float = 2.0,
    start: Optional[tuple[float, float]] = None,
    visited_points: Optional[Iterable[tuple[float, float]]] = None,
    visited_radius_m: Optional[float] = None,
) -> tuple[list[dict[str, Optional[float]]], float]:
    """사각형 영역에 대한 ㄹ자(Boustrophedon) 커버리지 경로를 생성한다.

    visited_points가 주어지면 이미 탐색된 반경(visited_radius_m)과 겹치는 구간을 제외한다.
    """
    x0, x1 = (min_x, max_x) if min_x <= max_x else (max_x, min_x)
    y0, y1 = (min_y, max_y) if min_y <= max_y else (max_y, min_y)
    spacing = max(0.2, float(lane_spacing_m))

    span_x = x1 - x0
    span_y = y1 - y0
    if not (math.isfinite(span_x) and math.isfinite(span_y)) or span_x > MAX_COVERAGE_SPAN_M or span_y > MAX_COVERAGE_SPAN_M:
        raise ValueError(f"Coverage area span exceeds limit ({MAX_COVERAGE_SPAN_M}m)")

    # 부동소수점 반올림으로 좌표가 증가하지 않는 거대 좌표 입력 차단
    if span_y > 0.0 and (y0 + spacing) == y0:
        raise ValueError("Coordinate magnitude too large for lane_spacing_m precision")

    est_lanes = int(math.floor(span_y / spacing)) + 1
    if est_lanes > MAX_COVERAGE_LANES:
        raise ValueError(f"Too many coverage lanes ({est_lanes} > {MAX_COVERAGE_LANES}); increase lane_spacing_m")

    # 정수 인덱스 기반 레인 y 좌표 생성 (무한 루프 원천 차단)
    ys: list[float] = [min(y0 + i * spacing, y1) for i in range(est_lanes)]
    if not ys:
        ys = [y0]
    elif abs(ys[-1] - y1) > 0.15 * spacing:
        ys.append(y1)

    # start 위치와 가장 가까운 코너에서 시작하도록 진행 방향 결정
    left_to_right = True
    if start is not None:
        if abs(start[1] - y1) < abs(start[1] - y0):
            ys.reverse()
        if abs(start[0] - x1) < abs(start[0] - x0):
            left_to_right = False

    visited_list = list(visited_points) if visited_points else []
    radius = float(visited_radius_m) if visited_radius_m is not None else max(0.5, spacing * 0.55)
    sample_step = min(0.5, spacing * 0.5)

    pts: list[tuple[float, float]] = []
    for lane_idx, y in enumerate(ys):
        go_right = left_to_right if (lane_idx % 2 == 0) else (not left_to_right)
        xs_start, xs_end = (x0, x1) if go_right else (x1, x0)
        lane_pts = _filter_lane_segments(y, xs_start, xs_end, visited_list, radius, sample_step)
        for pt in lane_pts:
            if not pts or _dist(pts[-1], pt) > 1e-3:
                pts.append(pt)

    waypoints = [{"x": round(p[0], 3), "y": round(p[1], 3), "yaw": None} for p in pts]
    total_dist = _route_distance(start, pts, return_to_start=False)
    return waypoints, total_dist
