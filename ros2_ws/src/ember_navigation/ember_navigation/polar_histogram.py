"""
360° 극좌표 장애물 히스토그램 모듈 (ROS 비의존, numpy 전용).
장애물 점 → 칸별 대표 거리(하위 분위수), 로봇 폭만큼 각도 팽창, 몸체 표면 기준 여유 거리, 단기 장애물 기억을 담당한다.
avoid_planner.py가 결과를 사용하며, depth_avoid_nav_node가 /avoid/polar(LaserScan)로 발행한다.
"""
from __future__ import annotations

from collections import deque

import numpy as np


def wrap_angle(a):
    """각도를 [-π, π)로 정규화 (스칼라/배열 모두 지원)."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


class PolarGrid:
    """칸 i는 [-π + i·Δ, -π + (i+1)·Δ) 구간, 중심각은 -π + (i+0.5)·Δ."""

    def __init__(self, num_bins: int = 72):
        self.num_bins = int(num_bins)
        self.increment = 2.0 * np.pi / self.num_bins
        self.centers = -np.pi + (np.arange(self.num_bins) + 0.5) * self.increment

    def index(self, angle):
        """각도(rad) → 칸 번호."""
        a = wrap_angle(angle)
        return (np.floor((a + np.pi) / self.increment).astype(np.int64)) % self.num_bins


def build_histogram(xy: np.ndarray, grid: PolarGrid, max_range: float,
                    percentile: float = 0.05, min_points: int = 2) -> np.ndarray:
    """로봇 중심 기준 장애물 점(N, 2) → 칸별 대표 거리.

    노이즈 대비로 칸 안 거리들의 하위 `percentile` 분위수를 대표값으로 쓰고,
    점이 `min_points`개 미만이거나 관측이 없는 칸은 max_range로 둔다.
    """
    hist = np.full(grid.num_bins, max_range, dtype=np.float64)
    if xy.shape[0] == 0:
        return hist
    r = np.hypot(xy[:, 0], xy[:, 1])
    keep = r < max_range
    if not np.any(keep):
        return hist
    r = r[keep]
    bins = grid.index(np.arctan2(xy[keep, 1], xy[keep, 0]))

    # (칸, 거리) 순으로 정렬한 뒤 칸마다 분위수 위치의 원소를 한 번에 뽑는다
    order = np.lexsort((r, bins))
    r_sorted, b_sorted = r[order], bins[order]
    counts = np.bincount(b_sorted, minlength=grid.num_bins)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    occupied = counts >= max(1, min_points)
    pick = starts + np.floor(percentile * np.maximum(counts - 1, 0)).astype(np.int64)
    hist[occupied] = np.minimum(r_sorted[pick[occupied]], max_range)
    return hist


def inflate_histogram(hist: np.ndarray, grid: PolarGrid, radius: float,
                      max_range: float) -> np.ndarray:
    """거리 d인 칸을 중심으로 ±asin(min(1, radius/d)) 범위를 같은 거리로 채운다 (칸별 최소값 유지)."""
    out = hist.copy()
    observed = hist < max_range
    if radius <= 0.0 or not np.any(observed):
        return out
    d = np.maximum(hist, 1e-6)
    half = np.arcsin(np.minimum(1.0, radius / d))
    # 칸 중심 간 각도차가 half 이내인 칸까지 채움
    k = np.where(observed, np.floor(half / grid.increment + 0.5).astype(np.int64), -1)
    for off in range(1, int(k.max()) + 1):
        src = np.where(k >= off, hist, np.inf)
        out = np.minimum(out, np.roll(src, off))
        out = np.minimum(out, np.roll(src, -off))
    return out


def body_extent(angles, half_length: float, half_width: float) -> np.ndarray:
    """로봇 중심에서 θ 방향으로 직사각형 몸체 표면까지의 거리."""
    c = np.abs(np.cos(angles))
    s = np.abs(np.sin(angles))
    with np.errstate(divide='ignore'):
        ex = np.where(c > 1e-9, half_length / c, np.inf)
        ey = np.where(s > 1e-9, half_width / s, np.inf)
    return np.minimum(ex, ey)


def sector_min(values: np.ndarray, grid: PolarGrid, center: float, half_width: float) -> float:
    """center ± half_width 각도 구간에 속한 칸들의 최소값."""
    diff = np.abs(wrap_angle(grid.centers - center))
    mask = diff <= half_width + 1e-9
    return float(values[mask].min()) if np.any(mask) else float('inf')


class ObstacleMemory:
    """odom 좌표로 장애물 점을 `duration`초 동안 기억해 카메라 사각지대를 보완한다."""

    def __init__(self, duration: float):
        self.duration = float(duration)
        self._frames: dict[str, deque] = {}

    def add(self, source: str, stamp: float, xy_world: np.ndarray) -> None:
        self._frames.setdefault(source, deque()).append((stamp, xy_world))

    def prune(self, now: float) -> None:
        for q in self._frames.values():
            while q and now - q[0][0] > self.duration:
                q.popleft()

    def clear(self) -> None:
        self._frames.clear()

    def points(self, now: float) -> np.ndarray:
        """유효 기간 내 모든 점 (N, 2), odom 좌표."""
        self.prune(now)
        chunks = [xy for q in self._frames.values() for _, xy in q if xy.shape[0]]
        return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 2))


def world_to_robot(xy_world: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    """odom 좌표 점 → 로봇 yaw 정렬 좌표(로봇 중심, X 전방)."""
    if xy_world.shape[0] == 0:
        return xy_world
    c, s = np.cos(yaw), np.sin(yaw)
    dx = xy_world[:, 0] - x
    dy = xy_world[:, 1] - y
    return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)
