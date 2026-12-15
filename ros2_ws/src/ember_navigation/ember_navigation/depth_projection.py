"""
Depth 이미지 → 3D 장애물 점 변환 모듈 (ROS 비의존, numpy 전용).
카메라 intrinsics(CameraInfo)와 장착 자세(xyz, rpy)로 픽셀을 base_link → odom 좌표로 투영하고 바닥·자기 몸체를 제거한다.
바닥 기준은 fixed(평지) | robot(odom z - base_height) | heightmap(isaac_sim terrain_height.npy, 경사 지형) 중 선택한다.
depth_avoid_nav_node, fake_sim_node, 단위 테스트에서 공용으로 사용한다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# camera_link(X 전방, Y 좌측, Z 상방) ← camera_optical_frame(Z 전방, X 우측, Y 하방) 고정 회전
R_LINK_FROM_OPTICAL = np.array([
    [0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
])


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """ROS 표준 고정축 RPY(= Rz·Ry·Rx) 회전 행렬."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def quaternion_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    """쿼터니언(x, y, z, w) → 3x3 회전 행렬."""
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ])


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """쿼터니언에서 yaw(rad)만 추출."""
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


@dataclass
class CameraModel:
    """카메라 1대의 투영 모델. 픽셀 광선은 한 번만 계산해 캐시한다."""

    name: str
    xyz: np.ndarray                  # base_link 기준 camera_link 위치 (m)
    rpy: np.ndarray                  # base_link 기준 camera_link 자세 (rad)
    stride: int = 4                  # 픽셀 다운샘플 간격
    depth_is_range: bool = False     # True: 광선 방향 유클리드 거리, False: 광축(Z) 거리(Isaac Sim 기본)
    _rays_base: np.ndarray | None = field(default=None, repr=False)
    _key: tuple | None = field(default=None, repr=False)

    @property
    def rotation_base_optical(self) -> np.ndarray:
        """base_link ← camera_optical_frame 회전."""
        return rpy_to_matrix(*self.rpy) @ R_LINK_FROM_OPTICAL

    def update_intrinsics(self, fx: float, fy: float, cx: float, cy: float,
                          width: int, height: int) -> None:
        """CameraInfo가 바뀌었을 때만 base_link 기준 픽셀 광선을 다시 계산한다."""
        key = (fx, fy, cx, cy, width, height, self.stride)
        if key == self._key:
            return
        u = np.arange(0, width, self.stride, dtype=np.float64)
        v = np.arange(0, height, self.stride, dtype=np.float64)
        uu, vv = np.meshgrid(u, v)
        # 광축 거리 1 m 기준 광선 (optical frame)
        rays = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
        if self.depth_is_range:
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        self._rays_base = rays @ self.rotation_base_optical.T
        self._key = key

    @property
    def ready(self) -> bool:
        return self._rays_base is not None

    @property
    def rays_base(self) -> np.ndarray | None:
        """base_link 기준 픽셀 광선 (N, 3). depth_is_range=False면 광축 거리 1 m 스케일."""
        return self._rays_base

    def project(self, depth: np.ndarray, min_depth: float, max_depth: float) -> np.ndarray:
        """Depth 이미지(m) → base_link 기준 3D 점 (N, 3). 유효하지 않은 픽셀은 버린다."""
        if self._rays_base is None:
            return np.empty((0, 3))
        d = np.asarray(depth, dtype=np.float64)[::self.stride, ::self.stride].reshape(-1)
        if d.size != self._rays_base.shape[0]:
            # CameraInfo와 이미지 해상도가 다르면 투영하지 않는다 (호출 측에서 경고)
            raise ValueError(
                f'[{self.name}] depth size {d.size} != ray count {self._rays_base.shape[0]}')
        valid = np.isfinite(d) & (d >= min_depth) & (d <= max_depth)
        return self._rays_base[valid] * d[valid, None] + self.xyz


def remove_self_points(points_base: np.ndarray, half_length: float, half_width: float,
                       margin: float) -> np.ndarray:
    """로봇 몸체(다리 포함) 직사각형 내부에 찍힌 점 제거 (base_link 기준)."""
    if points_base.size == 0:
        return points_base
    inside = (np.abs(points_base[:, 0]) <= half_length + margin) & \
             (np.abs(points_base[:, 1]) <= half_width + margin)
    return points_base[~inside]


def base_to_world(points_base: np.ndarray, rot_world_base: np.ndarray,
                  pos_world_base: np.ndarray) -> np.ndarray:
    """base_link 점 → odom(=map) 점. 로봇의 roll/pitch까지 반영해 지면 높이를 정확히 구한다."""
    if points_base.size == 0:
        return points_base
    return points_base @ rot_world_base.T + pos_world_base


def filter_obstacle_height(points_world: np.ndarray, ground_z,
                           min_height: float, max_height: float) -> np.ndarray:
    """지면 기준 높이 [min_height, max_height] 사이 점만 장애물로 남긴다 (바닥·하늘 제거).

    ground_z: 스칼라(평지) 또는 점마다의 지면 높이 배열 (N,) — 경사 지형은 ground_heights_for_points() 결과를 넣는다.
    """
    if points_world.size == 0:
        return points_world
    h = points_world[:, 2] - ground_z
    return points_world[(h >= min_height) & (h <= max_height)]


# ---------------------------------------------------------------- 지형 높이맵 (경사 지형 지면 기준)
GROUND_REFERENCES = ('fixed', 'robot', 'heightmap')
TERRAIN_REL_PATH = Path('isaac_sim') / 'postfire_world_refined' / 'terrain_height.npy'


class TerrainHeightMap:
    """map 좌표 격자 지형 높이 H[iy, ix] (x = origin_x + ix*res, y = origin_y + iy*res) 쌍선형 보간 조회.

    isaac_sim/create_postfire_world.py 가 만든 terrain_height.npy + terrain_meta.json 형식.
    """

    def __init__(self, heights: np.ndarray, origin_x: float, origin_y: float, resolution: float):
        h = np.asarray(heights, dtype=np.float64)
        if h.ndim != 2 or h.shape[0] < 2 or h.shape[1] < 2:
            raise ValueError(f'heightmap must be 2D (>=2x2), got shape {h.shape}')
        if resolution <= 0.0:
            raise ValueError(f'resolution must be > 0, got {resolution}')
        self.heights = h
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.resolution = float(resolution)

    @classmethod
    def load(cls, npy_path, meta_path=None) -> 'TerrainHeightMap':
        """npy + meta(json, 기본: 같은 폴더 terrain_meta.json) 로드."""
        npy_path = Path(npy_path)
        meta_path = Path(meta_path) if meta_path else npy_path.with_name('terrain_meta.json')
        meta = json.loads(meta_path.read_text())
        return cls(np.load(npy_path), meta['origin_x'], meta['origin_y'], meta['resolution'])

    def height_at(self, x, y) -> np.ndarray:
        """(x, y) 지면 높이 (m). 격자 범위 밖은 NaN."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        ny, nx = self.heights.shape
        fx = (x - self.origin_x) / self.resolution
        fy = (y - self.origin_y) / self.resolution
        inside = (fx >= 0.0) & (fx <= nx - 1) & (fy >= 0.0) & (fy <= ny - 1)
        ix = np.clip(np.floor(fx), 0, nx - 2).astype(np.int64)
        iy = np.clip(np.floor(fy), 0, ny - 2).astype(np.int64)
        tx = np.clip(fx - ix, 0.0, 1.0)
        ty = np.clip(fy - iy, 0.0, 1.0)
        h = self.heights
        z = (h[iy, ix] * (1 - tx) * (1 - ty) + h[iy, ix + 1] * tx * (1 - ty)
             + h[iy + 1, ix] * (1 - tx) * ty + h[iy + 1, ix + 1] * tx * ty)
        return np.where(inside, z, np.nan)


def ground_heights_for_points(points_world: np.ndarray, mode: str, fixed_ground_z: float,
                              robot_ground_z: float,
                              terrain: 'TerrainHeightMap | None' = None) -> np.ndarray:
    """점마다의 지면 높이 (N,).

    fixed    : 고정 ground_z (1차 평지·fake_sim)
    robot    : 로봇 발밑 지면 = odom z - base_height (경사 변화 구간은 부정확)
    heightmap: 지형 높이맵 조회, 맵 밖·높이맵 없음은 robot 으로 대체
    """
    n = points_world.shape[0]
    if mode == 'fixed':
        return np.full(n, float(fixed_ground_z))
    if mode == 'heightmap' and terrain is not None and n > 0:
        z = terrain.height_at(points_world[:, 0], points_world[:, 1])
        return np.where(np.isfinite(z), z, float(robot_ground_z))
    return np.full(n, float(robot_ground_z))


def find_terrain_file(start=None) -> 'Path | None':
    """저장소의 isaac_sim/postfire_world_refined/terrain_height.npy 탐색.

    start(기본: 이 파일)부터 상위 폴더를 거슬러 올라가며 찾고(ros2_ws 가 저장소 안이면 install 경로에서도 찾음),
    없으면 ~/Fire_Digger 를 확인한다.
    """
    here = Path(start) if start else Path(__file__).resolve()
    for parent in [here, *here.parents]:
        cand = parent / TERRAIN_REL_PATH
        if cand.is_file():
            return cand
    cand = Path.home() / 'Fire_Digger' / TERRAIN_REL_PATH
    return cand if cand.is_file() else None


def voxel_downsample_xy(xy: np.ndarray, voxel: float) -> np.ndarray:
    """2D 격자 중복 제거 (메모리 점 개수 제한용)."""
    if xy.shape[0] == 0 or voxel <= 0.0:
        return xy
    keys = np.floor(xy / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return xy[np.sort(idx)]
