"""PostFire 지형 높이·경사 조회와 출발점 추출 (MuJoCo 환경 공용, map 좌표 m).
postfire_world/terrain_height.npy · terrain_meta.json · spawn_points.json을 읽고, create_postfire_world.py의
_height_at·_slope_deg·_max_slope_in과 같은 식을 쓴다 (SPEC.md 6절 1·3·5항). scene.py·evaluate.py가 사용한다.
"""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

WORLD_DIR = Path(__file__).resolve().parents[1] / "postfire_world"


@lru_cache(maxsize=4)
def terrain(world_dir=WORLD_DIR):
    """(H[iy, ix], meta). H는 읽기 전용으로 쓴다."""
    world_dir = Path(world_dir)
    meta = json.loads((world_dir / "terrain_meta.json").read_text())
    H = np.load(world_dir / meta["file"]).astype(np.float64)
    if list(H.shape) != meta["shape"]:
        raise ValueError(f"terrain_height.npy 크기 {H.shape} ≠ meta {meta['shape']}")
    H.setflags(write=False)
    return H, meta


@lru_cache(maxsize=4)
def slope_grid(world_dir=WORLD_DIR):
    """격자점별 경사(도): arctan(|∇H|), 중앙 차분 (create_postfire_world._slope_deg)."""
    H, meta = terrain(world_dir)
    gy, gx = np.gradient(H, meta["resolution"])
    grid = np.degrees(np.arctan(np.hypot(gx, gy)))
    grid.setflags(write=False)
    return grid


def _cell(x, y, world_dir=WORLD_DIR):
    """가장 가까운 격자점 (ix, iy), 가장자리로 고정."""
    H, meta = terrain(world_dir)
    ny, nx = H.shape
    res = meta["resolution"]
    ix = min(max(int(round((x - meta["origin_x"]) / res)), 0), nx - 1)
    iy = min(max(int(round((y - meta["origin_y"]) / res)), 0), ny - 1)
    return ix, iy


def terrain_z(x, y, world_dir=WORLD_DIR):
    """지면 높이(m). 가장자리를 고정한 쌍선형 보간."""
    H, meta = terrain(world_dir)
    res = meta["resolution"]
    fx, fy = (x - meta["origin_x"]) / res, (y - meta["origin_y"]) / res
    nx, ny = H.shape[1] - 1, H.shape[0] - 1
    ix, iy = min(max(int(math.floor(fx)), 0), nx - 1), min(max(int(math.floor(fy)), 0), ny - 1)
    tx, ty = min(max(fx - ix, 0.0), 1.0), min(max(fy - iy, 0.0), 1.0)
    return float((H[iy, ix] * (1 - tx) + H[iy, ix + 1] * tx) * (1 - ty)
                 + (H[iy + 1, ix] * (1 - tx) + H[iy + 1, ix + 1] * tx) * ty)


def slope_deg(x, y, radius_m=0.5, world_dir=WORLD_DIR):
    """가장 가까운 격자점 중심 (2k+1)² 정사각 창의 최대 경사(도), k = ceil(radius / 해상도)."""
    grid = slope_grid(world_dir)
    _, meta = terrain(world_dir)
    ix, iy = _cell(x, y, world_dir)
    k = max(int(math.ceil(radius_m / meta["resolution"] - 1e-9)), 1)
    return float(grid[max(iy - k, 0):iy + k + 1, max(ix - k, 0):ix + k + 1].max())


@lru_cache(maxsize=4)
def spawn_points(world_dir=WORLD_DIR):
    """spawn_points.json의 점 목록 (x, y, z, max_slope_deg), 파일 순서 그대로."""
    data = json.loads((Path(world_dir) / "spawn_points.json").read_text())
    return tuple(dict(point) for point in data["points"])


def spawn_root_z(x, y, z=None, radius_m=0.6, clearance_m=0.55, world_dir=WORLD_DIR):
    """초기 몸통 높이: 가장 가까운 격자점 중심 반경 radius 원판의 최고 지면과 출발점 z 중 큰 값 + clearance (SPEC 6절 5항)."""
    H, meta = terrain(world_dir)
    ix, iy = _cell(x, y, world_dir)
    res = meta["resolution"]
    k = int(math.ceil(radius_m / res))
    dy, dx = np.mgrid[-k:k + 1, -k:k + 1]
    disk = (dx ** 2 + dy ** 2) * res * res <= radius_m ** 2
    yy = np.clip(iy + dy[disk], 0, H.shape[0] - 1)
    xx = np.clip(ix + dx[disk], 0, H.shape[1] - 1)
    top = float(H[yy, xx].max())
    return max(top, terrain_z(x, y, world_dir) if z is None else z) + clearance_m


def sample_spawn(rng, max_slope_deg, world_dir=WORLD_DIR):
    """저장된 최대 경사가 max_slope_deg 이하인 출발점 하나를 고른다 → (x, y, z_ground, yaw).
    rng는 random.Random (choice, uniform). yaw는 [−π, π) 균등. 고정 평가 배정은 evaluate.py가 따로 한다."""
    candidates = [p for p in spawn_points(world_dir) if p["max_slope_deg"] <= max_slope_deg]
    if not candidates:
        raise ValueError(f"경사 {max_slope_deg}° 이하 출발점 없음")
    point = rng.choice(candidates)
    return point["x"], point["y"], terrain_z(point["x"], point["y"], world_dir), rng.uniform(-math.pi, math.pi)
