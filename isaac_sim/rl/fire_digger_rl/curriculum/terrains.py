"""커리큘럼 단계별 지형 생성기 설정 (평지 → 정확한 각도의 경사 → 혼합 지형). 장애물 없음.
Isaac Lab 기본 pyramid_sloped_terrain 은 높이 = H·x·y 곱셈형 곡면이라 위치마다 경사가 달라
"5°/10°/15°" 같은 정확한 각도 학습이 안 되므로, 네 면의 경사가 일정한 평면 피라미드를 직접 만든다.
연동: env_cfg.py (TerrainImporterCfg.terrain_generator), curriculum_train.py (레벨 → 경사각 표기).
"""

from __future__ import annotations

import math

import numpy as np

from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.height_field.hf_terrains_cfg import (
    HfRandomUniformTerrainCfg,
    HfTerrainBaseCfg,
    HfWaveTerrainCfg,
)
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.terrains.trimesh.mesh_terrains_cfg import MeshPlaneTerrainCfg
from isaaclab.utils import configclass

SLOPE_MAX_DEG = 25.0
CURRICULUM_ROWS = 10  # 레벨 k ≈ [2.5k, 2.5(k+1)]° 경사
TILE_SIZE_M = 8.0


@height_field_to_mesh
def planar_pyramid_terrain(difficulty: float, cfg: "PlanarPyramidSlopeCfg") -> np.ndarray:
    """네 면 모두 동일한 경사각(θ)을 갖는 평면 피라미드(+선택적 잔요철). 가장자리 높이 0으로 타일 간 연속."""
    lo, hi = cfg.slope_deg_range
    slope_deg = lo + difficulty * (hi - lo)
    tan_t = math.tan(math.radians(slope_deg))
    hs = cfg.horizontal_scale
    w = int(cfg.size[0] / hs)
    l = int(cfg.size[1] / hs)
    x = (np.arange(w) + 0.5) * hs
    y = (np.arange(l) + 0.5) * hs
    dx = cfg.size[0] / 2.0 - np.abs(x - cfg.size[0] / 2.0)  # 가장자리까지 거리 (m)
    dy = cfg.size[1] / 2.0 - np.abs(y - cfg.size[1] / 2.0)
    d = np.minimum(dx[:, None], dy[None, :])
    run = min(cfg.size) / 2.0 - cfg.platform_width / 2.0
    h = tan_t * np.clip(d, 0.0, run)
    if cfg.inverted:
        h = -h
    if cfg.noise_amp_m > 0.0:
        # 거친 격자 난수 → 쌍선형 보간 (자갈·흙더미 수준 잔요철, 장애물 아님)
        cell = max(cfg.noise_cell_m, hs)
        gw, gl = int(cfg.size[0] / cell) + 2, int(cfg.size[1] / cell) + 2
        coarse = np.random.uniform(-cfg.noise_amp_m, cfg.noise_amp_m, (gw, gl))
        fx = x / cell
        fy = y / cell
        ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = (fx - ix)[:, None], (fy - iy)[None, :]
        c00 = coarse[ix][:, iy]
        c10 = coarse[ix + 1][:, iy]
        c01 = coarse[ix][:, iy + 1]
        c11 = coarse[ix + 1][:, iy + 1]
        noise = (1 - tx) * (1 - ty) * c00 + tx * (1 - ty) * c10 + (1 - tx) * ty * c01 + tx * ty * c11
        # 가장자리 0.3 m는 잡음을 줄여 타일 경계 단차 방지
        fade = np.clip(d / 0.3, 0.0, 1.0)
        h = h + noise * fade
    return np.rint(h / cfg.vertical_scale).astype(np.int16)


@configclass
class PlanarPyramidSlopeCfg(HfTerrainBaseCfg):
    """평면 피라미드 경사 지형. difficulty 0→1 이 slope_deg_range 에 선형 대응."""

    function = planar_pyramid_terrain
    slope_deg_range: tuple[float, float] = (0.0, SLOPE_MAX_DEG)
    platform_width: float = 2.0
    inverted: bool = False
    noise_amp_m: float = 0.0
    noise_cell_m: float = 0.3


def level_to_slope_deg(level: float, rows: int = CURRICULUM_ROWS, max_deg: float = SLOPE_MAX_DEG) -> float:
    """커리큘럼 레벨(0..rows-1)의 대표(중앙) 경사각."""
    return (float(level) + 0.5) / rows * max_deg


_COMMON = dict(
    size=(TILE_SIZE_M, TILE_SIZE_M),
    border_width=20.0,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
)

FLAT_TERRAIN_CFG = TerrainGeneratorCfg(
    num_rows=5,
    num_cols=10,
    curriculum=False,
    sub_terrains={"flat": MeshPlaneTerrainCfg(proportion=1.0)},
    **_COMMON,
)

SLOPE_TERRAIN_CFG = TerrainGeneratorCfg(
    num_rows=CURRICULUM_ROWS,
    num_cols=20,
    curriculum=True,
    sub_terrains={
        # 볼록(가운데 정상): 오르막으로 나가며 내리막
        "pyramid_up": PlanarPyramidSlopeCfg(proportion=0.5, slope_deg_range=(0.0, SLOPE_MAX_DEG)),
        # 오목(가운데 바닥): 나가면서 오르막
        "pyramid_down": PlanarPyramidSlopeCfg(proportion=0.5, slope_deg_range=(0.0, SLOPE_MAX_DEG), inverted=True),
    },
    **_COMMON,
)

MIXED_TERRAIN_CFG = TerrainGeneratorCfg(
    num_rows=CURRICULUM_ROWS,
    num_cols=20,
    curriculum=True,
    sub_terrains={
        "slope_rough_up": PlanarPyramidSlopeCfg(proportion=0.25, noise_amp_m=0.03),
        "slope_rough_down": PlanarPyramidSlopeCfg(proportion=0.20, noise_amp_m=0.03, inverted=True),
        "slope_clean": PlanarPyramidSlopeCfg(proportion=0.10),
        # 굴곡 언덕: 진폭 0.05→0.40 m, 파장 4 m (최대 경사 ≈ 24°)
        "hills": HfWaveTerrainCfg(proportion=0.25, amplitude_range=(0.05, 0.40), num_waves=2, border_width=0.25),
        # 잔요철 1~6 cm (레벨 무관)
        "rough": HfRandomUniformTerrainCfg(
            proportion=0.20, noise_range=(0.01, 0.06), noise_step=0.01, downsampled_scale=0.2, border_width=0.25
        ),
    },
    **_COMMON,
)
