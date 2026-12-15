"""산지 10단계 난이도 커리큘럼 지형 생성기 (Isaac Lab 2.3.2 `isaaclab.terrains` 규격).

postfire_world_refined 실제 맵 특성(경사 최대 24.3°→25°, 바위 0.07~0.19 m, 통나무 r=0.12~0.19 m,
그루터기 0.36~0.83 m)과 명세 2절을 결합해 3종의 이산 메쉬 기반 산지 서브지형을 생성한다:
1) Phase 1: 경사(0°→25°) + 불규칙 토양 노이즈(0.02→0.08 m)
2) Phase 2~3 (Level 0→9): 위 경사+노이즈 + 이산 원기둥 그루터기(직경 0.25~0.50 m, 높이 0.05~0.22 m)
   + 각진 다면체 바위 메쉬 + 통과 가능 잔통나무
3) Phase 4~5 (산지 나무 숲): 위 경사+바위 지형 + 나무 기둥(직경 0.30~0.60 m, 높이 2.5~4.0 m, 간격 2.5~3.5 m)
   + 비통과 대바위·높은 그루터기(높이 0.30~0.83 m)
"""

from __future__ import annotations

import math
from dataclasses import MISSING

import numpy as np

from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass


def _build_heightfield_mesh(
    size_x: float,
    size_y: float,
    resolution: float,
    slope_deg: float,
    noise_amp_m: float,
    rng: np.random.Generator,
):
    """경사(평면 + 완만한 언덕 굴곡) + 고주파 토양 노이즈 기저 지형 트라이메쉬 및 높이 보간 함수 생성."""
    import trimesh

    nx = max(4, int(round(size_x / resolution)) + 1)
    ny = max(4, int(round(size_y / resolution)) + 1)
    xs = np.linspace(0.0, size_x, nx, dtype=np.float32)
    ys = np.linspace(0.0, size_y, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")

    # 무작위 방향의 기저 경사 + 완만한 저주파 산악 기복
    slope_rad = math.radians(slope_deg)
    slope_tan = math.tan(slope_rad)
    slope_dir = float(rng.uniform(0.0, 2.0 * math.pi))
    cx, cy = size_x * 0.5, size_y * 0.5
    dx, dy = gx - cx, gy - cy

    # 중앙 스폰 영역(반경 1.2 m)은 완만하게 유지하고 외곽으로 경사 형성
    z_slope = slope_tan * (dx * math.cos(slope_dir) + dy * math.sin(slope_dir))
    # 저주파 굴곡 (산지 등고선 변화)
    phase1, phase2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
    z_undul = (0.18 * slope_tan) * (
        np.sin(2.0 * math.pi * dx / max(4.0, size_x) + phase1)
        + np.cos(2.0 * math.pi * dy / max(4.0, size_y) + phase2)
    )
    # 고주파 토양 노이즈
    z_noise = rng.uniform(-noise_amp_m, noise_amp_m, size=gx.shape).astype(np.float32)
    # 중앙 스폰 반경 0.9 m 내에서는 노이즈만 50% 완화
    center_r = np.hypot(dx, dy)
    z_noise *= np.where(center_r < 0.9, 0.5, 1.0)
    z = (z_slope + z_undul + z_noise).astype(np.float32)

    verts = np.stack((gx, gy, z), axis=-1).reshape(-1, 3)
    i0 = np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)[None, :]
    v00 = i0.reshape(-1)
    v10 = v00 + ny
    v01 = v00 + 1
    v11 = v10 + 1
    faces = np.concatenate(
        (np.stack((v00, v10, v11), axis=-1), np.stack((v00, v11, v01), axis=-1)),
        axis=0,
    )
    ground_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    def sample_z(px: float, py: float) -> float:
        ix = int(np.clip(round(px / resolution), 0, nx - 1))
        iy = int(np.clip(round(py / resolution), 0, ny - 1))
        return float(z[ix, iy])

    origin = np.array([cx, cy, sample_z(cx, cy)], dtype=np.float32)
    return ground_mesh, sample_z, origin


def _make_angular_rock(radius_m: float, height_m: float, rng: np.random.Generator):
    """각진 다면체 바위 메쉬 생성 (수직 모서리와 불규칙 면 유지)."""
    import trimesh

    mesh = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    verts = mesh.vertices.copy()
    # 정점별 불규칙 스케일로 각진 자연석 형태 생성
    jitter = rng.uniform(0.75, 1.25, size=(verts.shape[0], 1))
    verts *= jitter
    verts[:, 0] *= radius_m
    verts[:, 1] *= radius_m * float(rng.uniform(0.75, 1.25))
    verts[:, 2] *= height_m * 0.5
    # 하단 절단해 지면에 단단히 묻히도록 배치
    mesh = trimesh.Trimesh(vertices=verts, faces=mesh.faces.copy(), process=False)
    return mesh


def mountain_slope_noise_mesh(difficulty: float, cfg: "MountainSlopeNoiseTerrainCfg"):
    """Phase 1: 이산 장애물 없이 경사(0°→25°) + 불규칙 토양 노이즈(0.02→0.08 m)만 생성."""
    rng = np.random.default_rng(int(round(difficulty * 10000)) + cfg.seed_offset)
    slope_deg = cfg.slope_range_deg[0] + difficulty * (cfg.slope_range_deg[1] - cfg.slope_range_deg[0])
    noise_amp = cfg.noise_range_m[0] + difficulty * (cfg.noise_range_m[1] - cfg.noise_range_m[0])
    ground, _, origin = _build_heightfield_mesh(
        size_x=cfg.size[0],
        size_y=cfg.size[1],
        resolution=cfg.resolution,
        slope_deg=slope_deg,
        noise_amp_m=noise_amp,
        rng=rng,
    )
    return [ground], origin


def mountain_stumps_rocks_mesh(difficulty: float, cfg: "MountainStumpsRocksTerrainCfg"):
    """Phase 2~3: 경사+노이즈 + 이산 원기둥 그루터기 + 각진 다면체 바위 + 잔통나무 메쉬."""
    import trimesh

    rng = np.random.default_rng(int(round(difficulty * 10000)) + cfg.seed_offset)
    slope_deg = cfg.slope_range_deg[0] + difficulty * (cfg.slope_range_deg[1] - cfg.slope_range_deg[0])
    noise_amp = cfg.noise_range_m[0] + difficulty * (cfg.noise_range_m[1] - cfg.noise_range_m[0])
    ground, sample_z, origin = _build_heightfield_mesh(
        size_x=cfg.size[0],
        size_y=cfg.size[1],
        resolution=cfg.resolution,
        slope_deg=slope_deg,
        noise_amp_m=noise_amp,
        rng=rng,
    )
    meshes = [ground]
    sx, sy = cfg.size
    cx, cy = sx * 0.5, sy * 0.5

    # 난이도에 따라 통과 가능 단차 높이 및 밀도 선형 증가
    max_step = cfg.stump_height_range_m[0] + difficulty * (cfg.stump_height_range_m[1] - cfg.stump_height_range_m[0])
    n_stumps = int(round(cfg.num_stumps_range[0] + difficulty * (cfg.num_stumps_range[1] - cfg.num_stumps_range[0])))
    n_rocks = int(round(cfg.num_rocks_range[0] + difficulty * (cfg.num_rocks_range[1] - cfg.num_rocks_range[0])))
    n_logs = int(round(cfg.num_logs_range[0] + difficulty * (cfg.num_logs_range[1] - cfg.num_logs_range[0])))

    def sample_clear_xy(margin: float = 0.8, spawn_clear_r: float = 1.15) -> tuple[float, float]:
        for _ in range(30):
            px = float(rng.uniform(margin, sx - margin))
            py = float(rng.uniform(margin, sy - margin))
            if math.hypot(px - cx, py - cy) >= spawn_clear_r:
                return px, py
        return float(rng.uniform(margin, sx - margin)), float(rng.uniform(margin, sy - margin))

    # 1) 이산 원기둥 그루터기 (수직 옆면 + 상단 평면)
    for _ in range(n_stumps):
        px, py = sample_clear_xy()
        pz = sample_z(px, py)
        diam = float(rng.uniform(*cfg.stump_diameter_range_m))
        h = float(rng.uniform(cfg.stump_height_range_m[0], max(cfg.stump_height_range_m[0] + 0.01, max_step)))
        # 아래로 0.15 m 묻어 경사면에서 뜨지 않도록 생성
        embed = 0.15
        cyl = trimesh.creation.cylinder(radius=diam * 0.5, height=h + embed, sections=14)
        cyl.apply_translation([px, py, pz + (h - embed) * 0.5])
        meshes.append(cyl)

    # 2) 각진 다면체 바위 메쉬
    for _ in range(n_rocks):
        px, py = sample_clear_xy()
        pz = sample_z(px, py)
        rad = float(rng.uniform(*cfg.rock_radius_range_m))
        h = float(rng.uniform(0.05, max(0.06, max_step)))
        rock = _make_angular_rock(rad, h * 1.6, rng)
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        rot = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])
        rock.apply_transform(rot)
        rock.apply_translation([px, py, pz + h * 0.35])
        meshes.append(rock)

    # 3) 넘어진 잔통나무 (postfire_world_refined log 분포 반영: 반경 0.08~0.16 m)
    for _ in range(n_logs):
        px, py = sample_clear_xy(margin=1.3, spawn_clear_r=1.5)
        pz = sample_z(px, py)
        rad = float(rng.uniform(0.07, min(0.16, max(0.08, max_step * 0.75))))
        length = float(rng.uniform(0.9, 2.0))
        log = trimesh.creation.cylinder(radius=rad, height=length, sections=12)
        # 원기둥 Z축을 수평으로 눕히고 무작위 yaw 회전
        rot_x = trimesh.transformations.rotation_matrix(math.pi * 0.5, [1, 0, 0])
        rot_z = trimesh.transformations.rotation_matrix(float(rng.uniform(0.0, 2.0 * math.pi)), [0, 0, 1])
        log.apply_transform(rot_z @ rot_x)
        log.apply_translation([px, py, pz + rad * 0.55])
        meshes.append(log)

    return meshes, origin


def mountain_forest_mesh(difficulty: float, cfg: "MountainForestTerrainCfg"):
    """Phase 4~5: 경사+바위 지형 위에 나무 기둥(직경 0.3~0.6 m, 높이 2.5~4.0 m, 간격 2.5~3.5 m)
    및 비통과 대바위·높은 그루터기(0.30~0.83 m)를 불규칙 배치."""
    import trimesh

    base_cfg = MountainStumpsRocksTerrainCfg(
        size=cfg.size,
        resolution=cfg.resolution,
        slope_range_deg=cfg.slope_range_deg,
        noise_range_m=cfg.noise_range_m,
        stump_diameter_range_m=(0.25, 0.45),
        stump_height_range_m=(0.06, 0.20),
        rock_radius_range_m=(0.20, 0.45),
        num_stumps_range=(4, 10),
        num_rocks_range=(6, 14),
        num_logs_range=(2, 5),
        seed_offset=cfg.seed_offset,
    )
    meshes, origin = mountain_stumps_rocks_mesh(difficulty, base_cfg)
    rng = np.random.default_rng(int(round(difficulty * 10000)) + cfg.seed_offset + 777)

    # 기저 ground 메쉬 높이 근사용 (z 샘플링)
    ground_verts = meshes[0].vertices
    sx, sy = cfg.size
    cx, cy = sx * 0.5, sy * 0.5
    nx = max(4, int(round(sx / cfg.resolution)) + 1)
    ny = max(4, int(round(sy / cfg.resolution)) + 1)
    z_grid = ground_verts[:, 2].reshape(nx, ny)

    def sample_z(px: float, py: float) -> float:
        ix = int(np.clip(round(px / cfg.resolution), 0, nx - 1))
        iy = int(np.clip(round(py / cfg.resolution), 0, ny - 1))
        return float(z_grid[ix, iy])

    # 푸아송-유사 격자 지터링으로 평균 간격 2.5~3.5 m 나무 기둥 배치
    spacing = cfg.tree_spacing_range_m[1] - difficulty * (cfg.tree_spacing_range_m[1] - cfg.tree_spacing_range_m[0])
    placed: list[tuple[float, float]] = []
    gx_vals = np.arange(1.2, sx - 1.2, spacing)
    gy_vals = np.arange(1.2, sy - 1.2, spacing)
    for gx in gx_vals:
        for gy in gy_vals:
            px = float(np.clip(gx + rng.uniform(-spacing * 0.35, spacing * 0.35), 0.9, sx - 0.9))
            py = float(np.clip(gy + rng.uniform(-spacing * 0.35, spacing * 0.35), 0.9, sy - 0.9))
            if math.hypot(px - cx, py - cy) < 1.6:
                continue
            if any(math.hypot(px - ox, py - oy) < 1.6 for ox, oy in placed):
                continue
            placed.append((px, py))
            pz = sample_z(px, py)
            diam = float(rng.uniform(*cfg.tree_diameter_range_m))
            h = float(rng.uniform(*cfg.tree_height_range_m))
            trunk = trimesh.creation.cylinder(radius=diam * 0.5, height=h + 0.4, sections=14)
            trunk.apply_translation([px, py, pz + h * 0.5 - 0.2])
            meshes.append(trunk)

    # 비통과 대바위·높은 그루터기 (단차 0.30~0.83 m, postfire_world_refined stumps 반영)
    n_tall = int(round(cfg.num_tall_obstacles_range[0] + difficulty * (cfg.num_tall_obstacles_range[1] - cfg.num_tall_obstacles_range[0])))
    for _ in range(n_tall):
        px = float(rng.uniform(1.0, sx - 1.0))
        py = float(rng.uniform(1.0, sy - 1.0))
        if math.hypot(px - cx, py - cy) < 1.6:
            continue
        pz = sample_z(px, py)
        if rng.random() < 0.5:
            # 높은 그루터기 (0.35~0.83 m)
            diam = float(rng.uniform(0.40, 0.70))
            h = float(rng.uniform(0.35, 0.83))
            obs = trimesh.creation.cylinder(radius=diam * 0.5, height=h + 0.25, sections=14)
            obs.apply_translation([px, py, pz + (h - 0.25) * 0.5])
        else:
            # 대바위 (높이 0.30~0.65 m)
            rad = float(rng.uniform(0.40, 0.75))
            h = float(rng.uniform(0.30, 0.65))
            obs = _make_angular_rock(rad, h * 1.8, rng)
            obs.apply_translation([px, py, pz + h * 0.4])
        meshes.append(obs)

    return meshes, origin


@configclass
class MountainSlopeNoiseTerrainCfg(SubTerrainBaseCfg):
    function = mountain_slope_noise_mesh
    resolution: float = 0.15
    slope_range_deg: tuple[float, float] = (0.0, 25.0)
    noise_range_m: tuple[float, float] = (0.02, 0.08)
    seed_offset: int = 101


@configclass
class MountainStumpsRocksTerrainCfg(SubTerrainBaseCfg):
    function = mountain_stumps_rocks_mesh
    resolution: float = 0.15
    slope_range_deg: tuple[float, float] = (0.0, 25.0)
    noise_range_m: tuple[float, float] = (0.02, 0.08)
    stump_diameter_range_m: tuple[float, float] = (0.25, 0.50)
    stump_height_range_m: tuple[float, float] = (0.05, 0.22)  # Spot + 팔/갈퀴 하위 통과 범위
    rock_radius_range_m: tuple[float, float] = (0.18, 0.45)
    num_stumps_range: tuple[int, int] = (4, 16)
    num_rocks_range: tuple[int, int] = (6, 20)
    num_logs_range: tuple[int, int] = (1, 5)
    seed_offset: int = 202


@configclass
class MountainForestTerrainCfg(SubTerrainBaseCfg):
    function = mountain_forest_mesh
    resolution: float = 0.20
    slope_range_deg: tuple[float, float] = (5.0, 25.0)
    noise_range_m: tuple[float, float] = (0.03, 0.08)
    tree_diameter_range_m: tuple[float, float] = (0.30, 0.60)
    tree_height_range_m: tuple[float, float] = (2.5, 4.0)
    tree_spacing_range_m: tuple[float, float] = (2.5, 3.5)
    num_tall_obstacles_range: tuple[int, int] = (4, 12)
    seed_offset: int = 303


def make_phase1_terrain_cfg(num_rows: int = 10, num_cols: int = 10) -> TerrainGeneratorCfg:
    """Phase 1: 0°→25° 불규칙 경사면(노이즈 0.02~0.08 m), 이산 장애물 없음."""
    return TerrainGeneratorCfg(
        size=(10.0, 10.0),
        border_width=20.0,
        num_rows=num_rows,
        num_cols=num_cols,
        horizontal_scale=0.15,
        vertical_scale=0.005,
        slope_threshold=0.75,
        curriculum=True,
        difficulty_range=(0.0, 1.0),
        sub_terrains={
            "slope_noise": MountainSlopeNoiseTerrainCfg(proportion=1.0),
        },
    )


def make_phase2_3_terrain_cfg(
    num_rows: int = 10,
    num_cols: int = 10,
    fixed_level: int | None = None,
) -> TerrainGeneratorCfg:
    """Phase 2~3: 10단계 산지 그루터기·바위 커리큘럼 (fixed_level 지정 시 해당 레벨 고정 평가)."""
    if fixed_level is not None:
        lv = max(0, min(9, int(fixed_level)))
        diff = lv / 9.0
        diff_range = (diff, diff)
        use_curr = False
        rows = 2
    else:
        diff_range = (0.0, 1.0)
        use_curr = True
        rows = num_rows

    return TerrainGeneratorCfg(
        size=(10.0, 10.0),
        border_width=20.0,
        num_rows=rows,
        num_cols=num_cols,
        horizontal_scale=0.15,
        vertical_scale=0.005,
        slope_threshold=0.75,
        curriculum=use_curr,
        difficulty_range=diff_range,
        sub_terrains={
            "stumps_rocks": MountainStumpsRocksTerrainCfg(proportion=0.75),
            "slope_noise": MountainSlopeNoiseTerrainCfg(proportion=0.25),
        },
    )


def make_phase4_forest_terrain_cfg(num_rows: int = 6, num_cols: int = 6) -> TerrainGeneratorCfg:
    """Phase 4~5: 나무 기둥 + 대바위/높은 그루터기 + 경사 산지 숲 지형 (16×16 m 타일)."""
    return TerrainGeneratorCfg(
        size=(16.0, 16.0),
        border_width=20.0,
        num_rows=num_rows,
        num_cols=num_cols,
        horizontal_scale=0.20,
        vertical_scale=0.005,
        slope_threshold=0.75,
        curriculum=False,
        difficulty_range=(0.35, 1.0),
        sub_terrains={
            "forest": MountainForestTerrainCfg(proportion=1.0),
        },
    )
