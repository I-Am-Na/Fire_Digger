"""20×20m 산 지형 생성: TERRAIN_PRESET 0~9(0 = 기존 한 방향 산비탈, 1~9 = 능선·계곡·봉우리·고개·계단식·지릉·분지·횡경사·구릉) + 바위 + 나무·통나무·그루터기·잔불 + 옆면 단면. seed 고정, Script Editor 실행(Stop 상태).
바닥 질감·물리 재질·물체 형상·시맨틱(class + temperature 라벨, TEMPS_C, 잔불 220~380°C)은 create_random_world.py 와 같은 방식(함수 복사, import 안 함). log·stump·rock 은 추가 클래스(INTERFACE_SPEC 1.2/2.2 반영 필요).
출력: isaac_sim/terrain_height.npy + terrain_meta.json (높이맵·경사·추천 스폰·바위 목록), isaac_sim/rough_terrain/{world_gt,embers_gt,trees_gt}.json (map m). 기존 평지 GT(embers_gt.json·trees_gt.json)는 덮어쓰지 않음.
Spot 주행 가능: 모든 프리셋 국소 경사 ≤ SLOPE_LOCAL_MAX_DEG(23°), 스폰 주변 평탄 패드. 기존 평지 바닥·나무·잔불·RandomWorld 는 비활성화만 함(SetActive(True)로 복구).
"""

import json
import math
import random
from pathlib import Path

import numpy as np
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

# ---------------- 프리셋 ----------------
# 0 slope    : 한 방향 산비탈 (좌우 경사 차이, 아래 '지형' 값 사용)     5 terraces : 계단식 사면 (완만한 턱 5단)
# 1 ridge    : 능선 넘기 (올랐다가 내려감)                    6 spurs    : 지릉·골이 많은 사면
# 2 valley   : 계곡 따라 오르기 (양옆 사면)                   7 bowl     : 분지 (서쪽만 열린 말굽형)
# 3 peak     : 단일 봉우리                                    8 traverse : 횡경사 (진행 방향 옆으로 기운 사면)
# 4 saddle   : 두 봉우리 사이 고개 넘기                       9 hills    : 낮은 구릉 여러 개
# 스폰은 모두 서쪽 (-8.5, 0) 평탄 패드, 진행 방향 +X. 1~9 는 국소 경사가 상한을 넘으면 높이 전체를 줄여 맞춘다.
TERRAIN_PRESET = 0
PRESET_NAMES = ["slope", "ridge", "valley", "peak", "saddle", "terraces", "spurs", "bowl", "traverse", "hills"]
PRESET_SPAWN = (-8.5, 0.0)           # 1~9 스폰 (map m)
PAD_RADIUS_M = 1.5                   # 스폰 평탄 패드 반경
PAD_TRANSITION_M = 1.5               # 패드 → 지형 전환 폭
# ---------------- 지형 ----------------
HALF_M = 10.0                       # 맵 x·y −10~10m (기존 20×20 그대로)
GRID_M = 0.1                         # 정점 간격 (m) → 201×201 정점
SEED = 1211                          # 같은 seed = 같은 씬
SLOPE_AXIS = "+X"                    # 오르막 방향: "+X" | "-X" | "+Y" | "-Y"
SLOPE_SIDE_DEG = (12.0, 20.0)        # 좌우 경사 차이: 좌우 좌표 −10 m 쪽 → +10 m 쪽 주 경사각 (한쪽 완만, 한쪽 가파름). 변칙 강도 k 와 무관하게 유지
SLOPE_WAVE_DEG = 1.5                 # 그 위에 더하는 경사각 물결 (±°, k 로 줄어듦)
SLOPE_LATERAL_WAVELEN_M = (20.0, 36.0)   # 경사각 물결 주기 (짧으면 옆 경사가 생겨 k가 줄어듦)
FLAT_BOTTOM_M = 3.0                  # 아래쪽 평지 턱 폭 (z=0, Spot 스폰)
FLAT_TOP_M = 2.0                     # 위쪽 평지 폭
TRANSITION_M = 2.0                   # 평지 ↔ 경사 전환 폭 (경사가 0 → 주 경사로 부드럽게)
WARP_M = 1.2                         # 등고선 휨 (최대 ±m) → 경사 시작선·턱이 구불구불
WARP_WAVELEN_M = (10.0, 18.0)
N_BENCHES = 2                        # 경사 중간의 완만한 턱 (쉬어 가는 구간)
BENCH_DEPTH = 0.6                    # 턱에서 경사를 이 비율만큼 줄임 (0.6 → 주 경사의 40%)
BENCH_WIDTH_M = 0.8
N_GULLIES = 3                        # 경사 방향으로 길게 난 얕은 골 · 능선
GULLY_DEPTH_M = (0.1, 0.2)         # 옆 경사 ≈ 깊이·π/(2·반폭) → 너무 깊으면 국소 경사가 급해짐
GULLY_HALFWIDTH_M = (1.6, 2.6)
RIDGE_RATIO = 0.4                    # 이 비율은 능선(볼록), 나머지는 골(오목)
GULLY_MEANDER_M = 0.5                # 골이 좌우로 굽이치는 폭
NOISE_AMP_M = 0.12                   # 잔굴곡 높이 (최대 ±m)
NOISE_WAVELEN_M = (5.0, 10.0)        # 잔굴곡 파장 (짧을수록 울퉁불퉁 = 어려움)
NOISE_WAVES = 14
SLOPE_LOCAL_MAX_DEG = 23.0           # 국소 경사 상한. 넘으면 변칙 요소(휨·골·굴곡·경사각 변화)를 함께 줄임
# ---------------- 옆면 단면 (보기용, 충돌 없음) ----------------
SECTION_BASE_M = 1.5                 # 단면 바닥 = 지형 최저점 − 이 값
TOPSOIL_M = 0.12                     # 탄 표토층 두께
SOIL_M = 0.9                         # 흙층 두께 (경계는 ±30% 구불구불)
SECTION_COLORS = {"Topsoil": (0.10, 0.08, 0.07), "Soil": (0.40, 0.27, 0.17), "Bedrock": (0.47, 0.46, 0.43)}
# ---------------- 바닥 질감 (create_random_world.py 와 같은 OmniPBR) ----------------
TEX_DIR = Path.home() / ("rokey3_ws/Fire_Digger/isaac_sim/ground-burnt-forest-floor-ash-charred-litter_material/"
                         "ground-burnt-forest-floor-ash-charred-litter/Textures")
TEX_NAME = "T_ground-burnt-forest-floor-ash-charred-litter_{}.png"
TILE_M = 1.5                         # 텍스처 한 장이 덮는 크기 (원본 1 m 타일). 작을수록 세밀
GROUND_LOOKS = {                     # 이름: (diffuse_tint, 텍스처 회전°) — 회전을 달리해 반복 무늬를 숨김
    "Base": ((1.0, 1.0, 1.0), 0.0),
    "Litter": ((1.15, 0.80, 0.55), 37.0),     # 오목한 곳에 쌓인 마른 솔잎·낙엽
    "Charred": ((0.22, 0.20, 0.19), 71.0),    # 탄 얼룩
    "Ash": ((0.80, 0.78, 0.74), 113.0),       # 볼록한 곳의 재·마른 흙
}
LITTER_Q, ASH_Q = 0.72, 0.22         # 곡률 분위수: 위 28% 오목 → 낙엽, 아래 22% 볼록 → 재 (평탄한 곳은 Base)
CHAR_RATIO = 0.25                    # 탄 얼룩 면적 비율
CHAR_WAVELEN_M = (3.0, 6.0)          # 얼룩 크기
# ---------------- 나무·통나무·그루터기·잔불 (create_random_world.py 와 같은 형상) ----------------
OBJ_SEED_OFFSET = 100                # 물체 배치 rng = SEED + 이 값 (지형·바위 결과는 그대로 유지)
N_EMBERS = 8
N_TREES, SNAG_RATIO = 12, 0.4        # 나무 중 40%는 수관 없는 탄 나무
TREE_GAP_M = 4.0                     # 나무끼리 최소 간격 (바위 22개가 자리를 차지 → random_world 4.5 보다 좁힘)
N_LOGS, N_STUMPS = 3, 4
SPAWN_CLEAR_M = 2.5                  # 스폰 주변 빈 반경
EDGE_M = 0.8                         # 맵 가장자리 여백
TREE_MAX_SLOPE_DEG, LOG_MAX_SLOPE_DEG = 21.0, 21.0
LOG_LENGTH_M = (2.0, 3.0)            # 통나무 길이 (배치 반경 = 길이/2)
EMBER_DIAMETER_M, EMBER_THICKNESS_M, EMBER_TEMP_C = 0.15, (0.03, 0.05), (220, 380)
OBJ_COLORS = {"bark": (0.50, 0.27, 0.13), "char": (0.045, 0.04, 0.035), "needle": (0.15, 0.24, 0.11),
              "needle2": (0.20, 0.30, 0.14), "snag": (0.08, 0.07, 0.06), "log": (0.16, 0.12, 0.09),
              "stump": (0.20, 0.14, 0.09)}
# ---------------- 시맨틱 온도 (°C, create_random_world.py 와 동일) ----------------
TEMPS_C = {"ground": 20, "tree": 40, "rock": 50, "log": 35, "stump": 25}
# ---------------- 물리 (create_random_world.py 와 동일) ----------------
GROUND_STATE = "dry_soil_ash"        # "dry_soil_ash" | "dry_litter" | "wet_litter"
GROUND_FRICTION = {"dry_soil_ash": (0.8, 0.7), "dry_litter": (0.6, 0.5), "wet_litter": (0.38, 0.32)}
OBJECT_FRICTION = {"rock": (0.8, 0.7), "log": (0.5, 0.4), "stump": (0.6, 0.5), "tree": (0.6, 0.5)}
FRICTION_COMBINE = "average"         # PhysX 기본. "multiply" 는 Spot 발 마찰을 1.0 으로 확인한 뒤에만
# ---------------- 바위 ----------------
N_ROCKS = 22
ROCK_RADIUS_M = (0.2, 0.55)          # 대부분 작은 바위
ROCK_LARGE = (0.2, (0.6, 0.9))       # 20%는 큰 바위 반경
ROCK_HEIGHT_RATIO = (0.5, 0.8)       # 높이 반경 = 수평 반경 × 이 값 (납작)
ROCK_SPACING_M = 1.8                 # 바위 사이 최소 거리 (표면 기준)
ROCK_SPAWN_CLEAR_M = 3.0             # 추천 스폰점 반경 안에는 바위 없음
ROCK_COLORS = [(0.42, 0.41, 0.39), (0.50, 0.49, 0.46), (0.34, 0.33, 0.32)]

TERRAIN_PATH = "/World/RoughTerrain"
ROCK_ROOT = "/World/Rocks"
OBJ_ROOT = "/World/RoughWorld"                       # 나무·통나무·그루터기·잔불
LOOKS_ROOT = "/World/Looks/RoughWorld"               # 바닥 OmniPBR·물체 색·물리 재질 (재실행 시 지우고 다시 만듦)
ROCK_LOOKS = "/World/Looks/RockMats"
SECTION_ROOT = "/World/TerrainSection"
SECTION_LOOKS = "/World/Looks/SectionMats"
DEACTIVATE_PATHS = ["/World/ForestFloor", "/World/Trees", "/World/Embers",   # 평지(z=0) 기준 물체 (비활성화만)
                    "/World/RandomWorld", "/World/PostFireWorld", "/World/PostFireSmoke"]   # create_random_world.py · create_postfire_world.py 월드
OUT_DIR = Path.home() / "rokey3_ws/Fire_Digger/isaac_sim"
HEIGHT_FILE, META_FILE = "terrain_height.npy", "terrain_meta.json"
GT_DIR = OUT_DIR / "rough_terrain"


def _apply_label(prim, label, instance_name="class"):
    try:
        from isaacsim.core.utils.semantics import add_labels
        add_labels(prim, [label], instance_name=instance_name)
    except ImportError:  # 구버전 호환
        from isaacsim.core.utils.semantics import add_update_semantics
        add_update_semantics(prim, label, type_label=instance_name)


def _label(prim, cls, temp_c):
    """시맨틱 class + temperature 라벨 (create_random_world.py 와 동일)."""
    _apply_label(prim, cls)
    _apply_label(prim, str(int(temp_c)), instance_name="temperature")


# ---------------- 재질 · 충돌 공용 (create_random_world.py 에서 복사) ----------------
def _preview_mat(stage, path, color, rough=0.9, emissive=None):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if emissive is not None:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _physics_mat(stage, path, static, dynamic):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(float(static))
    api.CreateDynamicFrictionAttr(float(dynamic))
    api.CreateRestitutionAttr(0.0)
    try:
        from pxr import PhysxSchema
        px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        px.CreateFrictionCombineModeAttr(FRICTION_COMBINE)
        px.CreateRestitutionCombineModeAttr("min")
    except ImportError:
        pass
    return mat


def _bind_physics(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _collider(prim, approx=None):
    UsdPhysics.CollisionAPI.Apply(prim)
    if approx is not None:
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approx)


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ---------------- 높이맵 ----------------
def _grid():
    n = int(round(2 * HALF_M / GRID_M)) + 1
    xs = np.linspace(-HALF_M, HALF_M, n)
    X, Y = np.meshgrid(xs, xs, indexing="xy")                   # [iy, ix]
    return xs, X, Y


def _uphill(X, Y):
    """오르막 방향 거리 s (아래쪽 가장자리 0 → 위쪽 20m)."""
    return {"+X": X + HALF_M, "-X": HALF_M - X, "+Y": Y + HALF_M, "-Y": HALF_M - Y}[SLOPE_AXIS]


def _lateral(X, Y):
    """경사와 수직인 좌우 좌표."""
    return Y if SLOPE_AXIS in ("+X", "-X") else X


def _slope_zone(s):
    """경사 구간 가중치: 평지 0 → 경사 1 → 위쪽 평지 0."""
    L = 2 * HALF_M
    return _smoothstep((s - FLAT_BOTTOM_M) / TRANSITION_M) * \
        (1.0 - _smoothstep((s - (L - FLAT_TOP_M - TRANSITION_M)) / TRANSITION_M))


def _base_profile(benches, depth=BENCH_DEPTH, width=BENCH_WIDTH_M):
    """1D 경사 프로파일 F(s): 기울기(경사 구간 × 턱) 적분. 높이 = tan(경사각) × F(s)."""
    L = 2 * HALF_M
    s = np.arange(-WARP_M - 1.0, L + WARP_M + 1.0, GRID_M)
    g = _slope_zone(s)
    for sb in benches:
        g = g * (1.0 - depth * np.exp(-((s - sb) / width) ** 2))
    F = np.concatenate([[0.0], np.cumsum((g[1:] + g[:-1]) / 2 * GRID_M)])
    return s, F


def _waves1d(rng, T, wavelen, n):
    f = np.zeros_like(T)
    for _ in range(n):
        f += np.cos(2 * math.pi / rng.uniform(*wavelen) * T + rng.uniform(0, 2 * math.pi))
    return f / np.abs(f).max()


def _waves(rng, X, Y, wavelen, n):
    f = np.zeros_like(X)
    for _ in range(n):
        lam, ang, ph = rng.uniform(*wavelen), rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
        k = 2 * math.pi / lam
        f += np.cos(k * (math.cos(ang) * X + math.sin(ang) * Y) + ph)
    return f / np.abs(f).max()


def _slope_deg(H):
    gy, gx = np.gradient(H, GRID_M)
    return np.degrees(np.arctan(np.hypot(gx, gy))), gx, gy


def _heightfield(rng, X, Y):
    """주 경사(좌우 경사 차이 SLOPE_SIDE_DEG + 경사각 물결, 등고선 휨, 완만한 턱) + 경사 방향 골·능선 + 잔굴곡.
    국소 경사가 상한을 넘으면 변칙 요소 전체에 곱하는 k 를 줄인다 (좌우 경사 차이는 유지)."""
    L = 2 * HALF_M
    S, T = _uphill(X, Y), _lateral(X, Y)
    lat = _waves1d(rng, T, SLOPE_LATERAL_WAVELEN_M, 3)          # −1~1: 경사각 변화
    warp = _waves1d(rng, T, WARP_WAVELEN_M, 3)                  # −1~1: 등고선 휨
    lo, hi = FLAT_BOTTOM_M + TRANSITION_M + 1.0, L - FLAT_TOP_M - TRANSITION_M - 1.0
    benches = []
    for _ in range(200):
        if len(benches) >= N_BENCHES:
            break
        sb = rng.uniform(lo, hi)
        if all(abs(sb - b) > 3.0 for b in benches):
            benches.append(sb)
    s1d, F1d = _base_profile(benches)
    gully = np.zeros_like(X)
    gullies = []
    for _ in range(200):
        if len(gullies) >= N_GULLIES:
            break
        tc, hw = rng.uniform(-HALF_M + 2, HALF_M - 2), rng.uniform(*GULLY_HALFWIDTH_M)
        if any(abs(tc - q["lateral_m"]) < hw + q["half_width_m"] + 2 * GULLY_MEANDER_M for q in gullies):
            continue                                              # 골끼리 겹치면 옆 경사가 급해짐
        depth = rng.uniform(*GULLY_DEPTH_M) * (1 if rng.random() < RIDGE_RATIO else -1)
        lam, ph = rng.uniform(6.0, 12.0), rng.uniform(0, 2 * math.pi)
        d = np.abs(T - (tc + GULLY_MEANDER_M * np.sin(2 * math.pi * S / lam + ph))) / hw
        gully += np.where(d < 1, depth * 0.5 * (1 + np.cos(np.pi * np.minimum(d, 1.0))), 0.0)
        gullies.append({"lateral_m": round(tc, 2), "half_width_m": round(hw, 2), "depth_m": round(depth, 2)})
    gully *= _slope_zone(S)                                        # 경사 구간에만
    noise = _waves(rng, X, Y, NOISE_WAVELEN_M, NOISE_WAVES)
    mask = _smoothstep((S - FLAT_BOTTOM_M) / TRANSITION_M)       # 아래쪽 평지 턱(스폰)에는 굴곡 없음
    side = SLOPE_SIDE_DEG[0] + (SLOPE_SIDE_DEG[1] - SLOPE_SIDE_DEG[0]) * (T + HALF_M) / L   # 좌우 경사 차이 (선형)
    k = 1.0
    for _ in range(30):                                          # 국소 경사 상한 맞추기
        theta = np.radians(side + k * SLOPE_WAVE_DEG * lat)
        H = np.tan(theta) * np.interp(S + k * WARP_M * warp, s1d, F1d) + k * (gully + NOISE_AMP_M * noise * mask)
        slope, gx, gy = _slope_deg(H)
        if slope.max() <= SLOPE_LOCAL_MAX_DEG:
            break
        k *= 0.9
    info = {"slope_deg_range": [round(float(np.degrees(theta.min())), 2), round(float(np.degrees(theta.max())), 2)],
            "irregularity_k": round(k, 3), "benches_s_m": [round(b, 2) for b in benches], "gullies": gullies}
    return H, slope, gx, gy, info


def _height_at(H, x, y):
    """높이맵 쌍선형 보간 (map m)."""
    fx = (x + HALF_M) / GRID_M
    fy = (y + HALF_M) / GRID_M
    n = H.shape[0] - 1
    ix, iy = min(max(int(fx), 0), n - 1), min(max(int(fy), 0), n - 1)
    tx, ty = min(max(fx - ix, 0.0), 1.0), min(max(fy - iy, 0.0), 1.0)
    return float((H[iy, ix] * (1 - tx) + H[iy, ix + 1] * tx) * (1 - ty)
                 + (H[iy + 1, ix] * (1 - tx) + H[iy + 1, ix + 1] * tx) * ty)


def _spawn_xy():
    if TERRAIN_PRESET != 0:
        return PRESET_SPAWN
    c = -HALF_M + FLAT_BOTTOM_M / 2                               # 아래쪽 평지 턱 가운데
    return {"+X": (c, 0.0), "-X": (-c, 0.0), "+Y": (0.0, c), "-Y": (0.0, -c)}[SLOPE_AXIS]


# ---------------- 프리셋 1~9 (산 지형) ----------------
def _ramp(u, length, trans=1.0):
    """경사가 일정한(기울기 1) 오르막: u<0 은 0, 0~length 구간 상승, 이후 평탄. 양 끝은 trans 폭으로 둥글게."""
    t = np.arange(-2.0, 30.0, 0.02)
    w = _smoothstep(t / trans) * (1.0 - _smoothstep((t - length + trans) / trans))
    F = np.concatenate([[0.0], np.cumsum((w[1:] + w[:-1]) / 2 * 0.02)])
    return np.interp(u, t, F)


def _tan(deg):
    return math.tan(math.radians(deg))


def _cone(rng, X, Y, cx, cy, radius, top_radius, deg, lobes=0.1):
    """불규칙한 봉우리: 기슭(radius)~정상 평탄부(top_radius) 사이 경사 deg 로 일정한 원뿔. 방향마다 기슭 반경 ±lobes.
    거리를 방향 계수로 나눠 변형 → 정상 근처에서 옆 기울기가 커지지 않음."""
    ang = np.arctan2(Y - cy, X - cx)
    r_dir = np.ones_like(X)
    for k in (2, 3):
        r_dir += lobes / 2 * np.cos(k * ang + rng.uniform(0, 2 * math.pi))
    return _tan(deg) * _ramp(radius - np.hypot(X - cx, Y - cy) / r_dir, radius - top_radius)


def _gully_field(rng, S, T, n, depth_m, half_width_m, ridge_ratio=RIDGE_RATIO):
    """S(내리막 방향)를 따라 길게 난 골(−)·지릉(+) n개. 서로 겹치지 않게 배치."""
    field, items = np.zeros_like(S), []
    for _ in range(300):
        if len(items) >= n:
            break
        tc, hw = rng.uniform(-HALF_M + 2, HALF_M - 2), rng.uniform(*half_width_m)
        if any(abs(tc - q["lateral_m"]) < hw + q["half_width_m"] + 1.0 for q in items):
            continue
        depth = rng.uniform(*depth_m) * (1 if rng.random() < ridge_ratio else -1)
        lam, ph = rng.uniform(6.0, 12.0), rng.uniform(0, 2 * math.pi)
        d = np.abs(T - (tc + GULLY_MEANDER_M * np.sin(2 * math.pi * S / lam + ph))) / hw
        field += depth * 0.5 * (1.0 + np.cos(np.pi * np.minimum(d, 1.0)))
        items.append({"lateral_m": round(tc, 2), "half_width_m": round(hw, 2), "depth_m": round(depth, 2)})
    return field, items


def _preset_base(rng, X, Y, preset):
    """프리셋별 기본 높이 (m, 상한 맞추기 전). 주 경사 20° 안팎의 일정 경사 사면으로 높이를 최대한 확보. (높이, 설명 dict)."""
    S = X + HALF_M                                                # 서 → 동 진행 거리 0~20 m
    if preset == "ridge":                                         # 남북 능선 (x≈2.5, 양쪽 20°), 능선선이 구불구불. 서쪽 기슭은 스폰 패드 밖
        c = 2.5 + 0.6 * _waves1d(rng, Y, (10.0, 18.0), 2)
        return _tan(20.0) * _ramp(7.0 - np.abs(X - c), 6.2, 1.2), {"ridge_x_m": 2.5, "ridge_halfwidth_m": 7.0, "side_deg": 20.0}
    if preset == "valley":                                        # 동쪽으로 12° 오르는 계곡 바닥 + 양옆 18° 사면
        s1d, F1d = _base_profile([])
        yc = 1.0 * _waves1d(rng, X, (10.0, 16.0), 2)              # 계곡 바닥선 굽이
        side = _tan(16.0) * _ramp(np.abs(Y - yc) - 2.0, 7.0, 1.5)
        return _tan(12.0) * np.interp(S, s1d, F1d) + side, \
            {"floor_deg": 12.0, "side_deg": 16.0, "floor_halfwidth_m": 2.0}
    if preset == "peak":                                          # 봉우리 (중심 (2.5, 0), 기슭 반경 8 m, 21°). 서쪽 기슭은 스폰 패드 밖
        return _cone(rng, X, Y, 2.5, 0.0, 8.0, 1.0, 21.0), {"peak_xy": [2.5, 0.0], "side_deg": 21.0}
    if preset == "saddle":                                        # 남·북 봉우리 + 사이 고개(x≈1) 넘기
        H = np.maximum(_cone(rng, X, Y, 1.5, 6.5, 7.0, 1.0, 20.0), _cone(rng, X, Y, 1.5, -6.5, 7.0, 1.0, 20.0))
        H = np.maximum(H, _tan(18.0) * _ramp(5.5 - np.abs(X - 1.5), 4.5, 1.2) * 0.45)   # 고개 높이 ≈ 봉우리의 0.35
        return H, {"saddle_xy": [1.5, 0.0], "peaks": [[1.5, 6.5], [1.5, -6.5]], "side_deg": 20.0}
    if preset == "terraces":                                      # 경사 21° + 넓고 깊은 턱 5단
        lo, hi = FLAT_BOTTOM_M + TRANSITION_M + 0.8, 2 * HALF_M - FLAT_TOP_M - TRANSITION_M - 0.8
        benches = [b + rng.uniform(-0.3, 0.3) for b in np.linspace(lo, hi, 5)]
        s1d, F1d = _base_profile(benches, depth=0.85, width=0.9)
        warp = 0.8 * _waves1d(rng, Y, WARP_WAVELEN_M, 3)
        return _tan(21.0) * np.interp(S + warp, s1d, F1d), {"benches_s_m": [round(b, 2) for b in benches], "slope_deg": 21.0}
    if preset == "spurs":                                         # 경사 15° + 지릉·골 6개
        s1d, F1d = _base_profile([])
        g, items = _gully_field(rng, S, Y, 6, (0.2, 0.3), (1.6, 2.2), ridge_ratio=0.5)
        return _tan(15.0) * np.interp(S, s1d, F1d) + g * _slope_zone(S), {"slope_deg": 15.0, "gullies": items}
    if preset == "bowl":                                          # 막다른 분지: 서쪽에서 들어와 (−1, 0) 에서 끝나는 U자, 벽 20°
        px = np.clip(X, -HALF_M, -1.0)                            # 선분 (−10,0)~(−1,0) 까지 거리
        d = np.hypot(X - px, Y) * (1.0 + 0.05 * _waves(rng, X, Y, (8.0, 14.0), 4))
        return _tan(20.0) * _ramp(d - 2.5, 7.0, 1.5), {"floor_end_xy": [-1.0, 0.0], "floor_halfwidth_m": 2.5, "wall_deg": 20.0}
    if preset == "traverse":                                      # 북쪽으로 기운 사면을 동쪽으로 가로지름: 옆 경사 0 → 13°(x −7.5~2.5), 동쪽 4° 오르막
        cross = _tan(13.0) * _smoothstep((X + 7.5) / 10.0)        # 스폰(서쪽)은 평탄 → 평탄 패드가 사면을 깎지 않음
        g, items = _gully_field(rng, Y + HALF_M, X, 3, (0.15, 0.25), (1.6, 2.2))   # 사면 아래로 흐르는 골 → 가로질러야 함
        return cross * Y + _tan(4.0) * S + g * _smoothstep((X + 6.0) / 3.0), \
            {"cross_slope_deg": 13.0, "along_slope_deg": 4.0, "gullies": items}
    if preset == "hills":                                         # 원뿔 구릉 9개 (14~21°, 스폰 1 m 밖), 겹치면 높은 쪽
        H, hills = np.zeros_like(X), []
        for _ in range(500):
            if len(hills) >= 9:
                break
            cx, cy = rng.uniform(-8.0, 9.0), rng.uniform(-9.0, 9.0)
            rad = rng.uniform(3.5, 5.5)
            if math.hypot(cx - PRESET_SPAWN[0], cy - PRESET_SPAWN[1]) < rad + 1.0:
                continue
            if any(math.hypot(cx - q[0], cy - q[1]) < 0.6 * (rad + q[2]) for q in hills):
                continue
            deg = rng.uniform(14.0, 21.0)
            H = np.maximum(H, _cone(rng, X, Y, cx, cy, rad, 0.6, deg))
            hills.append((round(cx, 2), round(cy, 2), round(rad, 2), round(deg, 1)))
        return H, {"hills_xy_r_deg": hills}
    raise ValueError(f"알 수 없는 프리셋: {preset}")


def _preset_heightfield(rng, X, Y, preset):
    """프리셋 기본 높이 + 잔굴곡 → 스폰 패드 평탄화 → 국소 경사 상한에 맞게 전체 배율 조정."""
    base, info = _preset_base(rng, X, Y, preset)
    G = base + NOISE_AMP_M * _waves(rng, X, Y, NOISE_WAVELEN_M, NOISE_WAVES)
    sx, sy = PRESET_SPAWN
    pad = 1.0 - _smoothstep((np.hypot(X - sx, Y - sy) - PAD_RADIUS_M) / PAD_TRANSITION_M)
    G = G * (1.0 - pad) + _height_at(G, sx, sy) * pad
    G -= _height_at(G, sx, sy)                                    # 스폰 높이 z = 0
    gy, gx = np.gradient(G, GRID_M)
    grad_max = float(np.hypot(gx, gy).max())
    scale = min(1.0, 0.99 * math.tan(math.radians(SLOPE_LOCAL_MAX_DEG)) / max(grad_max, 1e-6))
    H = G * scale                                                 # 기울기는 배율에 비례 → 한 번에 상한 이하
    slope, gx, gy = _slope_deg(H)
    info = {"preset": preset, "height_scale": round(scale, 3), **info}
    return H, slope, gx, gy, info


# ---------------- 지형 메시 · 바닥 질감 ----------------
def _curvature(H):
    """라플라시안 (+ 오목, − 볼록), 잔굴곡을 줄이려고 0.5 m 평균 후 계산 (create_random_world.py 와 동일)."""
    k = 5
    Hp = np.pad(H, k, mode="edge")
    S = np.zeros_like(H)
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            S += Hp[k + dy:k + dy + H.shape[0], k + dx:k + dx + H.shape[1]]
    S /= (2 * k + 1) ** 2
    gy, gx = np.gradient(S, GRID_M)
    return np.gradient(gx, GRID_M, axis=1) + np.gradient(gy, GRID_M, axis=0)


def _ground_categories(curv, char_mask):
    """정점별 바닥 종류: 0 Base, 1 Litter(오목), 2 Charred(얼룩), 3 Ash(볼록). 우선순위 Charred > Litter > Ash.
    평탄한 곳(곡률 ≈ 0)은 Base 로 남김."""
    cat = np.zeros(curv.shape, np.int8)
    cat[(curv <= np.quantile(curv, ASH_Q)) & (curv < -1e-3)] = 3
    cat[(curv >= np.quantile(curv, LITTER_Q)) & (curv > 1e-3)] = 1
    cat[char_mask] = 2
    return cat


def _ground_material(stage, path, tint, rotate_deg):
    """OmniPBR: BaseColor + Normal + ORM(AO·Roughness·Metallic) 텍스처, diffuse_tint 로 색 변화."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")

    def tex(name, kind, raw):
        inp = sh.CreateInput(name, Sdf.ValueTypeNames.Asset)
        inp.Set(Sdf.AssetPath(str(TEX_DIR / TEX_NAME.format(kind))))
        if raw:
            inp.GetAttr().SetColorSpace("raw")

    tex("diffuse_texture", "BaseColor", False)
    tex("normalmap_texture", "Normal", True)
    tex("ORM_texture", "ORM", True)
    sh.CreateInput("enable_ORM_texture", Sdf.ValueTypeNames.Bool).Set(True)
    sh.CreateInput("bump_factor", Sdf.ValueTypeNames.Float).Set(1.5)
    sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
    sh.CreateInput("texture_rotate", Sdf.ValueTypeNames.Float).Set(float(rotate_deg))
    sh.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(1.0, 1.0))
    for out in (mat.CreateSurfaceOutput("mdl"), mat.CreateDisplacementOutput("mdl"), mat.CreateVolumeOutput("mdl")):
        out.ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def _build_terrain(stage, X, Y, H, gx, gy, cat, mpu, looks, phys):
    """지형 삼각 메시 + 충돌 + ground 라벨(class·temperature) + 바닥 4종 GeomSubset + 지면 물리 재질. (삼각형 수, 종류별 셀 수)."""
    if stage.GetPrimAtPath(TERRAIN_PATH).IsValid():
        stage.RemovePrim(TERRAIN_PATH)
    n = H.shape[0]
    u = 1.0 / mpu
    pts = np.stack([X.ravel() * u, Y.ravel() * u, H.ravel() * u], axis=1)
    nrm = np.stack([-gx.ravel(), -gy.ravel(), np.ones(H.size)], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    st = np.stack([(X.ravel() + HALF_M) / TILE_M, (Y.ravel() + HALF_M) / TILE_M], axis=1)   # 1 UV = TILE_M m

    i = np.arange(n - 1)
    a = (i[None, :] + i[:, None] * n).ravel()                  # 셀 좌하단 정점 (셀 순서 = iy*(n-1)+ix)
    b, c, d = a + 1, a + n + 1, a + n
    idx = np.stack([a, b, c, a, c, d], axis=1).ravel()         # 셀당 삼각형 2개 (반시계 = +Z 법선)

    mesh = UsdGeom.Mesh.Define(stage, TERRAIN_PATH)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(idx) // 3, 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(idx.astype(np.int32)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(nrm.astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*pts.min(axis=0).tolist()), Gf.Vec3f(*pts.max(axis=0).tolist())])
    UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(st.astype(np.float32)))

    prim = mesh.GetPrim()
    _collider(prim, "none")                                      # 삼각 메시 그대로 (정적 지형)
    _label(prim, "ground", TEMPS_C["ground"])
    _bind_physics(prim, phys)
    _bind(prim, looks["Base"])
    cell = cat[:-1, :-1].ravel()                                 # 셀(iy, ix) 좌하단 정점 종류
    counts = {}
    for k, name in enumerate(GROUND_LOOKS):
        if name == "Base":
            continue
        cells = np.nonzero(cell == k)[0]
        counts[name] = int(len(cells))
        if len(cells) == 0:
            continue
        faces = np.stack([cells * 2, cells * 2 + 1], axis=1).ravel().astype(np.int32)
        sub = UsdGeom.Subset.CreateGeomSubset(mesh, name, UsdGeom.Tokens.face, Vt.IntArray.FromNumpy(faces),
                                              UsdShade.Tokens.materialBind, UsdGeom.Tokens.nonOverlapping)
        _bind(sub.GetPrim(), looks[name])
    return len(idx) // 3, counts


# ---------------- 바위 ----------------
def _icosphere(subdiv=2):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdiv):
        cache, nf = {}, []

        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                m = v[i] + v[j]
                v.append(m / np.linalg.norm(m))
                cache[k] = len(v) - 1
            return cache[k]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v), np.array(f, np.int32)


def _rock_mesh(rng, rx, ry, rz):
    v, f = _icosphere(2)
    disp = np.ones(len(v))
    for _ in range(5):                                            # 울퉁불퉁한 표면
        d = np.array([rng.gauss(0, 1) for _ in range(3)])
        d /= np.linalg.norm(d)
        disp += rng.uniform(0.04, 0.12) * np.cos(rng.uniform(2.0, 5.0) * (v @ d) + rng.uniform(0, 2 * math.pi))
    v = v * disp[:, None] * np.array([rx, ry, rz])
    return v, f


def _rock_materials(stage):
    mats = []
    for k, col in enumerate(ROCK_COLORS):
        path = f"{ROCK_LOOKS}/Rock{k}"
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        mats.append(mat)
    return mats


def _place_rocks(stage, rng, H, slope, mpu, phys):
    for p in (ROCK_ROOT, ROCK_LOOKS):
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)
    UsdGeom.Xform.Define(stage, ROCK_ROOT)
    mats = _rock_materials(stage)
    u = 1.0 / mpu
    sx, sy = _spawn_xy()
    lim = HALF_M - 1.0
    rocks, tries = [], 0
    while len(rocks) < N_ROCKS and tries < 20000:
        tries += 1
        r = rng.uniform(*ROCK_LARGE[1]) if rng.random() < ROCK_LARGE[0] else rng.uniform(*ROCK_RADIUS_M)
        x, y = rng.uniform(-lim, lim), rng.uniform(-lim, lim)
        if math.hypot(x - sx, y - sy) < ROCK_SPAWN_CLEAR_M + r:
            continue
        if any(math.hypot(x - q["x"], y - q["y"]) < r + q["radius_m"] + ROCK_SPACING_M for q in rocks):
            continue
        rx, ry = r * rng.uniform(0.8, 1.2), r * rng.uniform(0.8, 1.2)
        rz = r * rng.uniform(*ROCK_HEIGHT_RATIO)
        foot = [_height_at(H, x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        hc = _height_at(H, x, y)
        z = max(min(foot + [hc]) - 0.25 * rz, hc - 0.6 * rz)     # 내리막 가장자리까지 묻히되, 중심에서 높이의 40% 이상은 보이게
        yaw = rng.uniform(0, 360)
        name = f"Rock_{len(rocks):02d}"
        v, f = _rock_mesh(rng, rx, ry, rz)
        xf = UsdGeom.Xform.Define(stage, f"{ROCK_ROOT}/{name}")
        xf.AddTranslateOp().Set(Gf.Vec3d(x * u, y * u, z * u))
        xf.AddRotateZOp().Set(yaw)
        mesh = UsdGeom.Mesh.Define(stage, f"{ROCK_ROOT}/{name}/Mesh")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((v * u).astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
        mesh.CreateSubdivisionSchemeAttr("none")                  # 각진 면 = 바위 느낌
        mesh.CreateExtentAttr([Gf.Vec3f(*(v.min(axis=0) * u).tolist()), Gf.Vec3f(*(v.max(axis=0) * u).tolist())])
        _collider(mesh.GetPrim(), "convexHull")                   # 정적 충돌체
        _bind(mesh.GetPrim(), mats[rng.randrange(len(mats))])
        _bind_physics(mesh.GetPrim(), phys)
        _label(xf.GetPrim(), "rock", TEMPS_C["rock"])
        top = z + float(v[:, 2].max())                            # 회전은 Z축만 → 최고점 높이 그대로
        rocks.append({"name": name, "x": round(x, 2), "y": round(y, 2), "radius_m": round(max(rx, ry), 2),
                      "exposed_m": round(top - _height_at(H, x, y), 2), "ground_slope_deg": round(float(_slope_at(slope, x, y)), 1)})
    return rocks


def _slope_at(slope, x, y):
    n = slope.shape[0] - 1
    ix = min(max(int(round((x + HALF_M) / GRID_M)), 0), n)
    iy = min(max(int(round((y + HALF_M) / GRID_M)), 0), n)
    return slope[iy, ix]


# ---------------- 옆면 단면 ----------------
def _section_materials(stage):
    mats = {}
    for name, col in SECTION_COLORS.items():
        path = f"{SECTION_LOOKS}/{name}"
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        mats[name] = mat
    return mats


def _build_section(stage, rng, xs, H, mpu):
    """지형 네 가장자리에서 바닥까지 내려오는 벽: 탄 표토 → 흙(경계 구불구불) → 암반. 보기용 (충돌체 · 라벨 없음)."""
    for p in (SECTION_ROOT, SECTION_LOOKS):
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)
    UsdGeom.Xform.Define(stage, SECTION_ROOT)
    mats = _section_materials(stage)
    u = 1.0 / mpu
    base_z = float(H.min()) - SECTION_BASE_M
    n = len(xs)
    sides = {"South": (xs, np.full(n, -HALF_M), H[0, :]), "North": (xs, np.full(n, HALF_M), H[-1, :]),
             "West": (np.full(n, -HALF_M), xs, H[:, 0]), "East": (np.full(n, HALF_M), xs, H[:, -1])}
    i = np.arange(n - 1)
    for name, (ex, ey, h) in sides.items():
        wob = _waves1d(rng, xs, (1.5, 5.0), 4)
        z_rows = [h, h - TOPSOIL_M, np.maximum(h - SOIL_M * (1 + 0.3 * wob), base_z + 0.2), np.full(n, base_z)]
        pts = np.concatenate([np.stack([ex, ey, z], axis=1) for z in z_rows]) * u
        quads = np.concatenate([np.stack([l * n + i, l * n + i + 1, (l + 1) * n + i + 1, (l + 1) * n + i], axis=1)
                                for l in range(3)])           # 층(l)마다 n-1개 면, 층 순서대로
        mesh = UsdGeom.Mesh.Define(stage, f"{SECTION_ROOT}/{name}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads), 4, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.ravel().astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)                          # 감김 방향과 무관하게 바깥에서 보이게
        mesh.CreateExtentAttr([Gf.Vec3f(*pts.min(axis=0).tolist()), Gf.Vec3f(*pts.max(axis=0).tolist())])
        for l, layer in enumerate(("Topsoil", "Soil", "Bedrock")):
            faces = np.arange(l * (n - 1), (l + 1) * (n - 1), dtype=np.int32)
            sub = UsdGeom.Subset.CreateGeomSubset(mesh, layer, UsdGeom.Tokens.face, Vt.IntArray.FromNumpy(faces),
                                                  UsdShade.Tokens.materialBind, UsdGeom.Tokens.nonOverlapping)
            UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(mats[layer])
    return base_z


# ---------------- 나무·통나무·그루터기·잔불 (create_random_world.py 에서 복사) ----------------
def _grad_at(H, x, y, e=0.3):
    return ((_height_at(H, x + e, y) - _height_at(H, x - e, y)) / (2 * e),
            (_height_at(H, x, y + e) - _height_at(H, x, y - e)) / (2 * e))


def _tilt_deg(H, x, y):
    """물체 Z축을 지면 법선에 맞추는 (rx, ry). xformOp 순서 translate → rotateXYZ(tilt) → rotateZ(yaw)."""
    gx, gy = _grad_at(H, x, y)
    return math.degrees(math.atan(gy)), -math.degrees(math.atan(gx))


def _xform(stage, path, u, t=(0, 0, 0), tilt=(0, 0), yaw=0.0, scale=None):
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*[v * u for v in t]))
    if tilt != (0, 0):
        xf.AddRotateXYZOp().Set(Gf.Vec3f(float(tilt[0]), float(tilt[1]), 0.0))
    if yaw:
        xf.AddRotateZOp().Set(float(yaw))
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*scale))
    return xf


def _place_gprim(gprim, u, t=(0, 0, 0), rot=None, scale=None):
    """Cylinder·Sphere·Capsule 같은 기본 도형의 로컬 배치 (m)."""
    gprim.AddTranslateOp().Set(Gf.Vec3d(*[v * u for v in t]))
    if rot is not None:
        gprim.AddRotateXYZOp().Set(Gf.Vec3f(*rot))
    if scale is not None:
        gprim.AddScaleOp().Set(Gf.Vec3f(*scale))


def _place(rng, placed, kind, n, r_range, gap, H, slope, curv=None, max_slope=None, tries=6000):
    """kind 물체 n개 위치 뽑기. placed(바위 포함)의 다른 물체와 r + r' + gap, 나무끼리는 TREE_GAP_M 이상."""
    out, t = [], 0
    sx, sy = _spawn_xy()
    curv_hi = np.quantile(curv, 0.9) if curv is not None else None
    while len(out) < n and t < tries:
        t += 1
        r = rng.uniform(*r_range)
        lim = HALF_M - EDGE_M - r
        x, y = rng.uniform(-lim, lim), rng.uniform(-lim, lim)
        if math.hypot(x - sx, y - sy) < SPAWN_CLEAR_M + r:
            continue
        ok = True
        for q in placed + out:
            need = TREE_GAP_M if (kind == "tree" and q["kind"] == "tree") else r + q["r"] + gap
            if math.hypot(x - q["x"], y - q["y"]) < need:
                ok = False
                break
        if not ok:
            continue
        if max_slope is not None and _slope_at(slope, x, y) > max_slope:
            continue
        if curv is not None and curv_hi > 0:
            c = _slope_at(curv, x, y)
            if rng.random() > 0.35 + 0.65 * min(max(c / curv_hi, 0.0), 1.0):
                continue                                          # 오목한 곳(낙엽 쌓인 곳)일수록 잘 뽑힘
        out.append({"kind": kind, "x": x, "y": y, "r": r})
    if len(out) < n:
        print(f"[terrain] WARN: {kind} {len(out)}/{n}개만 배치 (간격·경사 조건 완화 필요)")
    placed.extend(out)
    return out


def _build_tree(stage, path, rng, x, y, z, u, mats, phys, snag):
    """소나무(주황 수피 + 아래쪽 그을림 + 납작한 잎뭉치) 또는 탄 나무(검은 줄기, 부러진 끝). 충돌은 줄기만."""
    height = rng.uniform(3.0, 5.5) if snag else rng.uniform(6.0, 9.0)
    radius = rng.uniform(0.10, 0.17)
    lean = (rng.uniform(-4, 4), rng.uniform(-4, 4))
    root = _xform(stage, path, u, (x, y, z - 0.05), lean, rng.uniform(0, 360))
    trunk = UsdGeom.Cylinder.Define(stage, f"{path}/Trunk")
    trunk.CreateRadiusAttr(radius * u)
    trunk.CreateHeightAttr(height * u)
    _place_gprim(trunk, u, (0, 0, height / 2))
    _bind(trunk.GetPrim(), mats["snag"] if snag else mats["bark"])
    _collider(trunk.GetPrim())
    _bind_physics(trunk.GetPrim(), phys)
    char_h = height * rng.uniform(0.6, 1.0) if snag else rng.uniform(1.0, 2.5)
    char = UsdGeom.Cylinder.Define(stage, f"{path}/Char")
    char.CreateRadiusAttr(radius * 1.06 * u)
    char.CreateHeightAttr(char_h * u)
    _place_gprim(char, u, (0, 0, char_h / 2))
    _bind(char.GetPrim(), mats["char"])
    n_br = rng.randint(2, 4) if snag else rng.randint(3, 6)
    for k in range(n_br):                                         # 가지: 줄기에서 비스듬히
        bl = rng.uniform(0.5, 1.2) if snag else rng.uniform(0.8, 1.8)
        hz = rng.uniform(0.45, 0.9) * height
        ang, up = rng.uniform(0, 360), rng.uniform(50, 75)
        br = UsdGeom.Cylinder.Define(stage, f"{path}/Branch_{k}")
        br.CreateRadiusAttr(radius * 0.3 * u)
        br.CreateHeightAttr(bl * u)
        ox, oy = math.cos(math.radians(ang)) * bl / 2 * math.sin(math.radians(up)), \
            math.sin(math.radians(ang)) * bl / 2 * math.sin(math.radians(up))
        _place_gprim(br, u, (ox, oy, hz + bl / 2 * math.cos(math.radians(up))), rot=(0, up, ang))
        _bind(br.GetPrim(), mats["snag"] if snag else mats["bark"])
    if not snag:
        for k in range(rng.randint(5, 8)):                        # 수관: 위쪽에 납작한 잎뭉치 여러 개
            cr = rng.uniform(0.6, 1.1)
            hz = height - rng.uniform(0.0, 2.6)
            ang, off = rng.uniform(0, 2 * math.pi), rng.uniform(0.0, 1.3)
            sp = UsdGeom.Sphere.Define(stage, f"{path}/Crown_{k}")
            sp.CreateRadiusAttr(cr * u)
            _place_gprim(sp, u, (off * math.cos(ang), off * math.sin(ang), hz), scale=(1.0, 1.0, 0.45))
            _bind(sp.GetPrim(), mats["needle" if k % 2 else "needle2"])
    return root, height


def _build_log(stage, path, rng, x, y, H, u, mat, phys, length):
    """쓰러진 통나무 (길이 = 배치 반경 × 2): 오르막과 수직(등고선 방향 ±23°)으로 눕히고 지면 경사에 맞춤."""
    radius = rng.uniform(0.12, 0.18)
    gx, gy = _grad_at(H, x, y)
    contour = math.degrees(math.atan2(gx, -gy)) if math.hypot(gx, gy) > 1e-3 else 0.0   # 경사 직각 방향
    yaw = contour + rng.uniform(-23, 23)
    root = _xform(stage, path, u, (x, y, _height_at(H, x, y) + radius * 0.7), _tilt_deg(H, x, y), yaw)
    cap = UsdGeom.Capsule.Define(stage, f"{path}/Body")
    cap.CreateAxisAttr("X")
    cap.CreateRadiusAttr(radius * u)
    cap.CreateHeightAttr((length - 2 * radius) * u)
    _bind(cap.GetPrim(), mat)
    _collider(cap.GetPrim())
    _bind_physics(cap.GetPrim(), phys)
    return root, {"length_m": round(length, 2), "radius_m": round(radius, 3), "yaw_deg": round(yaw, 1)}


def _build_stump(stage, path, rng, x, y, z, u, mats, phys):
    h, r = rng.uniform(0.3, 0.6), rng.uniform(0.18, 0.28)
    root = _xform(stage, path, u, (x, y, z - 0.08), yaw=rng.uniform(0, 360))
    cyl = UsdGeom.Cylinder.Define(stage, f"{path}/Body")
    cyl.CreateRadiusAttr(r * u)
    cyl.CreateHeightAttr(h * u)
    _place_gprim(cyl, u, (0, 0, h / 2))
    _bind(cyl.GetPrim(), mats["stump"])
    _collider(cyl.GetPrim())
    _bind_physics(cyl.GetPrim(), phys)
    top = UsdGeom.Cylinder.Define(stage, f"{path}/CharTop")        # 윗면 그을림
    top.CreateRadiusAttr(r * 1.01 * u)
    top.CreateHeightAttr(0.04 * u)
    _place_gprim(top, u, (0, 0, h))
    _bind(top.GetPrim(), mats["char"])
    return root, {"height_m": round(h, 2), "radius_m": round(r, 2)}


def _build_ember(stage, path, rng, x, y, H, u, mats):
    """create_embers.py 와 같은 형상: 지름 15 cm 납작한 캡슐, 발광 재질, 충돌 없음. 지면 경사에 맞춰 눕힘."""
    thickness = rng.uniform(*EMBER_THICKNESS_M)
    r, mid = EMBER_DIAMETER_M / 2, 0.02
    z = _height_at(H, x, y)
    root = _xform(stage, path, u, (x, y, z), _tilt_deg(H, x, y), rng.uniform(-180, 180))
    cap = UsdGeom.Capsule.Define(stage, f"{path}/Disc")
    cap.CreateAxisAttr("Z")
    cap.CreateRadiusAttr(r * u)
    cap.CreateHeightAttr(mid * u)
    _place_gprim(cap, u, (0, 0, thickness / 2 + 0.005), scale=(1, 1, thickness / (mid + 2 * r)))
    _bind(cap.GetPrim(), mats[rng.randrange(len(mats))])
    return root, thickness, z


def _build_objects(stage, H, slope, curv, rocks, mpu, phys):
    """잔불 → 나무 → 통나무 → 그루터기 순 배치 (바위와 겹치지 않게). GT dict 반환."""
    if stage.GetPrimAtPath(OBJ_ROOT).IsValid():
        stage.RemovePrim(OBJ_ROOT)
    UsdGeom.Xform.Define(stage, OBJ_ROOT)
    for g in ("Trees", "Logs", "Stumps", "Embers"):
        UsdGeom.Xform.Define(stage, f"{OBJ_ROOT}/{g}")
    u = 1.0 / mpu
    rng = random.Random(SEED + OBJ_SEED_OFFSET)
    temp_rng = random.Random(SEED + OBJ_SEED_OFFSET + 1)
    mats = {k: _preview_mat(stage, f"{LOOKS_ROOT}/{k}", c, 0.95) for k, c in OBJ_COLORS.items()}
    glow = [_preview_mat(stage, f"{LOOKS_ROOT}/GlowHot", (1.0, 0.45, 0.1), 0.6, (1.0, 0.45, 0.08)),
            _preview_mat(stage, f"{LOOKS_ROOT}/GlowMid", (1.0, 0.3, 0.05), 0.6, (1.0, 0.28, 0.03)),
            _preview_mat(stage, f"{LOOKS_ROOT}/GlowDeep", (0.8, 0.12, 0.02), 0.6, (0.85, 0.1, 0.01))]

    placed = [{"kind": "rock", "x": q["x"], "y": q["y"], "r": q["radius_m"]} for q in rocks]
    embers = _place(rng, placed, "ember", N_EMBERS, (0.08, 0.08), 2.0, H, slope, curv=curv)
    trees = _place(rng, placed, "tree", N_TREES, (0.3, 0.3), 1.2, H, slope, max_slope=TREE_MAX_SLOPE_DEG)
    logs = _place(rng, placed, "log", N_LOGS, (LOG_LENGTH_M[0] / 2, LOG_LENGTH_M[1] / 2), 0.5, H, slope,
                  max_slope=LOG_MAX_SLOPE_DEG)
    stumps = _place(rng, placed, "stump", N_STUMPS, (0.3, 0.3), 1.0, H, slope)

    gt = {"embers": [], "trees": [], "logs": [], "stumps": []}
    for k, q in enumerate(embers):
        path = f"{OBJ_ROOT}/Embers/Ember_{k:02d}"
        root, thick, z = _build_ember(stage, path, rng, q["x"], q["y"], H, u, glow)
        temp = temp_rng.randint(*EMBER_TEMP_C)
        _label(root.GetPrim(), "exposed_ember", temp)
        gt["embers"].append({"id": f"Ember_{k:02d}", "prim_path": path, "x": round(q["x"], 3), "y": round(q["y"], 3),
                             "z": round(z + thick / 2, 3), "radius_m": EMBER_DIAMETER_M / 2,
                             "thickness_m": round(thick, 3), "temp_c": temp})
    for k, q in enumerate(trees):
        snag = rng.random() < SNAG_RATIO
        path = f"{OBJ_ROOT}/Trees/Tree_{k:02d}"
        z = _height_at(H, q["x"], q["y"])
        root, height = _build_tree(stage, path, rng, q["x"], q["y"], z, u, mats, phys["tree"], snag)
        _label(root.GetPrim(), "tree", TEMPS_C["tree"])
        gt["trees"].append({"id": f"Tree_{k:02d}", "x": round(q["x"], 3), "y": round(q["y"], 3), "z": round(z, 3),
                            "type": "snag" if snag else "pine", "height_m": round(height, 2)})
    for k, q in enumerate(logs):
        path = f"{OBJ_ROOT}/Logs/Log_{k:02d}"
        root, info = _build_log(stage, path, rng, q["x"], q["y"], H, u, mats["log"], phys["log"], 2 * q["r"])
        _label(root.GetPrim(), "log", TEMPS_C["log"])
        gt["logs"].append({"id": f"Log_{k:02d}", "x": round(q["x"], 3), "y": round(q["y"], 3), **info})
    for k, q in enumerate(stumps):
        path = f"{OBJ_ROOT}/Stumps/Stump_{k:02d}"
        root, info = _build_stump(stage, path, rng, q["x"], q["y"], _height_at(H, q["x"], q["y"]), u, mats, phys["stump"])
        _label(root.GetPrim(), "stump", TEMPS_C["stump"])
        gt["stumps"].append({"id": f"Stump_{k:02d}", "x": round(q["x"], 3), "y": round(q["y"], 3), **info})
    return gt


def main():
    stage = omni.usd.get_context().get_stage()
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    rng = random.Random(SEED)
    xs, X, Y = _grid()
    preset = PRESET_NAMES[TERRAIN_PRESET]
    if TERRAIN_PRESET == 0:
        H, slope, gx, gy, info = _heightfield(rng, X, Y)           # 기존 산비탈 (결과 동일)
        info = {"preset": preset, **info}
    else:
        H, slope, gx, gy, info = _preset_heightfield(rng, X, Y, preset)
    char_field = _waves(rng, X, Y, CHAR_WAVELEN_M, 8)
    char_mask = char_field >= np.quantile(char_field, 1.0 - CHAR_RATIO)
    curv = _curvature(H)
    cat = _ground_categories(curv, char_mask)

    if stage.GetPrimAtPath(LOOKS_ROOT).IsValid():
        stage.RemovePrim(LOOKS_ROOT)
    UsdGeom.Scope.Define(stage, LOOKS_ROOT)
    looks = {k: _ground_material(stage, f"{LOOKS_ROOT}/Ground{k}", tint, rot) for k, (tint, rot) in GROUND_LOOKS.items()}
    phys = {"ground": _physics_mat(stage, f"{LOOKS_ROOT}/PhysGround", *GROUND_FRICTION[GROUND_STATE])}
    phys.update({k: _physics_mat(stage, f"{LOOKS_ROOT}/Phys_{k}", *v) for k, v in OBJECT_FRICTION.items()})

    n_tri, cat_counts = _build_terrain(stage, X, Y, H, gx, gy, cat, mpu, looks, phys["ground"])
    rocks = _place_rocks(stage, rng, H, slope, mpu, phys["rock"])
    base_z = _build_section(stage, rng, xs, H, mpu)
    gt = _build_objects(stage, H, slope, curv, rocks, mpu, phys)
    for p in DEACTIVATE_PATHS:
        prim = stage.GetPrimAtPath(p)
        if prim.IsValid() and prim.IsActive():
            prim.SetActive(False)
            print(f"[terrain] 비활성화: {p} (복구: stage.GetPrimAtPath('{p}').SetActive(True))")

    sx, sy = _spawn_xy()
    np.save(OUT_DIR / HEIGHT_FILE, H.astype(np.float32))
    meta = {"frame": "map", "unit": "m", "seed": SEED, "file": HEIGHT_FILE,
            "origin_x": -HALF_M, "origin_y": -HALF_M, "resolution": GRID_M, "shape": list(H.shape),
            "index": "H[iy, ix], x = origin_x + ix*resolution, y = origin_y + iy*resolution",
            "slope_axis": SLOPE_AXIS if TERRAIN_PRESET == 0 else "+X", **info, "section_base_z": round(base_z, 3),
            "local_slope_max_deg": round(float(slope.max()), 2),
            "spawn_xyz": [sx, sy, round(_height_at(H, sx, sy), 3)], "ground_state": GROUND_STATE,
            "ground_friction": GROUND_FRICTION[GROUND_STATE], "ground_looks_cells": cat_counts, "rocks": rocks}
    (OUT_DIR / META_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    GT_DIR.mkdir(parents=True, exist_ok=True)
    spawn = meta["spawn_xyz"]
    gt_rocks = [{"id": q["name"], "x": q["x"], "y": q["y"], "radius_m": q["radius_m"]} for q in rocks]
    files = {
        "world_gt.json": {"frame": "map", "unit": "m", "seed": SEED, "preset": preset, "temps_c": TEMPS_C,
                          "spawn_xyz": spawn, **gt, "rocks": gt_rocks},
        "embers_gt.json": {"frame": "map", "unit": "m", "seed": SEED, "preset": preset, "label": "exposed_ember",
                           "temp_range_c": list(EMBER_TEMP_C), "embers": gt["embers"]},
        "trees_gt.json": {"frame": "map", "unit": "m", "seed": SEED, "preset": preset, "label": "tree",
                          "asset": "procedural", "collision": "trunk", "trees": gt["trees"]},
    }
    for name, data in files.items():
        (GT_DIR / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    main_zone = slope >= 1.0
    print(f"[terrain] 완료: 프리셋 {TERRAIN_PRESET} '{preset}', {TERRAIN_PATH} 삼각형 {n_tri}개, 바닥 셀 {cat_counts}, "
          f"바위 {len(rocks)}개 (seed {SEED})")
    print(f"[terrain] 잔불 {len(gt['embers'])} · 나무 {len(gt['trees'])} · 통나무 {len(gt['logs'])} · 그루터기 {len(gt['stumps'])}, "
          f"지면 {GROUND_STATE} μ={GROUND_FRICTION[GROUND_STATE]}, 시맨틱 온도 {TEMPS_C}")
    if TERRAIN_PRESET == 0:
        lo, hi = info["slope_deg_range"]
        print(f"[terrain] 오르막 {SLOPE_AXIS}, 주 경사 {lo:.1f}~{hi:.1f}°(좌우 {SLOPE_SIDE_DEG[0]}→{SLOPE_SIDE_DEG[1]}° + 물결), 높이 {H.min():.2f} ~ {H.max():.2f} m, "
              f"국소 경사 최대 {slope.max():.1f}° · 경사 구간 평균 {slope[main_zone].mean():.1f}°, 변칙 강도 k={info['irregularity_k']}")
        print(f"[terrain] 완만한 턱 s={info['benches_s_m']} m, 골·능선 {len(info['gullies'])}개, 옆면 단면 바닥 z={base_z:.2f} m")
    else:
        print(f"[terrain] 높이 {H.min():.2f} ~ {H.max():.2f} m, 국소 경사 최대 {slope.max():.1f}° · 경사 구간 평균 "
              f"{slope[main_zone].mean():.1f}°, 높이 배율 {info['height_scale']} (1 미만 = 상한 맞추려고 낮춤), "
              f"옆면 단면 바닥 z={base_z:.2f} m")
    print(f"[terrain] 추천 스폰 (아래쪽 평지 턱): ({sx}, {sy}, {meta['spawn_xyz'][2]}) → spot_goto.py SPAWN_XYZ")
    print(f"[terrain] 저장: {OUT_DIR / HEIGHT_FILE}, {OUT_DIR / META_FILE}, {GT_DIR}/{{world,embers,trees}}_gt.json. "
          "확인 후 File > Save As (예: BurntForestFloor_rough.usd)")


main()
