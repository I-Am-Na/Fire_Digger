"""산비탈 월드 생성(random_world.py 지형 형태 기반): 둔덕·오목지·골짜기 경사면 + 좌우 경사 차이 + 소나무·탄 나무·통나무·그루터기·바위 노두·잔불. seed 고정, Script Editor 실행(Stop 상태).
시맨틱: class(exposed_ember·ground·tree·rock·log·stump) + temperature 라벨(TEMPS_C, 잔불 220~380°C) — INTERFACE_SPEC 1.2/2.2. log·stump 는 추가 클래스(스펙 반영 필요).
물리: 지면 마찰(GROUND_STATE)·물체별 마찰 재질(physics purpose 바인딩), 나무 줄기·통나무·그루터기·바위 정적 충돌체, 잔불 충돌 없음. 국소 경사 ≤ SLOPE_MAX_DEG, 스폰 평탄 패드.
출력: isaac_sim/random_world/{world_gt,embers_gt,trees_gt,terrain_meta}.json + terrain_height.npy (map 좌표 −10~10 m). 기존 평지·험지 물체는 비활성화만 함.
원본 random_world.py·view_map.py 는 바꾸지 않음(지형 식 _h 만 옮겨 씀).
"""

import json
import math
import random
from pathlib import Path

import numpy as np
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

# ---------------- 기본 ----------------
SEED = 0                              # 같은 seed = 같은 월드
HALF_M = 10.0                         # 맵 x·y −10~10 m (map 좌표)
GRID_M = 0.1                          # 지형 정점 간격
SPAWN_XY = (-8.0, -8.0)               # random_world 시작점 (2, 2) → map 좌표
ROOT = "/World/RandomWorld"
OUT_DIR = Path.home() / "rokey3_ws/Fire_Digger/isaac_sim/random_world"
TEX_DIR = Path.home() / ("rokey3_ws/Fire_Digger/isaac_sim/ground-burnt-forest-floor-ash-charred-litter_material/"
                         "ground-burnt-forest-floor-ash-charred-litter/Textures")
TEX_NAME = "T_ground-burnt-forest-floor-ash-charred-litter_{}.png"
DEACTIVATE_PATHS = ["/World/ForestFloor", "/World/Trees", "/World/Embers",
                    "/World/RoughTerrain", "/World/Rocks", "/World/TerrainSection", "/World/RoughWorld",
                    "/World/PostFireWorld", "/World/PostFireSmoke"]

# ---------------- 지형 (오르막 +Y) ----------------
SIDE_DEG = (11.0, 18.0)               # 기준 경사: 서쪽(x=−10) 완만 → 동쪽(x=+10) 가파름 (좌우 경사 차이)
AMP = 0.5                             # 둔덕·골 기복 배율 (random_world 채택값). 경사 상한을 넘으면 자동으로 줄임
FLAT_BOTTOM_M = 2.5                   # 아래쪽(y=−10) 평탄 띠 폭 (스폰)
TRANSITION_M = 2.0                    # 평탄 → 경사 전환 폭
SLOPE_MAX_DEG = 23.0                  # 국소 경사 상한 (Spot 30° 스펙, 젖은 낙엽 마진)
PAD_RADIUS_M, PAD_TRANSITION_M = 1.5, 1.5
TERRAIN_TRIES = 20

# ---------------- 바닥 질감 ----------------
TILE_M = 1.5                          # 텍스처 한 장이 덮는 크기 (원본 1 m 타일). 작을수록 세밀
GROUND_LOOKS = {                      # 이름: (diffuse_tint, 텍스처 회전°) — 회전을 달리해 반복 무늬를 숨김
    "Base": ((1.0, 1.0, 1.0), 0.0),
    "Litter": ((1.15, 0.80, 0.55), 37.0),     # 오목한 곳에 쌓인 마른 솔잎·낙엽 (주황 갈색)
    "Charred": ((0.22, 0.20, 0.19), 71.0),    # 탄 얼룩
    "Ash": ((0.80, 0.78, 0.74), 113.0),       # 볼록한 곳의 재·마른 흙
}
CHAR_RATIO = 0.22                     # 탄 얼룩 면적 비율
LITTER_Q, ASH_Q = 0.72, 0.22          # 곡률 분위수: 위 28% 오목 → 낙엽, 아래 22% 볼록 → 재

# ---------------- 물체 개수·크기 ----------------
N_EMBERS = 8
N_TREES, SNAG_RATIO = 12, 0.4         # 나무 12그루 중 40%는 수관 없는 탄 나무
TREE_GAP_M = 4.5                      # 나무끼리 최소 간격
N_LOGS, N_OUTCROPS, N_STUMPS, N_PEBBLES = 3, 5, 4, 30
SPAWN_CLEAR_M = 2.5                   # 스폰 주변 빈 반경
EDGE_M = 0.8                          # 맵 가장자리 여백
EMBER_DIAMETER_M, EMBER_THICKNESS_M, EMBER_TEMP_C = 0.15, (0.03, 0.05), (220, 380)

# ---------------- 시맨틱 온도 (°C) ----------------
TEMPS_C = {"ground": 20, "tree": 40, "rock": 50, "log": 35, "stump": 25}

# ---------------- 물리 (random_world.py PHYSICS 시작값) ----------------
GROUND_STATE = "dry_soil_ash"         # "dry_soil_ash" | "dry_litter" | "wet_litter"
GROUND_FRICTION = {"dry_soil_ash": (0.8, 0.7), "dry_litter": (0.6, 0.5), "wet_litter": (0.38, 0.32)}
OBJECT_FRICTION = {"rock": (0.8, 0.7), "log": (0.5, 0.4), "stump": (0.6, 0.5), "tree": (0.6, 0.5)}
FRICTION_COMBINE = "average"          # PhysX 기본. "multiply" 는 Spot 발 마찰을 1.0 으로 확인한 뒤에만

COLORS = {"bark": (0.50, 0.27, 0.13), "char": (0.045, 0.04, 0.035), "needle": (0.15, 0.24, 0.11),
          "needle2": (0.20, 0.30, 0.14), "snag": (0.08, 0.07, 0.06), "log": (0.16, 0.12, 0.09),
          "stump": (0.20, 0.14, 0.09), "rock": [(0.52, 0.51, 0.48), (0.60, 0.59, 0.56), (0.44, 0.43, 0.41)],
          "topsoil": (0.10, 0.08, 0.07), "soil": (0.42, 0.29, 0.18), "bedrock": (0.50, 0.49, 0.46)}


# ======================= 공용 =======================
def _apply_label(prim, label, instance_name="class"):
    try:
        from isaacsim.core.utils.semantics import add_labels
        add_labels(prim, [label], instance_name=instance_name)
    except ImportError:  # 구버전 호환
        from isaacsim.core.utils.semantics import add_update_semantics
        add_update_semantics(prim, label, type_label=instance_name)


def _label(prim, cls, temp_c):
    _apply_label(prim, cls)
    _apply_label(prim, str(int(temp_c)), instance_name="temperature")


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _waves(rng, X, Y, wavelen, n):
    f = np.zeros_like(X)
    for _ in range(n):
        lam, ang, ph = rng.uniform(*wavelen), rng.uniform(0, 2 * math.pi), rng.uniform(0, 2 * math.pi)
        f += np.cos(2 * math.pi / lam * (math.cos(ang) * X + math.sin(ang) * Y) + ph)
    return f / np.abs(f).max()


def _slope_deg(H):
    gy, gx = np.gradient(H, GRID_M)
    return np.degrees(np.arctan(np.hypot(gx, gy))), gx, gy


def _height_at(H, x, y):
    fx, fy = (x + HALF_M) / GRID_M, (y + HALF_M) / GRID_M
    n = H.shape[0] - 1
    ix, iy = min(max(int(fx), 0), n - 1), min(max(int(fy), 0), n - 1)
    tx, ty = min(max(fx - ix, 0.0), 1.0), min(max(fy - iy, 0.0), 1.0)
    return float((H[iy, ix] * (1 - tx) + H[iy, ix + 1] * tx) * (1 - ty)
                 + (H[iy + 1, ix] * (1 - tx) + H[iy + 1, ix + 1] * tx) * ty)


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


# ======================= 지형 =======================
def _h(U, V, p):
    """random_world.py 의 지형 식 (U, V: 0~20 m 좌표). 넓은 굴곡 + 구불구불한 골짜기 1개 + 둔덕·오목지 4개."""
    g = U - p["gully_x"] - 1.6 * np.sin(V * 0.35 + p["gully_ph"])
    h = (0.35 * np.sin(0.7 * U + p["ph1"]) * np.cos(0.55 * V + p["ph2"])
         + 0.22 * np.sin(0.9 * U + 0.5 * V + p["ph3"])
         - 0.75 * np.exp(-g * g / 4.5))
    for cx, cy, a, w in p["mounds"]:
        h += a * np.exp(-((U - cx) ** 2 + (V - cy) ** 2) / w)
    return h


def _sample_params(rng):
    tau = 2 * math.pi
    return {"ph1": rng.uniform(0, tau), "ph2": rng.uniform(0, tau), "ph3": rng.uniform(0, tau),
            "gully_ph": rng.uniform(0, tau), "gully_x": rng.uniform(6, 14),
            "mounds": [(rng.uniform(2, 18), rng.uniform(2, 18), rng.choice([1, -1]) * rng.uniform(0.3, 0.6),
                        rng.uniform(6, 9)) for _ in range(4)]}


def _uphill_profile(V):
    """오르막 거리 F(V): 아래쪽 평탄 띠(0) → 기울기 1. 높이 = tan(경사) × F."""
    v = np.arange(-1.0, 2 * HALF_M + 1.0, 0.02)
    w = _smoothstep((v - FLAT_BOTTOM_M) / TRANSITION_M)
    F = np.concatenate([[0.0], np.cumsum((w[1:] + w[:-1]) / 2 * 0.02)])
    return np.interp(V, v, F)


def _heightfield(rng, X, Y):
    """기준 경사(서→동 SIDE_DEG) + AMP × 둔덕·골 → 스폰 패드 평탄화. 국소 경사가 상한을 넘으면 AMP 를 줄이고,
    그래도 넘으면 둔덕 배치를 다시 뽑는다."""
    U, V = X + HALF_M, Y + HALF_M
    base_deg = SIDE_DEG[0] + (SIDE_DEG[1] - SIDE_DEG[0]) * U / (2 * HALF_M)
    base = np.tan(np.radians(base_deg)) * _uphill_profile(V)
    sx, sy = SPAWN_XY
    pad = 1.0 - _smoothstep((np.hypot(X - sx, Y - sy) - PAD_RADIUS_M) / PAD_TRANSITION_M)
    bump_mask = _smoothstep((V - 0.5) / 2.0)                    # 맨 아래 가장자리는 기복 약하게
    for attempt in range(TERRAIN_TRIES):
        p = _sample_params(rng)
        bump = _h(U, V, p) * bump_mask
        amp = AMP
        for _ in range(12):
            G = base + amp * bump
            G = G * (1 - pad) + _height_at(G, sx, sy) * pad
            G -= _height_at(G, sx, sy)
            slope, gx, gy = _slope_deg(G)
            if slope.max() <= SLOPE_MAX_DEG:
                return G, slope, gx, gy, {"terrain_params": _round(p), "amp": round(amp, 3), "attempt": attempt}
            amp *= 0.92
            if amp < 0.6 * AMP:
                break
    raise RuntimeError("경사 상한을 만족하는 지형을 못 찾음: SIDE_DEG 또는 AMP 를 낮추세요")


def _round(p):
    return {k: (round(v, 3) if isinstance(v, float) else [[round(float(a), 3) for a in m] for m in v])
            for k, v in p.items()}


def _curvature(H):
    """라플라시안 (+ 오목, − 볼록), 잔굴곡을 줄이려고 0.5 m 평균 후 계산."""
    k = 5
    Hp = np.pad(H, k, mode="edge")
    S = np.zeros_like(H)
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            S += Hp[k + dy:k + dy + H.shape[0], k + dx:k + dx + H.shape[1]]
    S /= (2 * k + 1) ** 2
    gy, gx = np.gradient(S, GRID_M)
    return np.gradient(gx, GRID_M, axis=1) + np.gradient(gy, GRID_M, axis=0)


def _ground_categories(rng, X, Y, curv):
    """정점별 바닥 종류: 0 Base, 1 Litter(오목), 2 Charred(얼룩), 3 Ash(볼록). 우선순위 Charred > Litter > Ash."""
    cat = np.zeros(X.shape, np.int8)
    cat[curv <= np.quantile(curv, ASH_Q)] = 3
    cat[curv >= np.quantile(curv, LITTER_Q)] = 1
    char = _waves(rng, X, Y, (3.0, 6.0), 8) + 0.35 * _waves(rng, X, Y, (1.0, 2.0), 6)
    cat[char >= np.quantile(char, 1.0 - CHAR_RATIO)] = 2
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


def _build_terrain(stage, X, Y, H, gx, gy, cat, u, looks):
    path = f"{ROOT}/Terrain"
    n = H.shape[0]
    pts = np.stack([X.ravel() * u, Y.ravel() * u, H.ravel() * u], axis=1)
    nrm = np.stack([-gx.ravel(), -gy.ravel(), np.ones(H.size)], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    st = np.stack([(X.ravel() + HALF_M) / TILE_M, (Y.ravel() + HALF_M) / TILE_M], axis=1)   # 1 UV = TILE_M m
    i = np.arange(n - 1)
    a = (i[None, :] + i[:, None] * n).ravel()                    # 셀 순서 = iy*(n-1)+ix
    idx = np.stack([a, a + 1, a + n + 1, a, a + n + 1, a + n], axis=1).ravel()
    mesh = UsdGeom.Mesh.Define(stage, path)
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
    _bind(prim, looks["Base"])
    cell = cat[:-1, :-1].ravel()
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
    return prim, counts


def _build_section(stage, rng, xs, H, u, mats):
    """네 가장자리 단면: 탄 표토 → 흙(경계 구불구불) → 암반. 보기용 (충돌·라벨 없음)."""
    UsdGeom.Xform.Define(stage, f"{ROOT}/Section")
    base_z = float(H.min()) - 2.5
    n = len(xs)
    sides = {"South": (xs, np.full(n, -HALF_M), H[0, :]), "North": (xs, np.full(n, HALF_M), H[-1, :]),
             "West": (np.full(n, -HALF_M), xs, H[:, 0]), "East": (np.full(n, HALF_M), xs, H[:, -1])}
    i = np.arange(n - 1)
    for name, (ex, ey, h) in sides.items():
        wob = np.zeros(n)
        for _ in range(4):
            wob += np.cos(2 * math.pi / rng.uniform(1.5, 5.0) * xs + rng.uniform(0, 2 * math.pi))
        wob /= np.abs(wob).max()
        z_rows = [h, h - 0.15, np.maximum(h - 1.0 * (1 + 0.35 * wob), base_z + 0.3), np.full(n, base_z)]
        pts = np.concatenate([np.stack([ex, ey, z], axis=1) for z in z_rows]) * u
        quads = np.concatenate([np.stack([l * n + i, l * n + i + 1, (l + 1) * n + i + 1, (l + 1) * n + i], axis=1)
                                for l in range(3)])
        mesh = UsdGeom.Mesh.Define(stage, f"{ROOT}/Section/{name}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads), 4, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.ravel().astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateExtentAttr([Gf.Vec3f(*pts.min(axis=0).tolist()), Gf.Vec3f(*pts.max(axis=0).tolist())])
        for l, layer in enumerate(("topsoil", "soil", "bedrock")):
            faces = np.arange(l * (n - 1), (l + 1) * (n - 1), dtype=np.int32)
            sub = UsdGeom.Subset.CreateGeomSubset(mesh, layer, UsdGeom.Tokens.face, Vt.IntArray.FromNumpy(faces),
                                                  UsdShade.Tokens.materialBind, UsdGeom.Tokens.nonOverlapping)
            _bind(sub.GetPrim(), mats[layer])
    return base_z


# ======================= 배치 =======================
def _place(rng, placed, kind, n, r_range, gap, H, slope, curv=None, max_slope=None, tries=6000):
    """kind 물체 n개 위치 뽑기. placed 의 다른 물체와 r + r' + gap, 나무끼리는 TREE_GAP_M 이상."""
    out, t = [], 0
    curv_hi = np.quantile(curv, 0.9) if curv is not None else None
    while len(out) < n and t < tries:
        t += 1
        r = rng.uniform(*r_range)
        lim = HALF_M - EDGE_M - r
        x, y = rng.uniform(-lim, lim), rng.uniform(-lim, lim)
        if math.hypot(x - SPAWN_XY[0], y - SPAWN_XY[1]) < SPAWN_CLEAR_M + r:
            continue
        ok = True
        for q in placed + out:
            need = TREE_GAP_M if (kind == "tree" and q["kind"] == "tree") else r + q["r"] + gap
            if math.hypot(x - q["x"], y - q["y"]) < need:
                ok = False
                break
        if not ok:
            continue
        ix = min(max(int(round((x + HALF_M) / GRID_M)), 0), H.shape[1] - 1)
        iy = min(max(int(round((y + HALF_M) / GRID_M)), 0), H.shape[0] - 1)
        if max_slope is not None and slope[iy, ix] > max_slope:
            continue
        if curv is not None and rng.random() > 0.35 + 0.65 * min(max(curv[iy, ix] / curv_hi, 0.0), 1.0):
            continue                                              # 오목한 곳(낙엽 쌓인 곳)일수록 잘 뽑힘
        out.append({"kind": kind, "x": x, "y": y, "r": r})
    if len(out) < n:
        print(f"[random_world] WARN: {kind} {len(out)}/{n}개만 배치 (간격 조건 완화 필요)")
    placed.extend(out)
    return out


# ======================= 물체 =======================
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


_ICO = None


def _rock_mesh(stage, path, rng, rx, ry, rz, u, mat, phys):
    global _ICO
    if _ICO is None:
        _ICO = _icosphere(2)
    v, f = _ICO
    disp = np.ones(len(v))
    for _ in range(6):                                            # 울퉁불퉁 + 한쪽이 깎인 바위
        d = np.array([rng.gauss(0, 1) for _ in range(3)])
        d /= np.linalg.norm(d)
        disp += rng.uniform(0.04, 0.14) * np.cos(rng.uniform(2.0, 5.0) * (v @ d) + rng.uniform(0, 2 * math.pi))
    v = v * disp[:, None] * np.array([rx, ry, rz])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((v * u).astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*(v.min(axis=0) * u).tolist()), Gf.Vec3f(*(v.max(axis=0) * u).tolist())])
    _collider(mesh.GetPrim(), "convexHull")
    _bind(mesh.GetPrim(), mat)
    _bind_physics(mesh.GetPrim(), phys)
    return float(v[:, 2].max())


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


def _build_log(stage, path, rng, x, y, H, u, mat, phys):
    length, radius = rng.uniform(2.2, 3.2), rng.uniform(0.12, 0.18)
    yaw = rng.uniform(-23, 23)                                    # 대략 등고선(x) 방향으로 눕힘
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


def _build_outcrop(stage, path, rng, x, y, H, u, mats, phys, big=True):
    """바위 노두: 반쯤 묻힌 바위 2~4개 묶음 (big=False 면 작은 돌 1개)."""
    root = _xform(stage, path, u, (x, y, 0.0))
    parts = []
    for k in range(rng.randint(2, 4) if big else 1):
        r = rng.uniform(0.3, 0.8) if big else rng.uniform(0.05, 0.12)
        ox, oy = (rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7)) if (big and k) else (0.0, 0.0)
        px, py = x + ox, y + oy
        rx, ry, rz = r * rng.uniform(0.8, 1.3), r * rng.uniform(0.7, 1.1), r * rng.uniform(0.45, 0.75)
        foot = [_height_at(H, px + r * math.cos(a), py + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        hc = _height_at(H, px, py)
        zc = max(min(foot + [hc]) - 0.25 * rz, hc - 0.55 * rz)     # 내리막 쪽까지 묻히되 중심은 45% 이상 보이게
        name = f"{path}/Part_{k}"
        _xform(stage, name, u, (ox, oy, zc), _tilt_deg(H, px, py), rng.uniform(0, 360))
        top = _rock_mesh(stage, f"{name}/Mesh", rng, rx, ry, rz, u, mats["rock"][rng.randrange(3)], phys)
        parts.append({"dx": round(ox, 2), "dy": round(oy, 2), "radius_m": round(max(rx, ry), 2),
                      "exposed_m": round(zc + top - hc, 2)})
    return root, parts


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


# ======================= 메인 =======================
def main():
    stage = omni.usd.get_context().get_stage()
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        print("[random_world] WARN: Stage up axis 가 Z 가 아님 — 좌표가 어긋날 수 있음")
    u = 1.0 / UsdGeom.GetStageMetersPerUnit(stage)
    rng = random.Random(SEED)
    if stage.GetPrimAtPath(ROOT).IsValid():
        stage.RemovePrim(ROOT)
    UsdGeom.Xform.Define(stage, ROOT)
    for g in ("Trees", "Logs", "Stumps", "Rocks", "Embers"):
        UsdGeom.Xform.Define(stage, f"{ROOT}/{g}")
    looks = f"{ROOT}/Looks"
    UsdGeom.Scope.Define(stage, looks)

    # 지형 · 바닥
    n = int(round(2 * HALF_M / GRID_M)) + 1
    xs = np.linspace(-HALF_M, HALF_M, n)
    X, Y = np.meshgrid(xs, xs, indexing="xy")                    # [iy, ix]
    H, slope, gx, gy, tinfo = _heightfield(rng, X, Y)
    curv = _curvature(H)
    cat = _ground_categories(rng, X, Y, curv)
    ground_looks = {k: _ground_material(stage, f"{looks}/Ground{k}", tint, rot) for k, (tint, rot) in GROUND_LOOKS.items()}
    terrain, cat_counts = _build_terrain(stage, X, Y, H, gx, gy, cat, u, ground_looks)
    _label(terrain, "ground", TEMPS_C["ground"])
    phys = {"ground": _physics_mat(stage, f"{looks}/PhysGround", *GROUND_FRICTION[GROUND_STATE])}
    phys.update({k: _physics_mat(stage, f"{looks}/Phys_{k}", *v) for k, v in OBJECT_FRICTION.items()})
    _bind_physics(terrain, phys["ground"])

    mats = {k: _preview_mat(stage, f"{looks}/{k}", c, 0.95) for k, c in COLORS.items() if k != "rock"}
    mats["rock"] = [_preview_mat(stage, f"{looks}/Rock{k}", c, 0.9) for k, c in enumerate(COLORS["rock"])]
    glow = [_preview_mat(stage, f"{looks}/GlowHot", (1.0, 0.45, 0.1), 0.6, (1.0, 0.45, 0.08)),
            _preview_mat(stage, f"{looks}/GlowMid", (1.0, 0.3, 0.05), 0.6, (1.0, 0.28, 0.03)),
            _preview_mat(stage, f"{looks}/GlowDeep", (0.8, 0.12, 0.02), 0.6, (0.85, 0.1, 0.01))]
    base_z = _build_section(stage, rng, xs, H, u, mats)

    # 배치 (잔불 → 나무 → 통나무 → 노두 → 그루터기 → 작은 돌)
    placed = []
    embers = _place(rng, placed, "ember", N_EMBERS, (0.08, 0.08), 2.0, H, slope, curv=curv)
    trees = _place(rng, placed, "tree", N_TREES, (0.3, 0.3), 1.2, H, slope, max_slope=21.0)
    logs = _place(rng, placed, "log", N_LOGS, (1.4, 1.6), 0.8, H, slope, max_slope=18.0)
    outcrops = _place(rng, placed, "rock", N_OUTCROPS, (0.9, 1.1), 1.0, H, slope)
    stumps = _place(rng, placed, "stump", N_STUMPS, (0.3, 0.3), 1.0, H, slope)
    pebbles = _place(rng, placed, "rock", N_PEBBLES, (0.15, 0.15), 0.3, H, slope)

    gt = {"embers": [], "trees": [], "logs": [], "stumps": [], "rocks": []}
    temp_rng = random.Random(SEED + 1)
    for k, q in enumerate(embers):
        path = f"{ROOT}/Embers/Ember_{k:02d}"
        root, thick, z = _build_ember(stage, path, rng, q["x"], q["y"], H, u, glow)
        temp = temp_rng.randint(*EMBER_TEMP_C)
        _label(root.GetPrim(), "exposed_ember", temp)
        gt["embers"].append({"id": f"Ember_{k:02d}", "prim_path": path, "x": round(q["x"], 3), "y": round(q["y"], 3),
                             "z": round(z + thick / 2, 3), "radius_m": EMBER_DIAMETER_M / 2,
                             "thickness_m": round(thick, 3), "temp_c": temp})
    for k, q in enumerate(trees):
        snag = rng.random() < SNAG_RATIO
        path = f"{ROOT}/Trees/Tree_{k:02d}"
        z = _height_at(H, q["x"], q["y"])
        root, height = _build_tree(stage, path, rng, q["x"], q["y"], z, u, mats, phys["tree"], snag)
        _label(root.GetPrim(), "tree", TEMPS_C["tree"])
        gt["trees"].append({"id": f"Tree_{k:02d}", "x": round(q["x"], 3), "y": round(q["y"], 3), "z": round(z, 3),
                            "type": "snag" if snag else "pine", "height_m": round(height, 2)})
    for k, q in enumerate(logs):
        path = f"{ROOT}/Logs/Log_{k:02d}"
        root, info = _build_log(stage, path, rng, q["x"], q["y"], H, u, mats["log"], phys["log"])
        _label(root.GetPrim(), "log", TEMPS_C["log"])
        gt["logs"].append({"id": f"Log_{k:02d}", "x": round(q["x"], 3), "y": round(q["y"], 3), **info})
    for k, q in enumerate(stumps):
        path = f"{ROOT}/Stumps/Stump_{k:02d}"
        root, info = _build_stump(stage, path, rng, q["x"], q["y"], _height_at(H, q["x"], q["y"]), u, mats, phys["stump"])
        _label(root.GetPrim(), "stump", TEMPS_C["stump"])
        gt["stumps"].append({"id": f"Stump_{k:02d}", "x": round(q["x"], 3), "y": round(q["y"], 3), **info})
    for k, q in enumerate(outcrops + pebbles):
        big = k < len(outcrops)
        name = f"Outcrop_{k:02d}" if big else f"Pebble_{k - len(outcrops):02d}"
        path = f"{ROOT}/Rocks/{name}"
        root, parts = _build_outcrop(stage, path, rng, q["x"], q["y"], H, u, mats, phys["rock"], big)
        _label(root.GetPrim(), "rock", TEMPS_C["rock"])
        gt["rocks"].append({"id": name, "x": round(q["x"], 3), "y": round(q["y"], 3), "parts": parts})

    for p in DEACTIVATE_PATHS:
        prim = stage.GetPrimAtPath(p)
        if prim.IsValid() and prim.IsActive():
            prim.SetActive(False)
            print(f"[random_world] 비활성화: {p} (복구: stage.GetPrimAtPath('{p}').SetActive(True))")

    # 출력
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sx, sy = SPAWN_XY
    spawn = [sx, sy, round(_height_at(H, sx, sy), 3)]
    main_zone = slope >= 1.0
    stats = {"slope_mean_deg": round(float(slope[main_zone].mean()), 2), "slope_max_deg": round(float(slope.max()), 2),
             "height_range_m": [round(float(H.min()), 2), round(float(H.max()), 2)]}
    meta = {"frame": "map", "unit": "m", "seed": SEED, "file": "terrain_height.npy", "origin_x": -HALF_M,
            "origin_y": -HALF_M, "resolution": GRID_M, "shape": list(H.shape),
            "index": "H[iy, ix], x = origin_x + ix*resolution, y = origin_y + iy*resolution",
            "uphill": "+Y", "side_deg": list(SIDE_DEG), **stats, **tinfo, "section_base_z": round(base_z, 3),
            "spawn_xyz": spawn, "ground_state": GROUND_STATE, "ground_friction": GROUND_FRICTION[GROUND_STATE],
            "ground_looks_cells": cat_counts}
    np.save(OUT_DIR / "terrain_height.npy", H.astype(np.float32))
    files = {
        "terrain_meta.json": meta,
        "world_gt.json": {"frame": "map", "unit": "m", "seed": SEED, "temps_c": TEMPS_C, "spawn_xyz": spawn, **gt},
        "embers_gt.json": {"frame": "map", "unit": "m", "seed": SEED, "label": "exposed_ember",
                           "temp_range_c": list(EMBER_TEMP_C), "embers": gt["embers"]},
        "trees_gt.json": {"frame": "map", "unit": "m", "seed": SEED, "label": "tree", "asset": "procedural",
                          "collision": "trunk", "trees": gt["trees"]},
    }
    for name, data in files.items():
        (OUT_DIR / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[random_world] 완료 seed {SEED}: 경사 평균 {stats['slope_mean_deg']}° 최대 {stats['slope_max_deg']}° "
          f"(서 {SIDE_DEG[0]}° → 동 {SIDE_DEG[1]}°, 기복 배율 {tinfo['amp']}), 높이 {stats['height_range_m']} m")
    print(f"[random_world] 잔불 {len(embers)} · 나무 {len(trees)} · 통나무 {len(logs)} · 노두 {len(outcrops)} · "
          f"그루터기 {len(stumps)} · 작은 돌 {len(pebbles)}, 지면 {GROUND_STATE} μ={GROUND_FRICTION[GROUND_STATE]}")
    print(f"[random_world] 바닥 셀 {cat_counts}, 시맨틱 온도 {TEMPS_C}")
    print(f"[random_world] 스폰 {spawn} → spot_goto.py SPAWN_XYZ. 저장: {OUT_DIR}")


main()
