"""노출 잔불(exposed_ember) 생성·랜덤 배치(seed 고정) + 바닥 ground 라벨 + GT 좌표 저장. Script Editor 실행.
연동: INTERFACE_SPEC 1.2 semantic class 라벨(exposed_ember, ground) → /camera/semantic, /camera/semantic_labels.
형상: USD 기본 도형 + UsdPreviewSurface emissive, 충돌체 없음, 높이 0.15m 이하(depth→scan 미검출).
온도: 잔불별 220~380°C(INTERFACE_SPEC 2.2) 랜덤 → temperature 라벨 + GT temp_c 기록 (ROS 영상은 class만 사용).
출력: isaac_sim/embers_gt.json (map 좌표, m) — 비전 3D 좌표·온도 검증용.
"""

import json
import math
import random
from pathlib import Path

import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

# ───────── 설정 ─────────
SEED = 42
NUM_EMBERS = 8
FLOOR_HALF_M = 10.0          # 20m x 20m 바닥
EDGE_MARGIN_M = 1.5          # 바닥 가장자리 여유
SPAWN_CLEAR_M = 2.5          # 로봇 스폰(원점) 주변 비움
MIN_EMBER_GAP_M = 3.0        # 잔불 간 최소 거리 (비전 중복 제거 반경과 분리)
MIN_TREE_GAP_M = 1.5         # 나무와 최소 거리
SCALE_RANGE = (0.8, 1.2)
MAX_HEIGHT_PRE_SCALE_M = 0.12  # x 최대 스케일 1.2 = 0.144m (< 0.15m)
EMBER_TEMP_RANGE_C = (220, 380)  # INTERFACE_SPEC 2.2 exposed_ember

EMBER_ROOT = "/World/Embers"
LOOKS_ROOT = "/World/Looks/EmberMats"
FLOOR_PATH = "/World/ForestFloor"
TREE_ROOT = "/World/Trees"   # 나무 배치 후 재실행하면 자동 회피

EMBER_LABEL = "exposed_ember"
GROUND_LABEL = "ground"

GT_FILENAME = "embers_gt.json"
DEFAULT_OUT_DIR = Path.home() / "rokey3_ws/Fire_Digger/isaac_sim"


# ───────── 유틸 ─────────
def _out_dir() -> Path:
    # Script Editor는 __file__이 /tmp/carb.*/script_*.py 라서 그 경우엔 저장소 폴더로 고정
    try:
        here = Path(__file__).resolve().parent
    except NameError:
        return DEFAULT_OUT_DIR
    return here if (here / "create_embers.py").exists() else DEFAULT_OUT_DIR


def _set_extent(gprim):
    extent = UsdGeom.Boundable.ComputeExtentFromPlugins(gprim, Usd.TimeCode.Default())
    if extent:
        gprim.CreateExtentAttr(extent)


def _xform(prim, translate=(0, 0, 0), rotate_xyz=(0, 0, 0), scale=(1, 1, 1)):
    api = UsdGeom.XformCommonAPI(prim)
    api.SetTranslate(Gf.Vec3d(*translate))
    api.SetRotate(Gf.Vec3f(*rotate_xyz), UsdGeom.XformCommonAPI.RotationOrderXYZ)
    api.SetScale(Gf.Vec3f(*scale))


def _make_material(stage, name, diffuse, roughness, emissive=None):
    path = f"{LOOKS_ROOT}/{name}"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if emissive:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _apply_label(prim, label, instance_name="class"):
    try:
        from isaacsim.core.utils.semantics import add_labels
        add_labels(prim, [label], instance_name=instance_name)
    except ImportError:  # 구버전 호환
        from isaacsim.core.utils.semantics import add_update_semantics
        add_update_semantics(prim, label, type_label=instance_name)


def _tree_positions(stage, mpu):
    root = stage.GetPrimAtPath(TREE_ROOT)
    if not root.IsValid():
        return []
    cache = UsdGeom.XformCache()
    out = []
    for child in root.GetChildren():
        if child.IsA(UsdGeom.Xformable):
            t = cache.GetLocalToWorldTransform(child).ExtractTranslation()
            out.append((t[0] * mpu, t[1] * mpu))
    return out


def _sample_positions(rng, trees):
    lim = FLOOR_HALF_M - EDGE_MARGIN_M
    picked = []
    for _ in range(5000):
        if len(picked) >= NUM_EMBERS:
            break
        x, y = rng.uniform(-lim, lim), rng.uniform(-lim, lim)
        if math.hypot(x, y) < SPAWN_CLEAR_M:
            continue
        if any(math.hypot(x - px, y - py) < MIN_EMBER_GAP_M for px, py in picked):
            continue
        if any(math.hypot(x - tx, y - ty) < MIN_TREE_GAP_M for tx, ty in trees):
            continue
        picked.append((x, y))
    if len(picked) < NUM_EMBERS:
        print(f"[create_embers] WARN: {len(picked)}/{NUM_EMBERS}개만 배치됨 (간격 조건 완화 필요)")
    return picked


# ───────── 잔불 1개 생성 (단위: m, 내부에서 stage 단위로 환산) ─────────
def _build_ember(stage, path, rng, u, mats):
    root = UsdGeom.Xform.Define(stage, path)

    # 재 패치: 얇은 원판 (바닥과 z-fighting 방지로 살짝 띄움)
    ash = UsdGeom.Cylinder.Define(stage, f"{path}/AshPatch")
    ash.CreateAxisAttr("Z")
    ash.CreateRadiusAttr(0.40 * u)
    ash.CreateHeightAttr(0.01 * u)
    _set_extent(ash)
    _xform(ash.GetPrim(), translate=(0, 0, 0.007 * u))
    _bind(ash.GetPrim(), mats["ash"])

    # 숯 통나무 3개: 눕힌 원기둥, 대략 방사형
    for i in range(3):
        log = UsdGeom.Cylinder.Define(stage, f"{path}/CharLog_{i}")
        log.CreateAxisAttr("X")
        log.CreateRadiusAttr(rng.uniform(0.04, 0.055) * u)
        log.CreateHeightAttr(rng.uniform(0.40, 0.55) * u)
        _set_extent(log)
        yaw = i * 120.0 + rng.uniform(-25, 25)
        off = rng.uniform(0.0, 0.08)
        _xform(
            log.GetPrim(),
            translate=(off * math.cos(math.radians(yaw)) * u,
                       off * math.sin(math.radians(yaw)) * u,
                       0.065 * u),
            rotate_xyz=(0, 0, yaw),
        )
        _bind(log.GetPrim(), mats["char"])

    # 발광 불씨 6개: 구/큐브 혼합, 높이 0.15m 이하
    glow_mats = [mats["glow_hot"], mats["glow_mid"], mats["glow_deep"]]
    for i in range(6):
        r = rng.uniform(0.03, 0.06)
        ang = rng.uniform(0, 2 * math.pi)
        dist = rng.uniform(0.0, 0.25)
        x, y = dist * math.cos(ang), dist * math.sin(ang)
        if i % 2 == 0:
            g = UsdGeom.Sphere.Define(stage, f"{path}/Glow_{i}")
            g.CreateRadiusAttr(r * u)
            rot = (0, 0, 0)
            half_h = r
        else:
            g = UsdGeom.Cube.Define(stage, f"{path}/Glow_{i}")
            g.CreateSizeAttr(2 * r * u)
            rot = tuple(rng.uniform(0, 45) for _ in range(3))
            half_h = r * math.sqrt(3)  # 회전 큐브 최악 반높이
        _set_extent(g)
        z = min(rng.uniform(0.02, 0.09) + half_h, MAX_HEIGHT_PRE_SCALE_M - half_h)
        _xform(g.GetPrim(), translate=(x * u, y * u, z * u), rotate_xyz=rot)
        _bind(g.GetPrim(), glow_mats[i % 3])

    return root


# ───────── 메인 ─────────
def main():
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("열린 Stage 없음")
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        print("[create_embers] WARN: Stage up axis가 Z가 아님 — 좌표가 어긋날 수 있음")

    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    u = 1.0 / mpu  # m → stage 단위

    # 재실행 대비 초기화
    for p in (EMBER_ROOT, LOOKS_ROOT):
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)
    UsdGeom.Xform.Define(stage, EMBER_ROOT)
    UsdGeom.Scope.Define(stage, LOOKS_ROOT)

    mats = {
        "ash": _make_material(stage, "Ash", (0.32, 0.30, 0.28), 0.95),
        "char": _make_material(stage, "Charcoal", (0.03, 0.03, 0.03), 0.9),
        "glow_hot": _make_material(stage, "GlowHot", (1.0, 0.45, 0.1), 0.6, emissive=(1.0, 0.45, 0.08)),
        "glow_mid": _make_material(stage, "GlowMid", (1.0, 0.3, 0.05), 0.6, emissive=(1.0, 0.28, 0.03)),
        "glow_deep": _make_material(stage, "GlowDeep", (0.8, 0.12, 0.02), 0.6, emissive=(0.85, 0.1, 0.01)),
    }

    rng = random.Random(SEED)
    temp_rng = random.Random(SEED + 1)  # 별도 시드 → 배치/형상 불변
    trees = _tree_positions(stage, mpu)
    positions = _sample_positions(rng, trees)

    gt = []
    for idx, (x, y) in enumerate(positions):
        name = f"Ember_{idx:02d}"
        path = f"{EMBER_ROOT}/{name}"
        s = rng.uniform(*SCALE_RANGE)
        yaw = rng.uniform(-180, 180)
        root = _build_ember(stage, path, rng, u, mats)
        _xform(root.GetPrim(), translate=(x * u, y * u, 0), rotate_xyz=(0, 0, yaw), scale=(s, s, s))
        temp_c = temp_rng.randint(*EMBER_TEMP_RANGE_C)
        _apply_label(root.GetPrim(), EMBER_LABEL)
        _apply_label(root.GetPrim(), str(temp_c), instance_name="temperature")
        gt.append({
            "id": name,
            "prim_path": path,
            "x": round(x, 3),
            "y": round(y, 3),
            "z": round(0.05 * s, 3),          # 잔불 덩어리 대략 중심 높이
            "radius_m": round(0.40 * s, 3),   # 재 패치 반경
            "temp_c": temp_c,
        })

    floor = stage.GetPrimAtPath(FLOOR_PATH)
    if floor.IsValid():
        _apply_label(floor, GROUND_LABEL)
    else:
        print(f"[create_embers] WARN: {FLOOR_PATH} 없음 — ground 라벨 생략")

    out = _out_dir() / GT_FILENAME
    out.write_text(json.dumps({
        "frame": "map",
        "unit": "m",
        "seed": SEED,
        "label": EMBER_LABEL,
        "temp_range_c": list(EMBER_TEMP_RANGE_C),
        "tree_count_avoided": len(trees),
        "embers": gt,
    }, indent=2, ensure_ascii=False))

    print(f"[create_embers] {len(gt)}개 생성, 나무 {len(trees)}개 회피, GT → {out}")


main()
