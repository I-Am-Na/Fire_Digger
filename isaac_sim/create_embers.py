"""노출 잔불(exposed_ember) 생성·랜덤 배치(seed 고정) + 바닥 ground 라벨 + GT 좌표 저장. Script Editor 실행.
연동: INTERFACE_SPEC 1.2 semantic class 라벨(exposed_ember, ground) → /camera/semantic, /camera/semantic_labels.
형상: 지름 15cm·두께 3~5cm 납작한 캡슐(호떡 모양) 15개, UsdPreviewSurface emissive, 충돌체 없음(depth→scan 미검출 높이).
배치: 씬에 이미 있는 에셋(나무·테스트 물체·Spot·Flow 불 등, 바닥 제외)의 XY 영역과 겹치지 않게, 나무 줄기에서 1.5m 이상,
  잔불끼리 3m 이상, 원점(스폰) 2.5m 밖 — create_trees.py 실행 후 이 스크립트 실행.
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
NUM_EMBERS = 15
FLOOR_HALF_M = 10.0          # 20m x 20m 바닥
EDGE_MARGIN_M = 1.5          # 바닥 가장자리 여유
SPAWN_CLEAR_M = 2.5          # 로봇 스폰(원점) 주변 비움
MIN_EMBER_GAP_M = 3.0        # 잔불 간 최소 거리 (비전 중복 제거 반경과 분리)
MIN_TREE_GAP_M = 1.5         # 나무와 최소 거리
EMBER_DIAMETER_M = 0.15     # 호떡 지름 (고정)
EMBER_THICKNESS_M = (0.03, 0.05)  # 두께 랜덤 범위
CAPSULE_MID_M = 0.02         # 캡슐 원통부 높이 → 옆면이 곧고 위아래가 둥근 납작한 모양 (Z로 눌러 두께를 맞춤)
LIFT_M = 0.002               # 바닥과 z-fighting 방지
ASSET_CLEAR_M = 0.3          # 기존 에셋 영역과 추가 여유
LARGE_ASSET_M = 8.0          # 한 변이 이보다 큰 형상은 바닥·지형으로 보고 회피 대상에서 제외
FLOW_CLEAR_M = 1.0           # Flow 불 emitter 위치 주변 회피 반경
EMBER_TEMP_RANGE_C = (220, 380)  # INTERFACE_SPEC 2.2 exposed_ember

EMBER_ROOT = "/World/Embers"
LOOKS_ROOT = "/World/Looks/EmberMats"
FLOOR_PATH = "/World/ForestFloor"
TREE_ROOT = "/World/Trees"   # 나무 배치 후 재실행하면 자동 회피
OCC_SKIP_ROOTS = [FLOOR_PATH, "/World/Looks", "/Render"]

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


# ───────── 기존 에셋과 겹침 방지 (create_trees.py · create_embers.py 공통 로직) ─────────
def _occupied_boxes(stage, mpu, own_root):
    """씬에 이미 있는 형상(Gprim)의 world XY bbox 목록 [(x0, y0, x1, y1, path)] (m).
    제외: own_root(지금 다시 만드는 것), 바닥·지형(한 변 > LARGE_ASSET_M), 숨김 프림, OCC_SKIP_ROOTS.
    Flow 불 emitter는 형상이 없어 위치 ± FLOW_CLEAR_M 사각형으로 추가."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    xcache = UsdGeom.XformCache()
    skip = [own_root] + OCC_SKIP_ROOTS
    boxes, large = [], []
    it = iter(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    for prim in it:
        path = prim.GetPath().pathString
        if any(path == r or path.startswith(r + "/") for r in skip):
            it.PruneChildren()
            continue
        if prim.GetTypeName().startswith("FlowEmitter"):
            t = xcache.GetLocalToWorldTransform(prim).ExtractTranslation()
            x, y = t[0] * mpu, t[1] * mpu
            boxes.append((x - FLOW_CLEAR_M, y - FLOW_CLEAR_M, x + FLOW_CLEAR_M, y + FLOW_CLEAR_M, path))
            continue
        if not prim.IsA(UsdGeom.Gprim):
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if rng.IsEmpty():
            continue
        x0, y0 = rng.GetMin()[0] * mpu, rng.GetMin()[1] * mpu
        x1, y1 = rng.GetMax()[0] * mpu, rng.GetMax()[1] * mpu
        if max(x1 - x0, y1 - y0) > LARGE_ASSET_M:
            large.append(path)
            continue
        boxes.append((x0, y0, x1, y1, path))
    return boxes, large


def _hits_box(x, y, r, boxes):
    """(x, y) 중심 반지름 r 원이 어떤 bbox와 겹치면 True."""
    for x0, y0, x1, y1, _ in boxes:
        dx = max(x0 - x, 0.0, x - x1)
        dy = max(y0 - y, 0.0, y - y1)
        if math.hypot(dx, dy) < r:
            return True
    return False


def _report_occupied(tag, boxes, large):
    owners = sorted({p.split("/")[2] if p.count("/") >= 2 else p for *_, p in boxes})
    print(f"[{tag}] 기존 에셋 {len(boxes)}개 영역 회피 (최상위: {', '.join(owners) or '없음'})"
          f" / 바닥·지형으로 보고 제외 {len(large)}개: {', '.join(large[:5])}{' …' if len(large) > 5 else ''}")

def _sample_positions(rng, trees, boxes):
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
        if _hits_box(x, y, EMBER_DIAMETER_M / 2 + ASSET_CLEAR_M, boxes):
            continue
        picked.append((x, y))
    if len(picked) < NUM_EMBERS:
        print(f"[create_embers] WARN: {len(picked)}/{NUM_EMBERS}개만 배치됨 (간격 조건 완화 필요)")
    return picked


# ───────── 잔불 1개 생성 (단위: m, 내부에서 stage 단위로 환산) ─────────
def _build_ember(stage, path, rng, u, mats):
    """지름 15cm 납작한 캡슐. Z축 캡슐(반지름 7.5cm, 원통부 2cm, 전체 17cm)을 Z로 눌러 두께 3~5cm로 만듦."""
    thickness = rng.uniform(*EMBER_THICKNESS_M)
    r = EMBER_DIAMETER_M / 2
    full_h = CAPSULE_MID_M + 2 * r                 # 누르기 전 전체 높이
    root = UsdGeom.Xform.Define(stage, path)
    cap = UsdGeom.Capsule.Define(stage, f"{path}/Disc")
    cap.CreateAxisAttr("Z")
    cap.CreateRadiusAttr(r * u)
    cap.CreateHeightAttr(CAPSULE_MID_M * u)
    _set_extent(cap)
    _xform(cap.GetPrim(), translate=(0, 0, (thickness / 2 + LIFT_M) * u), scale=(1, 1, thickness / full_h))
    _bind(cap.GetPrim(), mats[rng.choice(["glow_hot", "glow_mid", "glow_deep"])])
    return root, thickness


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
        "glow_hot": _make_material(stage, "GlowHot", (1.0, 0.45, 0.1), 0.6, emissive=(1.0, 0.45, 0.08)),
        "glow_mid": _make_material(stage, "GlowMid", (1.0, 0.3, 0.05), 0.6, emissive=(1.0, 0.28, 0.03)),
        "glow_deep": _make_material(stage, "GlowDeep", (0.8, 0.12, 0.02), 0.6, emissive=(0.85, 0.1, 0.01)),
    }

    rng = random.Random(SEED)
    temp_rng = random.Random(SEED + 1)  # 별도 시드 → 배치/형상 불변
    trees = _tree_positions(stage, mpu)
    boxes, large = _occupied_boxes(stage, mpu, EMBER_ROOT)
    _report_occupied("create_embers", boxes, large)
    positions = _sample_positions(rng, trees, boxes)

    gt = []
    for idx, (x, y) in enumerate(positions):
        name = f"Ember_{idx:02d}"
        path = f"{EMBER_ROOT}/{name}"
        yaw = rng.uniform(-180, 180)
        root, thickness = _build_ember(stage, path, rng, u, mats)
        _xform(root.GetPrim(), translate=(x * u, y * u, 0), rotate_xyz=(0, 0, yaw))
        temp_c = temp_rng.randint(*EMBER_TEMP_RANGE_C)
        _apply_label(root.GetPrim(), EMBER_LABEL)
        _apply_label(root.GetPrim(), str(temp_c), instance_name="temperature")
        gt.append({
            "id": name,
            "prim_path": path,
            "x": round(x, 3),
            "y": round(y, 3),
            "z": round(thickness / 2 + LIFT_M, 3),  # 원판 중심 높이
            "radius_m": round(EMBER_DIAMETER_M / 2, 3),
            "thickness_m": round(thickness, 3),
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
