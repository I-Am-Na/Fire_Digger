"""나무 장애물 랜덤 배치(seed 고정, 나무 사이 6~7m): assets/dead_tree/dead_tree.usd 를 reference로 /World/Trees 아래에 배치.
연동: INTERFACE_SPEC 1.2 semantic class 라벨 tree → /camera/semantic. 정적 충돌체(삼각형 메시) → Spot이 부딪힘, depth→/scan 장애물(FR-NAV-01·02).
  씬에 이미 있는 에셋(잔불·테스트 물체·Spot·Flow 불 등, 바닥 제외)의 XY 영역과 겹치지 않게 배치.
  create_embers.py 는 /World/Trees 를 읽어 잔불을 나무에서 1.5m 이상 떨어뜨림 → 나무 배치 후 create_embers.py 재실행.
출력: isaac_sim/trees_gt.json (map 좌표 m, 2D 탑뷰 맵·D 전달용). Script Editor 실행 (Stop 상태). 재실행 시 /World/Trees 전체를 지우고 다시 만듦.
"""
import json
import math
import os
import random
from pathlib import Path

import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

# ---------------- 설정 ----------------
SEED = 7
TREE_GAP_M = (6.0, 7.0)            # 새 나무는 기존 나무에서 6~7m 떨어진 곳에 생성, 모든 나무 사이 최소 6m
FLOOR_HALF_M = 10.0                # 20m × 20m 바닥
EDGE_MARGIN_M = 1.0                # 바닥 가장자리 여유 (가지 반폭 약 1.6m)
SPAWN_CLEAR_M = 2.5                # 로봇 스폰(원점) 주변 비움
TREE_FOOTPRINT_M = 1.8             # 나무가 차지하는 반지름 (가지 반폭 약 1.6m × 최대 스케일 1.1)
ASSET_CLEAR_M = 0.3                # 기존 에셋 영역과 추가 여유
LARGE_ASSET_M = 8.0                # 한 변이 이보다 큰 형상은 바닥·지형으로 보고 회피 대상에서 제외
FLOW_CLEAR_M = 1.0                 # Flow 불 emitter 위치 주변 회피 반경
FLOOR_PATH = "/World/ForestFloor"
OCC_SKIP_ROOTS = [FLOOR_PATH, "/World/Looks", "/Render"]
MAX_TREES = None                   # None: 영역을 다 채울 때까지 / 숫자: 최대 그루 수
SCALE_RANGE = (0.9, 1.1)           # 원본 높이 약 5m → 4.5~5.5m

TREE_ROOT = "/World/Trees"
TREE_LABEL = "tree"                # INTERFACE_SPEC 1.2
ISAAC_SIM_DIR = Path.home() / "rokey3_ws/Fire_Digger/isaac_sim"
ASSET = ISAAC_SIM_DIR / "assets/dead_tree/dead_tree.usd"     # convert_tree_asset.py 결과
ASSET_UP_FIX_DEG = 90.0            # 변환 결과가 Y-up 형상(높이가 +Y) → X축 +90° 회전으로 세움
COLLISION_APPROX = "none"          # 정적 충돌체: "none" = 삼각형 메시 그대로 (가지까지 충돌), "convexDecomposition" 도 가능
GT_PATH = ISAAC_SIM_DIR / "trees_gt.json"


def _apply_label(prim, label, instance_name="class"):
    try:  # Isaac Sim 5.x
        from isaacsim.core.utils.semantics import add_labels
        add_labels(prim, [label], instance_name=instance_name)
    except ImportError:  # 구버전 API
        from isaacsim.core.utils.semantics import add_update_semantics
        add_update_semantics(prim, label, type_label=instance_name)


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

def _sample_positions(rng, boxes):
    """Bridson 방식 Poisson-disk: 기존 나무 주변 TREE_GAP_M 고리에서 후보를 뽑아 모든 나무와 최소 간격 이상이면 채택."""
    lo, hi = TREE_GAP_M
    lim = FLOOR_HALF_M - EDGE_MARGIN_M

    def ok(x, y, pts):
        if max(abs(x), abs(y)) > lim or math.hypot(x, y) < SPAWN_CLEAR_M:
            return False
        if _hits_box(x, y, TREE_FOOTPRINT_M + ASSET_CLEAR_M, boxes):
            return False
        return all(math.hypot(x - px, y - py) >= lo for px, py in pts)

    pts = []
    for _ in range(1000):                          # 첫 나무
        x, y = rng.uniform(-lim, lim), rng.uniform(-lim, lim)
        if ok(x, y, pts):
            pts.append((x, y))
            break
    active = list(pts)
    while active and (MAX_TREES is None or len(pts) < MAX_TREES):
        bx, by = active[rng.randrange(len(active))]
        for _ in range(30):
            a, r = rng.uniform(0, 2 * math.pi), rng.uniform(lo, hi)
            x, y = bx + r * math.cos(a), by + r * math.sin(a)
            if ok(x, y, pts):
                pts.append((x, y))
                active.append((x, y))
                break
        else:
            active.remove((bx, by))
    return pts


def _asset_path(stage):
    """맵 USD가 저장된 파일이면 상대 경로(다른 PC에서도 동작), 아니면 절대 경로."""
    layer_path = stage.GetRootLayer().realPath
    if layer_path:
        return os.path.relpath(ASSET, os.path.dirname(layer_path))
    return str(ASSET)


def _add_collision(stage, tree_prim):
    n = 0
    for prim in Usd.PrimRange(tree_prim):
        if prim.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set(COLLISION_APPROX)
            n += 1
    return n


def create_trees():
    if not ASSET.exists():
        print(f"[trees] 에셋 없음: {ASSET} → convert_tree_asset.py 먼저 실행")
        return
    stage = omni.usd.get_context().get_stage()
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    u = 1.0 / mpu
    if stage.GetPrimAtPath(TREE_ROOT).IsValid():
        stage.RemovePrim(TREE_ROOT)
    UsdGeom.Xform.Define(stage, TREE_ROOT)

    rng = random.Random(SEED)
    boxes, large = _occupied_boxes(stage, mpu, TREE_ROOT)
    _report_occupied("trees", boxes, large)
    positions = _sample_positions(rng, boxes)
    asset_ref = _asset_path(stage)

    gt = []
    for i, (x, y) in enumerate(positions):
        yaw = rng.uniform(0.0, 360.0)
        scale = rng.uniform(*SCALE_RANGE)
        path = f"{TREE_ROOT}/Tree_{i:02d}"
        tree = UsdGeom.Xform.Define(stage, path)               # 배치: 위치·방향·크기 (map 좌표)
        tree.AddTranslateOp().Set(Gf.Vec3d(x * u, y * u, 0.0))
        tree.AddRotateZOp().Set(yaw)
        tree.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
        asset = UsdGeom.Xform.Define(stage, f"{path}/Asset")   # 에셋: Y-up → Z-up 보정
        asset.AddRotateXOp().Set(ASSET_UP_FIX_DEG)
        if abs(mpu - 1.0) > 1e-6:
            asset.AddScaleOp().Set(Gf.Vec3f(u, u, u))           # 에셋은 m 단위
        asset.GetPrim().GetReferences().AddReference(asset_ref)
        n_col = _add_collision(stage, asset.GetPrim())
        _apply_label(tree.GetPrim(), TREE_LABEL)
        gt.append({"id": f"Tree_{i:02d}", "x": round(x, 3), "y": round(y, 3),
                   "yaw_deg": round(yaw, 1), "scale": round(scale, 3)})
        print(f"[trees] {path} ({x:6.2f}, {y:6.2f}) yaw {yaw:5.1f}° scale {scale:.2f} 충돌 메시 {n_col}개")

    gaps = [min(math.hypot(px - qx, py - qy) for j, (qx, qy) in enumerate(positions) if j != i)
            for i, (px, py) in enumerate(positions)] if len(positions) > 1 else []
    GT_PATH.write_text(json.dumps({
        "frame": "map", "unit": "m", "seed": SEED, "label": TREE_LABEL,
        "asset": str(ASSET.relative_to(ISAAC_SIM_DIR)), "gap_m": list(TREE_GAP_M),
        "collision": COLLISION_APPROX, "trees": gt}, ensure_ascii=False, indent=2))
    gap_txt = f", 가장 가까운 나무까지 {min(gaps):.2f}~{max(gaps):.2f}m" if gaps else ""
    print(f"[trees] {len(positions)}그루 배치 완료 (기존 에셋 영역 {len(boxes)}개 회피{gap_txt}) → GT {GT_PATH}")
    print(f"[trees] reference: {asset_ref}")
    print("[trees] 다음: create_embers.py 재실행(나무 회피), 확인 후 File > Save")


create_trees()
