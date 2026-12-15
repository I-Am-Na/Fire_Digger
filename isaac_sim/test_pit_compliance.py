"""움푹 파인 오목 지형(웅덩이) 순응제어 및 낙엽 끌어올리기 검증용 Isaac Sim Script Editor 테스트 스크립트.
역할: 평지(z=0) 위에 턱이 올라온 오목 웅덩이(정밀 삼각 메시 충돌체)와 내부 물리 낙엽 더미·하부 잔불을 생성하고,
      굴착 후 낙엽이 웅덩이 밖으로 끌어올려졌는지 추출률과 잔불 노출 여부를 정량 검증한다.
연동: isaac_sim/spot_arm_excavate_bridge.py (/World/TestExcavationTarget 교체), /excavate_ember Action.
실행: spot_arm_excavate_bridge.py 실행 후 Script Editor에서 실행 → Play(▶) → /excavate_ember Goal 전송.
"""

from __future__ import annotations

import math
import random

import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

# ── 오목 웅덩이(Pit) 기하 파라미터 (map/world 좌표, 단위 m) ──
# 평지 물리 바닥(z=0) 및 갈퀴 z>=0.002 클램프와 호환되도록
# "웅덩이 바닥 z=0.0, 주변 턱 z=+RIM_HEIGHT_M" 형태의 오목 분지(Raised Basin)로 구성한다.
PIT_CENTER_XY = (0.76, 0.0)        # 웅덩이 중심 (Spot 전방 0.76m, 앞발 x≈0.30m와 간섭 없음)
PIT_R_BOTTOM_M = 0.08              # 바닥 평탄 반경 (m)
PIT_R_RIM_M = 0.22                 # 웅덩이 턱(가장 높은 능선) X반경 (m) → X방향 지름 0.44m
PIT_R_OUTER_M = 0.36               # 외곽 경사가 z=0 평지로 내려오는 X반경 (x_min = 0.40m)
PIT_Y_SCALE = 1.25                 # Y방향 타원 배율 (갈퀴 폭 0.24m가 좌우 벽에 걸리지 않도록 여유)
RIM_HEIGHT_M = 0.08                # 웅덩이 깊이 = 턱 높이 (0.08m = 8cm)
GRID_NX = 48                       # 메시 X 분할 수
GRID_NY = 48                       # 메시 Y 분할 수

# ── 낙엽(soil_cover) 배치 파라미터 ──
CLOD_LAYERS = (7, 7, 6)            # 층별 낙엽 개수 (중심 1 + 링, 합계 20개)
CLOD_MAX_DEPENETRATION_VEL = 0.3   # 초기 겹침 해소 속도 제한 (m/s)
EMBER_RADIUS_M = 0.10              # 웅덩이 바닥 잔불 반경 (m)

# ── USD 경로 ──
PIT_ROOT = "/World/TestPitTerrain"
TARGET_ROOT = "/World/TestExcavationTarget"
LOOKS_ROOT = "/World/Looks/TestPitCompliance"


def _apply_semantic(prim, label: str) -> None:
    try:
        from isaacsim.core.utils.semantics import add_labels
        add_labels(prim, [label], instance_name="class")
    except ImportError:
        from isaacsim.core.utils.semantics import add_update_semantics
        add_update_semantics(prim, label, type_label="class")


def pit_surface_z(x: float, y: float) -> float:
    """월드 (x, y)에서의 오목 웅덩이 표면 높이 z [m] 반환."""
    cx, cy = PIT_CENTER_XY
    dx = x - cx
    dy = (y - cy) / PIT_Y_SCALE
    r = math.hypot(dx, dy)

    if r <= PIT_R_BOTTOM_M:
        return 0.0
    if r <= PIT_R_RIM_M:
        # 웅덩이 안쪽 벽: 바닥(0) → 턱(RIM_HEIGHT_M) 코사인 상승
        t = (r - PIT_R_BOTTOM_M) / (PIT_R_RIM_M - PIT_R_BOTTOM_M)
        return 0.5 * RIM_HEIGHT_M * (1.0 - math.cos(math.pi * t))
    if r <= PIT_R_OUTER_M:
        # 웅덩이 바깥 경사: 턱(RIM_HEIGHT_M) → 평지(0) 코사인 하강
        t = (r - PIT_R_RIM_M) / (PIT_R_OUTER_M - PIT_R_RIM_M)
        return 0.5 * RIM_HEIGHT_M * (1.0 + math.cos(math.pi * t))
    return 0.0


def _create_physics_material(stage, path: str, static_f: float, dynamic_f: float, rest: float):
    mat = UsdShade.Material.Define(stage, path)
    phys = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    phys.CreateStaticFrictionAttr(static_f)
    phys.CreateDynamicFrictionAttr(dynamic_f)
    phys.CreateRestitutionAttr(rest)
    return mat


def _create_pit_mesh(stage) -> None:
    """오목 웅덩이 정밀 삼각 메시 생성 (approximation='none'으로 오목 충돌체 보장)."""
    if stage.GetPrimAtPath(PIT_ROOT).IsValid():
        stage.RemovePrim(PIT_ROOT)
    UsdGeom.Xform.Define(stage, PIT_ROOT)

    cx, cy = PIT_CENTER_XY
    half_x = PIT_R_OUTER_M + 0.04
    half_y = PIT_R_OUTER_M * PIT_Y_SCALE + 0.04

    points = []
    colors = []
    for iy in range(GRID_NY + 1):
        py = cy - half_y + (2.0 * half_y) * iy / GRID_NY
        for ix in range(GRID_NX + 1):
            px = cx - half_x + (2.0 * half_x) * ix / GRID_NX
            pz = pit_surface_z(px, py)
            points.append(Gf.Vec3f(px, py, pz))
            # 높이에 따라 색감 구분 (웅덩이 바닥=어두운 흙, 턱=밝은 황토색)
            h_ratio = pz / max(1e-4, RIM_HEIGHT_M)
            colors.append(Gf.Vec3f(
                0.16 + 0.22 * h_ratio,
                0.12 + 0.16 * h_ratio,
                0.08 + 0.09 * h_ratio,
            ))

    face_counts = []
    face_indices = []
    stride = GRID_NX + 1
    for iy in range(GRID_NY):
        for ix in range(GRID_NX):
            v00 = iy * stride + ix
            v10 = v00 + 1
            v01 = v00 + stride
            v11 = v01 + 1
            face_counts.extend([3, 3])
            face_indices.extend([v00, v10, v11, v00, v11, v01])

    mesh_path = f"{PIT_ROOT}/pit_basin_mesh"
    mesh = UsdGeom.Mesh.Define(stage, mesh_path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(face_counts)
    mesh.CreateFaceVertexIndicesAttr(face_indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)

    # 정점 색상 적용 (뷰포트에서 오목 깊이 시각 확인 용이)
    primvar_api = UsdGeom.PrimvarsAPI(mesh)
    dc = primvar_api.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
    dc.Set(colors)

    # 정밀 삼각 메시 충돌체 (convexHull이면 오목한 구멍이 메워지므로 반드시 "none" 지정)
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")

    soil_mat = _create_physics_material(stage, f"{LOOKS_ROOT}/PitSoilPhysMat", 0.65, 0.55, 0.02)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        soil_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
    )
    print(
        f"[pit_test] 오목 웅덩이 생성 완료: center={PIT_CENTER_XY}, "
        f"depth={RIM_HEIGHT_M * 100:.1f}cm, rim_r={PIT_R_RIM_M:.2f}m "
        f"(x_range=[{cx - PIT_R_OUTER_M:.2f}, {cx + PIT_R_OUTER_M:.2f}])",
        flush=True,
    )


def _spawn_pit_leaves_and_ember(stage) -> None:
    """웅덩이 바닥에 exposed_ember를 배치하고, 그 위 웅덩이 내부에 물리 낙엽 덩어리 적재."""
    if stage.GetPrimAtPath(TARGET_ROOT).IsValid():
        stage.RemovePrim(TARGET_ROOT)
    UsdGeom.Xform.Define(stage, TARGET_ROOT)

    cx, cy = PIT_CENTER_XY

    # 1) 웅덩이 바닥 잔불 (충돌 없음, 노출 판정 기준)
    ember = UsdGeom.Cylinder.Define(stage, f"{TARGET_ROOT}/exposed_ember")
    ember.CreateRadiusAttr(EMBER_RADIUS_M)
    ember.CreateHeightAttr(0.014)
    ember.CreateAxisAttr("Z")
    ember.CreateDisplayColorAttr([(0.98, 0.28, 0.04)])
    UsdGeom.XformCommonAPI(ember).SetTranslate(Gf.Vec3d(cx, cy, 0.007))
    _apply_semantic(ember.GetPrim(), "exposed_ember")

    # 2) 웅덩이 내부 물리 낙엽·부엽토 덩어리 (RigidBody + CollisionAPI)
    leaf_phys_mat = _create_physics_material(stage, f"{LOOKS_ROOT}/LeafPhysMat", 0.50, 0.40, 0.05)
    pile_root = f"{TARGET_ROOT}/soil_cover_pile"
    UsdGeom.Xform.Define(stage, pile_root)

    rng = random.Random(101)
    max_side, max_tilt_deg = 0.070, 8.0
    max_rb = math.hypot(max_side, max_side) / 2.0
    tilt_rise = max_rb * math.sin(math.radians(max_tilt_deg))
    layer_pitch = 0.036 + 2.0 * tilt_rise + 0.004
    # 웅덩이 내부(r < PIT_R_RIM_M)에 안정적으로 안착하도록 링 반경 설정
    ring_r = 0.115

    idx = 0
    for layer, count in enumerate(CLOD_LAYERS):
        n_ring = count - 1
        offset = layer * math.pi / max(1, n_ring)
        for k in range(count):
            if k == 0:
                px, py = cx, cy
            else:
                angle = offset + 2.0 * math.pi * (k - 1) / n_ring
                px = cx + ring_r * math.cos(angle)
                py = cy + ring_r * PIT_Y_SCALE * math.sin(angle)

            sx = rng.uniform(0.050, max_side)
            sy = rng.uniform(0.050, max_side)
            sz = rng.uniform(0.020, 0.036)
            base_z = pit_surface_z(px, py)
            pz = base_z + 0.020 + tilt_rise + layer * layer_pitch + sz * 0.5

            clod = UsdGeom.Cube.Define(stage, f"{pile_root}/clod_{idx:02d}")
            idx += 1
            clod.CreateSizeAttr(1.0)
            clod.AddTranslateOp().Set(Gf.Vec3d(px, py, pz))
            clod.AddRotateXYZOp().Set(
                Gf.Vec3f(
                    rng.uniform(-max_tilt_deg, max_tilt_deg),
                    rng.uniform(-max_tilt_deg, max_tilt_deg),
                    rng.uniform(0.0, 180.0),
                )
            )
            clod.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))

            # 마른 낙엽·갈색 부엽토 색감 (지형과 시각 구분)
            r_col = rng.uniform(0.32, 0.55)
            clod.CreateDisplayColorAttr([(r_col, r_col * 0.55, r_col * 0.22)])

            prim = clod.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(rng.uniform(0.025, 0.060))
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateMaxDepenetrationVelocityAttr(
                CLOD_MAX_DEPENETRATION_VEL
            )
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                leaf_phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
            )
            _apply_semantic(prim, "soil_cover")

    print(f"[pit_test] 웅덩이 내부 낙엽 {idx}개 + 바닥 잔불 배치 완료", flush=True)


def evaluate_pit_extraction() -> dict:
    """굴착 종료 후 Script Editor에서 호출하여 웅덩이 낙엽 끌어올리기 성공률 정량 측정."""
    stage = omni.usd.get_context().get_stage()
    pile_prim = stage.GetPrimAtPath(f"{TARGET_ROOT}/soil_cover_pile")
    if not pile_prim.IsValid():
        print("[pit_test] soil_cover_pile 없음", flush=True)
        return {}

    cx, cy = PIT_CENTER_XY
    total = 0
    extracted = 0
    over_ember = 0
    xs = []

    for child in pile_prim.GetChildren():
        xf = UsdGeom.Xformable(child).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        pos = xf.ExtractTranslation()
        px, py = float(pos[0]), float(pos[1])
        r_ellip = math.hypot(px - cx, (py - cy) / PIT_Y_SCALE)
        total += 1
        xs.append(px)
        # 웅덩이 턱(PIT_R_RIM_M) 바깥으로 빠져나왔으면 끌어올리기 성공 판정
        if r_ellip >= PIT_R_RIM_M:
            extracted += 1
        if math.hypot(px - cx, py - cy) < EMBER_RADIUS_M + 0.03:
            over_ember += 1

    rate = (100.0 * extracted / total) if total else 0.0
    mean_dx = (sum(xs) / len(xs) - cx) if xs else 0.0
    ember_exposed = over_ember <= 1
    result = {
        "total_leaves": total,
        "extracted_leaves": extracted,
        "extraction_rate_pct": round(rate, 1),
        "mean_dx_m": round(mean_dx, 3),
        "leaves_over_ember": over_ember,
        "ember_exposed": ember_exposed,
    }
    print(
        f"[pit_test] 검증 결과: 끌어올린 낙엽 {extracted}/{total} ({rate:.1f}%), "
        f"평균 X이동 {mean_dx:+.3f}m, 잔불 위 잔여 낙엽 {over_ember}개 "
        f"→ 잔불 노출={'성공' if ember_exposed else '미흡'}",
        flush=True,
    )
    return result


def setup_pit_compliance_test() -> None:
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(LOOKS_ROOT).IsValid():
        stage.RemovePrim(LOOKS_ROOT)
    UsdGeom.Scope.Define(stage, LOOKS_ROOT)

    _create_pit_mesh(stage)
    _spawn_pit_leaves_and_ember(stage)
    print(
        "[pit_test] 준비 완료! Play(▶) 후 아래 ROS 2 Goal로 굴착 테스트를 실행하세요:\n"
        "  ros2 action send_goal /excavate_ember ember_interfaces/action/ExcavateEmber "
        "\"{mission_id: 'pit_test_01', target_point: {x: 0.76, y: 0.0, z: 0.0}, "
        "dig_depth_m: 0.15, drag_distance_m: 0.50, timeout_sec: 15.0}\" --feedback\n"
        "  완료 후 Script Editor에서 evaluate_pit_extraction() 호출로 추출률을 확인하세요.",
        flush=True,
    )


if __name__ == "__main__":
    setup_pit_compliance_test()
