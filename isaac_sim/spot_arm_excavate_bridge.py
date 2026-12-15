"""Isaac Sim 5.1 평지·Smooth 주행 및 후진 견인 굴착 브리지.
SpotFlatTerrainPolicy(500 Hz)로 12축을 제어한다. Smooth에서 발 마찰을 지정하고 경사면 속도를 기록한다.
Spot Arm과 갈퀴를 2-Link IK로 제어한다. litter-arm은 HOLD 중 갈퀴 궤적으로 낙엽을 걷는다.
연동: /cmd_vel, /excavate/arm_command, /excavate/arm_status. litter-arm의 /odom은 센서 그래프가 발행한다.
"""

from __future__ import annotations

import asyncio
import builtins
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

# ── 설정 상수 ──
SPOT_PATH = "/World/Spot"
SPAWN_XYZ = (0.0, 0.0, 0.80)       # spot_goto.py와 동일
PHYSICS_DT = 1.0 / 500.0           # SpotFlatTerrainPolicy 학습 조건
RENDERING_DT = 10.0 / 500.0
PUBLISH_ODOM = True                # 단독 테스트 시 /odom 직접 발행 (setup_sensor_graph.py 통합 시 False)
SPAWN_TEST_SOIL_COVER = True       # (0.8, 0.0, 0.0)에 테스트용 soil_cover + exposed_ember 배치 (실제 씬 사용 시 False)
TEST_EMBER_XYZ = (0.80, 0.0, 0.0)
CLOD_MAX_DEPENETRATION_VEL = 0.3   # 낙엽 덩어리 겹침 해소 최대 속도 (m/s), PhysX 기본값은 매우 큼
CMD_TIMEOUT_S = 0.5

# prepare_spot.py 및 EXCAVATION_ROS2_GUIDE 1.4절과 동일한 STOW 각도(deg)
STOW_DEG = {"sh0": 0.0, "sh1": -160.0, "el0": 167.0, "el1": 0.0, "wr0": -7.0, "wr1": 0.0, "f1x": 0.0}
STOW_RAD = {k: math.radians(v) for k, v in STOW_DEG.items()}
ARM_KEYS = ("sh0", "sh1", "el0", "el1", "wr0", "wr1", "f1x")
ARM_SLEW_RATE_RAD_S = 2.5          # 팔 관절 보간 속도 (rad/s)
RAKE_PITCH_HOVER_RAD = -0.55       # 호버 시 손목 피치 각도 (rad, 0=수평, 음수=아래로 숙임)
RAKE_PITCH_DIG_RAD = -0.65         # 굴착 시 손목 피치 각도 (rad, 갈퀴 4발 끝단이 지면에 자연스럽게 닿는 각도)

# 힘/순응 제어 파라미터 (ContactSensor + 곡면 지형 침투 반력 모델 통합)
FORCE_DESCEND_RATE_MPS = 0.24      # POSITIONING 하강 속도 (m/s)
FORCE_CONTACT_SHALLOW_N = 8.0      # 1차(얕은 쓸기) 지면 접촉 판정 수직 반력 (N)
FORCE_CONTACT_DEEP_N = 20.0        # 2차(강한 파기) 지면 침투 판정 수직 반력 (N)
FORCE_TARGET_SHALLOW_N = 12.0      # 1차 DIGGING 유지 목표 수직 반력 (N)
FORCE_TARGET_DEEP_N = 28.0         # 2차 DIGGING 유지 목표 수직 반력 (N)
FORCE_ADMITTANCE_GAIN = 0.0045     # 순응 제어 높이 보정 게인 (안정 구간: GAIN * K * dt < 0.4)
FORCE_RECONTACT_RATE_MPS = 0.28    # 내리막 비접촉 시 빠른 재접촉 하강 속도 (m/s)
FORCE_LPF_ALPHA = 0.30             # 접촉 반력 저역통과 필터(EMA) 계수 (떨림 억제)
FORCE_DEADBAND_N = 1.5             # 목표 힘 부근 미세 불감대 (N, 보행 진동 무시)
FORCE_DRAG_RELIEF_X_N = 75.0       # 수평 저항 과다 시 갈퀴 살짝 들기 시작 기준 (N)
FORCE_OBSTRUCT_X_N = 115.0         # 고정 장애물(OBSTRUCTED) 판정 수평 저항 (N)
FORCE_SENSOR_TIMEOUT_S = 1.5       # 하강 시작 후 접촉 미감지 시 폴백 전환 시간 (s)

# 순응·힘제어 검증용 곡면(언덕) 테스트 지형 설정 (곡면 단독 검증 시에만 True로 전환)
ENABLE_CURVED_TERRAIN = False
CURVE_CENTER_XY = (0.75, 0.0)      # Spot 앞발(x≈0.30) 앞쪽 ~ 갈퀴 견인 구간(x=0.35~1.15m)
CURVE_HALF_X = 0.40                # x 반경 (0.35 ~ 1.15 m → Spot 발은 평지, 갈퀴만 오르막+내리막 통과)
CURVE_HALF_Y = 0.85                # y 반경 (-0.85 ~ +0.85 m, 폭 1.7 m)
CURVE_PEAK_Z = 0.28                # 곡면 최대 높이 (28 cm)
SOIL_STIFFNESS_N_PER_M = 800.0     # 토양 수직 강성 (1.5 cm 침투 = 12 N)
SOIL_FRICTION_MU = 0.45            # 토양 수평 마찰 계수

# 시각 갈퀴와 물리 충돌체가 공유하는 파트별 (이름, 중심 오프셋, 크기) 정의 (손목 하부 마운트: 지면 여유 공간 확보)
RAKE_PARTS = (
    ("mount", (0.17, 0.0, -0.055), (0.26, 0.04, 0.03)),
    ("bar", (0.30, 0.0, -0.055), (0.025, 0.24, 0.03)),
    ("tooth0", (0.30, -1.5 * 0.07, -0.10), (0.02, 0.015, 0.09)),
    ("tooth1", (0.30, -0.5 * 0.07, -0.10), (0.02, 0.015, 0.09)),
    ("tooth2", (0.30, 0.5 * 0.07, -0.10), (0.02, 0.015, 0.09)),
    ("tooth3", (0.30, 1.5 * 0.07, -0.10), (0.02, 0.015, 0.09)),
)


def _solve_2link_ik(
    target_base_xyz: tuple[float, float, float],
    robot_pitch_rad: float = 0.0,
    shoulder_offset_xyz: tuple[float, float, float] = (0.292, 0.0, 0.188),
    upper_arm_m: float = 0.338,
    forearm_plus_rake_m: float = 0.560,
    rake_pitch_target_rad: float = -1.15,
) -> dict[str, float]:
    """excavation_core.solve_spot_arm_2link_ik와 동일한 2-Link 해석적 IK + pitch 보정."""
    tx, ty, tz = target_base_xyz
    sx, sy, sz = shoulder_offset_xyz
    dx, dy, dz = tx - sx, ty - sy, tz - sz

    sh0 = max(-1.2, min(1.2, math.atan2(dy, max(0.05, dx))))
    r = math.hypot(dx, dy)
    dist = math.hypot(r, dz)
    l1, l2 = upper_arm_m, forearm_plus_rake_m
    d = max(abs(l1 - l2) + 0.03, min(l1 + l2 - 0.02, dist))

    cos_el = max(-1.0, min(1.0, (d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)))
    el0 = math.acos(cos_el)
    alpha = math.atan2(dz, max(1e-4, r))
    beta = math.atan2(l2 * math.sin(el0), l1 + l2 * math.cos(el0))
    sh1 = -(alpha + beta)
    wr0 = -(rake_pitch_target_rad - (-(sh1 + el0) - robot_pitch_rad))

    return {
        "sh0": sh0,
        "sh1": max(math.radians(-175.0), min(math.radians(30.0), sh1)),
        "el0": max(math.radians(5.0), min(math.radians(175.0), el0)),
        "el1": 0.0,
        "wr0": max(math.radians(-105.0), min(math.radians(105.0), wr0)),
        "wr1": 0.0,
        "f1x": 0.0,
    }


def _apply_semantic(prim, label: str) -> None:
    try:
        from isaacsim.core.utils.semantics import add_labels
        add_labels(prim, [label], instance_name="class")
    except ImportError:
        from isaacsim.core.utils.semantics import add_update_semantics
        add_update_semantics(prim, label, type_label="class")


def _ensure_physics_ground(stage) -> None:
    """동적 낙엽·흙 덩어리가 BurntForestFloor 얇은 메시를 뚫지 않도록 z=0 상면의 투명 물리 바닥 보장."""
    ground_path = "/World/ExcavationPhysicsGround"
    if not stage.GetPrimAtPath(ground_path).IsValid():
        cube = UsdGeom.Cube.Define(stage, ground_path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.5))
        cube.AddScaleOp().Set(Gf.Vec3f(40.0, 40.0, 1.0))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
        cube.MakeInvisible()


def _curved_surface_z(x: float, y: float) -> float:
    """순응·힘제어 검증용 부드러운 코사인 곡면 언덕 높이 z(x, y) [m]."""
    if not ENABLE_CURVED_TERRAIN:
        return 0.0
    dx = (x - CURVE_CENTER_XY[0]) / CURVE_HALF_X
    dy = (y - CURVE_CENTER_XY[1]) / CURVE_HALF_Y
    r2 = dx * dx + dy * dy
    if r2 >= 1.0:
        return 0.0
    return 0.5 * CURVE_PEAK_Z * (1.0 + math.cos(math.pi * math.sqrt(r2)))


def _spawn_curved_terrain(stage) -> None:
    """갈퀴 견인 구간(x=0.34~1.10m)에 9cm 곡면 언덕 메시(/World/TestCurvedTerrain) 생성."""
    mesh_path = "/World/TestCurvedTerrain"
    if stage.GetPrimAtPath(mesh_path).IsValid():
        stage.RemovePrim(mesh_path)
    if not ENABLE_CURVED_TERRAIN:
        return

    nx, ny = 36, 36
    x0, x1 = CURVE_CENTER_XY[0] - CURVE_HALF_X, CURVE_CENTER_XY[0] + CURVE_HALF_X
    y0, y1 = CURVE_CENTER_XY[1] - CURVE_HALF_Y, CURVE_CENTER_XY[1] + CURVE_HALF_Y

    points: list[Gf.Vec3f] = []
    for iy in range(ny + 1):
        vy = y0 + (y1 - y0) * (iy / ny)
        for ix in range(nx + 1):
            vx = x0 + (x1 - x0) * (ix / nx)
            vz = _curved_surface_z(vx, vy)
            points.append(Gf.Vec3f(float(vx), float(vy), float(vz)))

    face_counts: list[int] = []
    face_indices: list[int] = []
    stride = nx + 1
    for iy in range(ny):
        for ix in range(nx):
            i0 = iy * stride + ix
            i1 = i0 + 1
            i2 = i0 + stride + 1
            i3 = i0 + stride
            face_counts.extend([3, 3])
            face_indices.extend([i0, i1, i2, i0, i2, i3])

    mesh = UsdGeom.Mesh.Define(stage, mesh_path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(face_counts)
    mesh.CreateFaceVertexIndicesAttr(face_indices)
    mesh.CreateDisplayColorAttr([(0.55, 0.38, 0.24)])
    if SPAWN_TEST_SOIL_COVER:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    print(
        f"[arm_bridge] 곡면 테스트 지형 생성 완료: {mesh_path} "
        f"(중심={CURVE_CENTER_XY}, 최대높이={CURVE_PEAK_Z*100:.0f}cm)",
        flush=True,
    )


def _spawn_test_soil_cover(stage, xyz: tuple[float, float, float]) -> None:
    """굴착 검증용 하부 exposed_ember + 상부 물리 낙엽·부엽토 덩어리(RigidBody 22개) 생성."""
    import random

    root = "/World/TestExcavationTarget"
    if stage.GetPrimAtPath(root).IsValid():
        stage.RemovePrim(root)
    UsdGeom.Xform.Define(stage, root)

    # 하부 노출 대상 잔불 (곡면 지형 표면에 밀착 배치, 충돌 없음)
    ember_surf_z = xyz[2] + _curved_surface_z(xyz[0], xyz[1])
    ember = UsdGeom.Cylinder.Define(stage, f"{root}/exposed_ember")
    ember.CreateRadiusAttr(0.12)
    ember.CreateHeightAttr(0.016)
    ember.CreateAxisAttr("Z")
    ember.CreateDisplayColorAttr([(0.98, 0.28, 0.04)])
    UsdGeom.XformCommonAPI(ember).SetTranslate(Gf.Vec3d(xyz[0], xyz[1], ember_surf_z + 0.008))
    _apply_semantic(ember.GetPrim(), "exposed_ember")

    # 상부 물리 낙엽·흙 조각 22개 (실제 RigidBody + CollisionAPI → 갈퀴에 걸려 물리적으로 끌림)
    # 초기 겹침이 있으면 Play 첫 스텝의 depenetration으로 사방에 튀므로, 층마다 중심 1개 + 링 배치로
    # 외접원(어떤 yaw에도 덮는 반경) 사이 간격을 보장하고, 층 간격은 두께 + 기울기 여유를 둔다.
    rng = random.Random(42)
    pile_root = f"{root}/soil_cover_pile"
    UsdGeom.Xform.Define(stage, pile_root)
    max_side, max_tilt_deg = 0.08, 8.0
    max_rb = math.hypot(max_side, max_side) / 2.0            # 외접원 반경 최대 0.0566 m
    tilt_rise = max_rb * math.sin(math.radians(max_tilt_deg))  # 기울기에 따른 모서리 상하 변위
    layer_pitch = 0.042 + 2.0 * tilt_rise + 0.004             # 최대 두께 + 기울기 여유 + 4 mm 간격
    ring_r = 0.135                                            # 링 7개 인접 중심 거리 0.117 m > 2*max_rb
    layers = (8, 8, 6)                                        # 층별 개수 (중심 1 + 링), 합계 22
    i = 0
    for layer, count in enumerate(layers):
        n_ring = count - 1
        offset = layer * math.pi / n_ring                     # 층마다 엇갈려 쌓기
        for k in range(count):
            if k == 0:
                px, py = xyz[0], xyz[1]
            else:
                angle = offset + 2.0 * math.pi * (k - 1) / n_ring
                px = xyz[0] + ring_r * math.cos(angle)
                py = xyz[1] + ring_r * math.sin(angle)
            sx = rng.uniform(0.055, max_side)
            sy = rng.uniform(0.055, max_side)
            sz = rng.uniform(0.025, 0.042)
            surf_z = xyz[2] + _curved_surface_z(px, py)
            pz = surf_z + 0.025 + tilt_rise + layer * layer_pitch + sz * 0.5

            clod = UsdGeom.Cube.Define(stage, f"{pile_root}/clod_{i:02d}")
            i += 1
            clod.CreateSizeAttr(1.0)
            clod.AddTranslateOp().Set(Gf.Vec3d(px, py, pz))
            clod.AddRotateXYZOp().Set(Gf.Vec3f(rng.uniform(-max_tilt_deg, max_tilt_deg),
                                               rng.uniform(-max_tilt_deg, max_tilt_deg), rng.uniform(0, 180)))
            clod.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
            # 낙엽·탄 흙 색감 다양화
            c_val = rng.uniform(0.08, 0.22)
            clod.CreateDisplayColorAttr([(c_val * 1.15, c_val * 0.85, c_val * 0.62)])

            prim = clod.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.CollisionAPI.Apply(prim)
            mass_api = UsdPhysics.MassAPI.Apply(prim)
            mass_api.CreateMassAttr(rng.uniform(0.03, 0.07))
            # 갈퀴·로봇과 순간 겹쳐도 30~70 g 덩어리가 튀지 않도록 겹침 해소 속도 제한
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateMaxDepenetrationVelocityAttr(CLOD_MAX_DEPENETRATION_VEL)
            _apply_semantic(prim, "soil_cover")


def _create_rake_kinematic_collider(stage) -> tuple:
    """Articulation 바깥의 독립 Kinematic 복합 충돌체 생성 (갈퀴 mount·bar·4발 tooth 실제 형상 1:1 반영)."""
    col_path = "/World/RakePhysicsCollider"
    if stage.GetPrimAtPath(col_path).IsValid():
        stage.RemovePrim(col_path)

    root_xf = UsdGeom.Xform.Define(stage, col_path)
    t_op = root_xf.AddTranslateOp()
    o_op = root_xf.AddOrientOp()
    t_op.Set(Gf.Vec3d(0.0, 0.0, 1.5))
    o_op.Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    root_prim = root_xf.GetPrim()
    rb = UsdPhysics.RigidBodyAPI.Apply(root_prim)
    rb.CreateKinematicEnabledAttr(True)

    # Spot 본체/다리와의 물리 충돌(끼임·틀어짐) 방지: /World/Spot 전체와 충돌 쌍 제외
    spot_prim = stage.GetPrimAtPath(SPOT_PATH)
    if spot_prim.IsValid():
        fp = UsdPhysics.FilteredPairsAPI.Apply(root_prim)
        fp.CreateFilteredPairsRel().AddTarget(spot_prim.GetPath())

    for name, center, size in RAKE_PARTS:
        if name == "mount":
            # mount 막대는 Spot 앞다리/몸체와 겹치기 쉬우므로 시각 전용으로 두고, bar + 4발 tooth만 물리 충돌체 생성
            continue
        part = UsdGeom.Cube.Define(stage, f"{col_path}/{name}")
        part.CreateSizeAttr(1.0)
        part.AddTranslateOp().Set(Gf.Vec3d(*center))
        part.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(part.GetPrim())
        part.CreatePurposeAttr(UsdGeom.Tokens.guide)
        part.MakeInvisible()

    return col_path, t_op, o_op


def _find_body_path(stage, spot_root: str) -> str:
    """SpotFlatTerrainPolicy가 생성한 실제 body 프림 경로 탐색."""
    direct = f"{spot_root}/body"
    if stage.GetPrimAtPath(direct).IsValid():
        return direct
    root_prim = stage.GetPrimAtPath(spot_root)
    if root_prim.IsValid():
        for p in Usd.PrimRange(root_prim):
            if p.GetName() == "body":
                return str(p.GetPath())
    return direct


def _build_arm_and_rake_rig(stage, body_path: str) -> dict[str, tuple]:
    """prepare_spot.py와 동일한 spot_with_arm 링크 형상 + 4발 갈퀴를 /World/Spot/body 아래 계층형 Xform으로 부착.

    Returns:
        관절키(sh0..f1x) -> (rot_op, axis_str) 딕셔너리.
    """
    # Script Editor에서는 __file__이 /tmp/carb.*/script_*.py로 잡히므로 저장소 경로를 직접 탐색
    candidates = [
        Path.home() / "rokey3_ws/Fire_Digger/isaac_sim/rl/.assets/spot_with_arm.usd",
        Path.home() / "Fire_Digger/isaac_sim/rl/.assets/spot_with_arm.usd",
        Path("/home/rokey/Fire_Digger/isaac_sim/rl/.assets/spot_with_arm.usd"),
    ]
    try:
        candidates.insert(0, Path(__file__).resolve().parent / "rl" / ".assets" / "spot_with_arm.usd")
    except NameError:
        pass
    arm_usd = next((p for p in candidates if p.is_file()), None)
    if arm_usd is None:
        raise FileNotFoundError(f"spot_with_arm.usd 없음: {candidates} → prepare_spot.py 실행 필요")

    rig_root = f"{body_path}/arm_rig"
    if stage.GetPrimAtPath(rig_root).IsValid():
        stage.RemovePrim(rig_root)
    UsdGeom.Xform.Define(stage, rig_root)

    arm_stage = Usd.Stage.Open(str(arm_usd))
    parent_arm_prim = "/spot/base"
    cur_usd_path = rig_root
    joint_ops: dict[str, tuple] = {}

    for key in ARM_KEYS:
        joint = UsdPhysics.RevoluteJoint.Get(arm_stage, f"{parent_arm_prim}/arm0_{key}")
        local_pos = joint.GetLocalPos0Attr().Get()
        axis = str(joint.GetAxisAttr().Get())
        target_link_path = str(joint.GetBody1Rel().GetTargets()[0])
        link_name = arm_stage.GetPrimAtPath(target_link_path).GetName()

        cur_usd_path = f"{cur_usd_path}/{link_name}"
        xf = UsdGeom.Xform.Define(stage, cur_usd_path)
        xf.AddTranslateOp().Set(Gf.Vec3d(float(local_pos[0]), float(local_pos[1]), float(local_pos[2])))
        if axis == "X":
            rot_op = xf.AddRotateXOp()
        elif axis == "Y":
            rot_op = xf.AddRotateYOp()
        else:
            rot_op = xf.AddRotateZOp()
        rot_op.Set(float(STOW_DEG[key]))
        joint_ops[key] = (rot_op, axis)

        # 원본 visuals의 실제 타입(Mesh 또는 Xform)을 그대로 유지해 생성 (Xform 강제 시 Mesh가 사라짐)
        src_vis = arm_stage.GetPrimAtPath(f"{target_link_path}/visuals")
        vis_type = src_vis.GetTypeName() if src_vis.IsValid() else "Mesh"
        vis_prim = stage.DefinePrim(f"{cur_usd_path}/visuals", vis_type)
        vis_prim.GetReferences().AddReference(str(arm_usd), f"{target_link_path}/visuals")

        # 부분 참조 시 /spot/Looks 재질이 빠지는 현상 보완: Spot Arm 특유의 무광 다크그레이 재질 바인딩
        from pxr import Sdf, UsdShade
        arm_mat_path = "/World/Looks/SpotArmDark"
        if not stage.GetPrimAtPath(arm_mat_path).IsValid():
            mat = UsdShade.Material.Define(stage, arm_mat_path)
            sh = UsdShade.Shader.Define(stage, f"{arm_mat_path}/Shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.10, 0.11, 0.12))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
            sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.35)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(vis_prim).Bind(
            UsdShade.Material(stage.GetPrimAtPath(arm_mat_path)),
            UsdShade.Tokens.strongerThanDescendants,
        )

        # wr1(손목) 끝에 prepare_spot.py와 동일한 4발 갈퀴 부착
        if key == "wr1":
            rake_path = f"{cur_usd_path}/rake"
            UsdGeom.Xform.Define(stage, rake_path)

            for name, center, size in RAKE_PARTS:
                cube = UsdGeom.Cube.Define(stage, f"{rake_path}/{name}")
                cube.CreateSizeAttr(1.0)
                cube.AddTranslateOp().Set(Gf.Vec3d(*center))
                cube.AddScaleOp().Set(Gf.Vec3f(*size))
                cube.CreateDisplayColorAttr([(0.24, 0.26, 0.28)])

        parent_arm_prim = target_link_path

    print(f"[arm_bridge] Spot Arm + 갈퀴 부착 완료: {rig_root} ({len(joint_ops)}축)", flush=True)
    return joint_ops


def _bind_foot_material(stage):
    """Smooth 시험용이다. 인스턴스 내부 구체에 상속되도록 충돌 그룹에만 바인딩한다."""
    from pxr import UsdShade

    if os.environ.get("FIRE_DIGGER_FOOT_GRIP", "1") == "0":
        print("[arm_bridge] 기존 Spot 발 재질 사용", flush=True)
        return
    mat = UsdShade.Material.Define(stage, SPOT_PATH + "/SmoothFootMaterial")
    physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    physics.CreateStaticFrictionAttr(1.0)
    physics.CreateDynamicFrictionAttr(0.8)
    physics.CreateRestitutionAttr(0.)
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("average")
    for leg in ("fl", "fr", "hl", "hr"):
        group = stage.GetPrimAtPath(f"{SPOT_PATH}/{leg}_foot/collisions")
        if not group:
            raise RuntimeError(f"{leg} 발 충돌 그룹 누락")
        UsdShade.MaterialBindingAPI.Apply(group).Bind(
            mat, UsdShade.Tokens.strongerThanDescendants, "physics")
        shapes = [p for p in Usd.PrimRange(group, Usd.TraverseInstanceProxies())
                  if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not shapes or any(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0].GetPath()
                             != mat.GetPath() for p in shapes):
            raise RuntimeError(f"{leg} 발 물리 재질 연결 실패")
    print("[arm_bridge] 발 4개 정지 1.00 · 운동 0.80 · average", flush=True)


def _slope_motion(surface, pos, quat, cmd, velocity):
    """몸통 부근 지면을 근사하고 수평 속도를 내리막 방향으로 투영한다. 단위는 도와 m/s다."""
    x, y = pos[:2]
    span = .25
    gx = (surface(x+span, y) - surface(x-span, y)) / (2*span)
    gy = (surface(x, y+span) - surface(x, y-span)) / (2*span)
    grade = math.hypot(gx, gy)
    if grade < 1e-6:
        return 0., 0., 0.
    w, i, j, k = quat
    yaw = math.atan2(2*(w*k+i*j), 1-2*(j*j+k*k))
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy = c*cmd[0]-s*cmd[1], s*cmd[0]+c*cmd[1]
    return (math.degrees(math.atan(grade)), -(gx*vx + gy*vy)/grade,
            -(gx*velocity[0] + gy*velocity[1])/grade)


def _stage_terrain(stage):
    """직접 연 Smooth 씬도 사용 중인 지형 레이어에서 높이맵을 찾는다."""
    terrain = stage.GetPrimAtPath("/World/PostFireWorld/Terrain")
    if terrain:
        for spec in terrain.GetPrimStack():
            path = Path(spec.layer.realPath)
            if path.name in ("Spot_STEP2_refined_smooth.usdc", "Spot_STEP2_refined_smooth_v2.usdc",
                             "Spot_STEP2_refined_smooth_v2_low.usdc"):
                return path.parent
    return None


def _footprint(x, y, yaw):
    """몸통과 발 주변을 로봇의 시작 방향에 맞춰 월드 좌표로 변환한다."""
    c, s = math.cos(yaw), math.sin(yaw)
    for dx, dy in ((0., 0.), (-.35, -.2), (-.35, .2), (.35, -.2), (.35, .2)):
        yield x + c*dx - s*dy, y + s*dx + c*dy


def _spawn_ground(query, x, y, yaw=0.):
    """몸통과 네 발 근처에서 Spot·갈퀴를 제외한 최고 충돌면의 높이를 구한다."""
    heights = []
    for px, py in _footprint(x, y, yaw):
        hits = []

        def collect(hit):
            root = str(hit.collision)
            if not root.startswith(("/World/Spot/", "/World/RakePhysicsCollider/")) and root != SPOT_PATH:
                hits.append(float(hit.position[2]))
            return True

        query.raycast_all((float(px), float(py), 20.), (0., 0., -1.), 50., collect)
        if not hits or not math.isfinite(max(hits)):
            raise RuntimeError(f"스폰 지점 충돌면 없음 ({px:.2f}, {py:.2f})")
        heights.append(max(hits))
    return max(heights)


def _smooth_height(folder):
    """Smooth 높이맵의 월드 좌표를 이중선형 보간한다. 낙엽 장식은 제외한다."""
    meta = json.loads((folder / "terrain_meta.json").read_text())
    heights = np.load(folder / "terrain_height.npy")
    if list(heights.shape) != meta["shape"] or not np.isfinite(heights).all():
        raise ValueError("Smooth 높이맵 불일치")
    rows, cols = heights.shape
    step = meta["resolution"]

    def sample(x, y):
        u = min(cols - 1, max(0., (x - meta["origin_x"]) / step))
        v = min(rows - 1, max(0., (y - meta["origin_y"]) / step))
        i, j = min(int(u), cols - 2), min(int(v), rows - 2)
        a, b = u - i, v - j
        return float((1-b) * ((1-a)*heights[j,i] + a*heights[j,i+1])
                     + b * ((1-a)*heights[j+1,i] + a*heights[j+1,i+1]))

    return sample


class SpotArmExcavateBridge:
    """SpotFlatTerrainPolicy(노란 Spot 12축) + 계층형 Spot Arm & 갈퀴 굴착 브리지."""

    def __init__(self, terrain_dir=None, spawn_xy=None, spawn_yaw=0.) -> None:
        self.spawn_yaw = spawn_yaw
        self.spawn_q = np.array([math.cos(spawn_yaw/2), 0., 0., math.sin(spawn_yaw/2)])
        self.surface = _smooth_height(terrain_dir) if terrain_dir is not None else None
        self.publish_odom = PUBLISH_ODOM and self.surface is None
        self.spawn = SPAWN_XYZ
        if self.surface:
            x, y = spawn_xy
            highest = max(self.surface(px, py) for px, py in _footprint(x, y, spawn_yaw))
            self.spawn = (x, y, highest + .55)
        self.world = None
        self.spot = None
        self.ready = False
        self.init_fail = 0
        self.init_failed = False
        self.joint_ops: dict[str, tuple] = {}
        self.litter_rake = None  # litter-arm에서만 갈퀴 궤적을 낙엽에 반영한다.
        self.rake_root_path: str = ""
        self.rake_col_ops = None           # (col_path, translate_op, orient_op)
        self.rake_contact_sensor = None
        self.contact_sensor_available = False

        self.node = None
        self.arm_status_pub = None
        self.odom_pub = None
        self._tl_sub = None
        self._update_sub = None

        self.cmd_vel = np.zeros(3, dtype=np.float32)
        self.last_cmd_t = 0.0
        self.arm_state = "STOWED"
        self.arm_cur = np.array([STOW_RAD[k] for k in ARM_KEYS], dtype=np.float32)
        self.phase_waypoints: list[np.ndarray] = []
        self.target_final_state = "STOWED"
        self.last_status_t = 0.0
        self.last_odom_t = 0.0
        self.next_slope_log = 0.
        self.last_update_t = 0.0

        # 힘/순응 제어 상태
        self.cur_dig_depth = 0.05
        self.cur_pitch_rad = 0.0
        self.cur_target_base_xyz = [0.80, 0.0, -0.45]
        self.fallback_plant_z = -0.45
        self.force_descend_active = False
        self.force_descend_elapsed = 0.0
        self.force_hold_active = False
        self.last_fz = 0.0
        self.last_fx = 0.0
        self.fz_filt = 0.0
        self.fx_filt = 0.0
        self.pitch_filt = 0.0
        self.last_terrain_z = 0.0
        self.last_tip_z = 0.0

    def _dict_to_vec(self, d: dict[str, float]) -> np.ndarray:
        return np.array([d[k] for k in ARM_KEYS], dtype=np.float32)

    def _apply_arm_angles(self) -> None:
        for i, key in enumerate(ARM_KEYS):
            if key in self.joint_ops:
                rot_op, _ = self.joint_ops[key]
                attr = rot_op.GetAttr()
                if not attr or not attr.GetPrim().IsValid():
                    self.cleanup()
                    return
                rot_op.Set(float(math.degrees(self.arm_cur[i])))

    def _robot_body_z_and_pitch(self, forward=0., lateral=0.) -> tuple[float, float]:
        if self.spot is None or not self.ready:
            return 0.52, 0.0
        pos, q = self.spot.robot.get_world_pose()
        w, x, y, z = (float(v) for v in q)
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
        height = float(pos[2])
        if self.surface:
            yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            c, s = math.cos(yaw), math.sin(yaw)
            height -= self.surface(pos[0]+c*forward-s*lateral, pos[1]+s*forward+c*lateral)
        return height, pitch

    def _sync_rake_collider(self) -> None:
        """시각 갈퀴 루트 변환을 복합 Kinematic 충돌체에 1:1 동기화 (STOW/RETRACT 중에는 상공 대기해 Spot 간섭 차단)."""
        sweeping = self.arm_state == "PLANTED" and self.force_hold_active
        if self.litter_rake is not None and not sweeping:
            self.litter_rake.reset_path()
        if not self.rake_root_path or self.rake_col_ops is None:
            return
        col_path, t_op, o_op = self.rake_col_ops
        stage = omni.usd.get_context().get_stage()
        if not stage.GetPrimAtPath(col_path).IsValid():
            return
        if self.arm_state in ("STOWED", "RETRACTING"):
            t_op.Set(Gf.Vec3d(0.0, 0.0, 5.0))
            return
        rake_prim = stage.GetPrimAtPath(self.rake_root_path)
        if not rake_prim.IsValid():
            return
        xf_mat = UsdGeom.Xformable(rake_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        tr = xf_mat.ExtractTranslation()
        rot_q = xf_mat.RemoveScaleShear().ExtractRotationQuat()
        im = rot_q.GetImaginary()

        # 갈퀴 4발 끝단의 월드 z 최솟값을 확인해 바닥(z=0) 아래로 내려가지 않게 보정
        # Smooth에서는 각 끝단 바로 아래의 지면을 기준으로 보정한다.
        tips = [
            xf_mat.Transform(Gf.Vec3d(c[0], c[1], c[2] - s[2] * 0.5))
            for name, c, s in RAKE_PARTS
            if name.startswith("tooth")
        ]
        clearance = min(z - (self.surface(x, y) if self.surface else 0.) for x, y, z in tips)
        z_lift = max(0.0, 0.002 - clearance)
        if sweeping and self.litter_rake is not None:
            self.litter_rake.update([(x, y, z + z_lift) for x, y, z in tips])

        t_op.Set(Gf.Vec3d(float(tr[0]), float(tr[1]), float(tr[2]) + z_lift))
        o_op.Set(Gf.Quatf(float(rot_q.GetReal()), float(im[0]), float(im[1]), float(im[2])))

    def _init_contact_sensor(self) -> None:
        """갈퀴 복합 충돌체에 PhysX ContactSensor 부착 (실패 시 거리 기반 폴백 유지)."""
        try:
            from isaacsim.sensors.physics import ContactSensor

            self.rake_contact_sensor = ContactSensor(
                prim_path="/World/RakePhysicsCollider/ContactSensor",
                name="rake_contact_sensor",
                min_threshold=0.1,
                max_threshold=1000.0,
                radius=-1.0,
            )
            self.rake_contact_sensor.initialize()
            self.contact_sensor_available = True
            print("[arm_bridge] ContactSensor 초기화 완료 → 힘/순응 제어 활성", flush=True)
        except Exception as exc:
            self.rake_contact_sensor = None
            self.contact_sensor_available = False
            print(f"[arm_bridge] ContactSensor 미사용 ({exc}) → 거리 기반 안전 폴백 사용", flush=True)

    def _read_rake_forces(self) -> tuple[bool, float, float]:
        """갈퀴 접촉 여부 및 (수직 반력 fz, 수평 저항 fx) [N] 반환 (PhysX ContactSensor + 곡면 침투 모델 결합)."""
        in_contact = False
        fz = 0.0
        fx = 0.0

        # 1) PhysX ContactSensor (동적 낙엽·장애물 반력)
        if self.contact_sensor_available and self.rake_contact_sensor is not None:
            try:
                reading = self.rake_contact_sensor.get_current_frame()
                if reading and reading.get("in_contact", False):
                    force = reading.get("force", (0.0, 0.0, 0.0))
                    in_contact = True
                    fx = abs(float(force[0]))
                    fz = abs(float(force[2]))
            except Exception:
                pass

        # 2) 곡면 지형 표면 침투 기반 물리 반력 모델 (Kinematic↔Static 반력 보완)
        if self.rake_root_path:
            stage = omni.usd.get_context().get_stage()
            rake_prim = stage.GetPrimAtPath(self.rake_root_path)
            if rake_prim.IsValid():
                xf_mat = UsdGeom.Xformable(rake_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                max_pen = 0.0
                best_surf_z = -math.inf if self.surface else 0.0
                min_tip_z = 9.9
                for name, c, s in RAKE_PARTS:
                    if not name.startswith("tooth"):
                        continue
                    pt = xf_mat.Transform(Gf.Vec3d(c[0], c[1], c[2] - s[2] * 0.5))
                    wx, wy, wz = float(pt[0]), float(pt[1]), float(pt[2])
                    sz = (self.surface or _curved_surface_z)(wx, wy)
                    pen = sz - wz
                    if wz < min_tip_z:
                        min_tip_z = wz
                    if pen > max_pen:
                        max_pen = pen
                        best_surf_z = sz
                    elif max_pen == 0.0 and sz > best_surf_z:
                        best_surf_z = sz
                self.last_terrain_z = best_surf_z
                self.last_tip_z = min_tip_z if min_tip_z < 9.0 else 0.0
                if max_pen > 0.0:
                    terrain_fz = SOIL_STIFFNESS_N_PER_M * max_pen
                    terrain_fx = SOIL_FRICTION_MU * terrain_fz
                    in_contact = True
                    fz = max(fz, terrain_fz)
                    fx = max(fx, terrain_fx)

        return in_contact, fz, fx

    def _on_arm_cmd(self, msg) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        cmd = str(data.get("cmd", "")).upper()
        if cmd == "POSITION":
            t_xyz = tuple(float(v) for v in data.get("target_base_xyz", [0.80, 0.0, -0.50]))
            dig_depth = float(data.get("dig_depth_m", 0.05))
            x_plant = min(0.92, t_xyz[0] + 0.14)
            body_z, pitch = self._robot_body_z_and_pitch(x_plant, t_xyz[1])
            tip_world_z = 0.08 if dig_depth <= 0.08 else 0.055
            z_plant_base = max(-body_z + 0.03, tip_world_z - body_z)
            hover_z = z_plant_base + 0.44

            self.cur_dig_depth = dig_depth
            self.cur_pitch_rad = pitch
            self.fallback_plant_z = z_plant_base
            self.cur_target_base_xyz = [x_plant, t_xyz[1], hover_z]

            # 1) 준비 위치(hover)로 이동 후, _on_update에서 접촉력이 느껴질 때까지 하강
            hover_xyz = (x_plant, t_xyz[1], hover_z)
            self.phase_waypoints = [
                self._dict_to_vec(_solve_2link_ik(hover_xyz, pitch, rake_pitch_target_rad=RAKE_PITCH_HOVER_RAD)),
            ]
            self.arm_state = "POSITIONING"
            self.target_final_state = "POSITIONING"
            self.force_descend_active = True
            self.force_descend_elapsed = 0.0
            self.force_hold_active = False
            self.fz_filt = 0.0
            self.fx_filt = 0.0
            self.pitch_filt = pitch
            mode_str = "1차(얕은 쓸기)" if dig_depth <= 0.08 else "2차(강한 파기)"
            print(f"[arm_bridge] POSITION 수신 [{mode_str}]: x={x_plant:.2f}m, fallback_z={z_plant_base:.2f}m", flush=True)
        elif cmd == "HOLD":
            self.phase_waypoints = []
            self.force_descend_active = False
            self.force_hold_active = True
        elif cmd == "RETRACT":
            self.force_descend_active = False
            self.force_hold_active = False
            body_z, pitch = self._robot_body_z_and_pitch(*self.cur_target_base_xyz[:2])
            # 현재 갈퀴 높이(cur_target_base_xyz[2])에서 위로 +0.20m 수직 상승 (곡면 위에서도 아래로 꽂히지 않음)
            lift_z = min(0.25, max(self.cur_target_base_xyz[2] + 0.20, 0.30 - body_z))
            lift_x = max(0.65, min(0.85, self.cur_target_base_xyz[0]))
            lift_vec = self._dict_to_vec(_solve_2link_ik((lift_x, self.cur_target_base_xyz[1], lift_z), pitch))
            stow_vec = self._dict_to_vec(STOW_RAD)
            self.phase_waypoints = [lift_vec, stow_vec]
            self.arm_state = "RETRACTING"
            self.target_final_state = "STOWED"
            print(f"[arm_bridge] RETRACT 수신 → 수직 상승(z={lift_z:.2f}m) 후 STOW 복귀", flush=True)
        elif cmd == "EXPOSE":
            # 물리 낙엽·흙 덩어리는 갈퀴가 실제로 뒤로 끌어당겨 노출하므로 인위적 삭제를 하지 않음
            print("[arm_bridge] EXPOSE 구간 도달 (물리 갈퀴 견인으로 낙엽 제거 진행 중)", flush=True)

    def _on_cmd_vel(self, msg) -> None:
        self.cmd_vel[0] = max(-0.5, min(0.8, float(msg.linear.x)))
        self.cmd_vel[1] = max(-0.3, min(0.3, float(msg.linear.y)))
        self.cmd_vel[2] = max(-0.8, min(0.8, float(msg.angular.z)))
        self.last_cmd_t = time.monotonic()

    def _on_stop(self, _event) -> None:
        if self.litter_rake is not None:
            self.litter_rake.reset_path()
        # Pause 후 계속할 때는 주행 위치를 유지한다. Stop 후에만 재배치한다.
        self.ready = self.init_failed = False
        self.init_fail = 0
        self.cmd_vel.fill(0)
        self.last_cmd_t = 0.

    def _initialize_stance(self):
        from omni.physx import get_physx_scene_query_interface

        x, y, _ = self.spawn
        ground = _spawn_ground(get_physx_scene_query_interface(), x, y, self.spawn_yaw)
        self.spot.initialize()
        robot = self.spot.robot
        rest = np.asarray(self.spot.default_pos, dtype=np.float32)
        if rest.shape != (12,) or len(robot.dof_names) != 12 or not np.isfinite(rest).all():
            raise RuntimeError(f"Spot 12축 기립 자세 불일치: {robot.dof_names}")
        zero = np.zeros_like(rest)
        robot.set_joints_default_state(rest, zero)
        self.spot.post_reset()
        xyz = np.array([x, y, ground + .55])
        robot.set_world_pose(xyz, self.spawn_q.copy())
        robot.set_linear_velocity(np.zeros(3))
        robot.set_angular_velocity(np.zeros(3))
        robot.set_joint_positions(rest)
        robot.set_joint_velocities(zero)
        self.spot._previous_action.fill(0)
        self.spot._policy_counter = 0
        self.spot.forward(PHYSICS_DT, np.zeros(3))
        actual, _ = robot.get_world_pose()
        if not np.isfinite(actual).all() or abs(actual[2] - xyz[2]) > .05:
            raise RuntimeError(f"스폰 위치 적용 실패: 목표 {xyz}, 실제 {actual}")
        print(f"[arm_bridge] 기립 초기화 완료 · 지면 {ground:.3f} m · 몸통 {actual[2]:.3f} m · 12축", flush=True)

    def _on_physics_step(self, step_size: float) -> None:
        if self.init_failed:
            return
        if not self.ready:
            try:
                self._initialize_stance()
                self.ready = True
            except Exception as exc:
                self.init_fail += 1
                if self.init_fail == 1:
                    print(f"[arm_bridge] 첫 초기화 실패: {type(exc).__name__}: {exc}", flush=True)
                if self.init_fail >= 10:
                    import traceback
                    self.init_failed = True
                    traceback.print_exc()
                    print("[arm_bridge] 초기화 10회 실패 · 일시정지. Stop 후 Spot 물리 루트와 충돌면 확인", flush=True)
                    omni.timeline.get_timeline_interface().pause()
            return

        cmd = self.cmd_vel if (time.monotonic() - self.last_cmd_t) <= CMD_TIMEOUT_S else np.zeros(3)
        self.spot.forward(step_size, cmd)
        now = time.monotonic()
        if self.surface and now >= self.next_slope_log:
            self.next_slope_log = now + 1.
            robot = self.spot.robot
            pos, q = robot.get_world_pose()
            angle, requested, measured = _slope_motion(
                self.surface, pos, q, cmd, robot.get_linear_velocity())
            print(f"[slope] xy=({pos[0]:.2f},{pos[1]:.2f}) slope={angle:.1f}deg "
                  f"cmd=({cmd[0]:.2f},{cmd[1]:.2f},{cmd[2]:.2f}) "
                  f"downhill_cmd={requested:.3f} downhill_actual={measured:.3f} m/s "
                  f"arm={self.arm_state}", flush=True)

    def _on_update(self, event) -> None:
        if self.node is None:
            return
        import rclpy
        from nav_msgs.msg import Odometry
        from std_msgs.msg import String

        rclpy.spin_once(self.node, timeout_sec=0.0)
        if not self.ready or not omni.timeline.get_timeline_interface().is_playing():
            return

        now = time.monotonic()
        if self.last_update_t <= 0.0:
            dt = 0.02
        else:
            dt = max(1e-3, min(0.25, now - self.last_update_t))
        self.last_update_t = now
        in_contact, fz, fx = self._read_rake_forces()
        self.fz_filt = FORCE_LPF_ALPHA * fz + (1.0 - FORCE_LPF_ALPHA) * self.fz_filt
        self.fx_filt = FORCE_LPF_ALPHA * fx + (1.0 - FORCE_LPF_ALPHA) * self.fx_filt
        self.last_fz, self.last_fx = self.fz_filt, self.fx_filt

        if self.phase_waypoints:
            goal = self.phase_waypoints[0]
            diff = goal - self.arm_cur
            max_step = ARM_SLEW_RATE_RAD_S * dt
            self.arm_cur = self.arm_cur + np.clip(diff, -max_step, max_step)
            self._apply_arm_angles()
            if float(np.max(np.abs(goal - self.arm_cur))) < 0.015:
                self.phase_waypoints.pop(0)
                if not self.phase_waypoints and not self.force_descend_active:
                    self.arm_state = self.target_final_state
        elif self.force_descend_active:
            # 힘 기반 하강: 지면 반력이 임계치를 넘을 때까지 하강 (센서 미작동/타임아웃 시 fallback_plant_z 폴백)
            self.force_descend_elapsed += dt
            contact_thresh = FORCE_CONTACT_SHALLOW_N if self.cur_dig_depth <= 0.08 else FORCE_CONTACT_DEEP_N
            if in_contact and fz >= contact_thresh:
                self.force_descend_active = False
                self.arm_state = "PLANTED"
                print(f"[arm_bridge] 지면 접촉 감지(Fz={fz:.1f}N >= {contact_thresh:.1f}N) → PLANTED", flush=True)
            else:
                self.cur_target_base_xyz[2] = max(
                    self.fallback_plant_z,
                    self.cur_target_base_xyz[2] - FORCE_DESCEND_RATE_MPS * dt,
                )
                _, pitch = self._robot_body_z_and_pitch()
                goal = self._dict_to_vec(
                    _solve_2link_ik(tuple(self.cur_target_base_xyz), pitch, rake_pitch_target_rad=RAKE_PITCH_DIG_RAD)
                )
                max_step = ARM_SLEW_RATE_RAD_S * dt
                self.arm_cur = self.arm_cur + np.clip(goal - self.arm_cur, -max_step, max_step)
                self._apply_arm_angles()

                reached_fallback = self.cur_target_base_xyz[2] <= (self.fallback_plant_z + 1e-4)
                timed_out = self.force_descend_elapsed >= FORCE_SENSOR_TIMEOUT_S
                if (reached_fallback and float(np.max(np.abs(goal - self.arm_cur))) < 0.02) or timed_out:
                    self.force_descend_active = False
                    self.arm_state = "PLANTED"
                    print(f"[arm_bridge] 안전 폴백 높이 도달(z={self.cur_target_base_xyz[2]:.2f}m) → PLANTED", flush=True)
        elif self.force_hold_active and (self.contact_sensor_available or ENABLE_CURVED_TERRAIN or self.surface is not None):
            # DIGGING 중 순응(어드미턴스) 제어: EMA 필터 + 불감대 적용으로 떨림 없이 곡면 추종
            if in_contact and self.fx_filt > FORCE_OBSTRUCT_X_N:
                self.arm_state = "OBSTRUCTED"
                self.force_hold_active = False
                print(f"[arm_bridge] 수평 장애물 저항 초과(Fx={self.fx_filt:.1f}N) → OBSTRUCTED", flush=True)
            else:
                f_target = FORCE_TARGET_SHALLOW_N if self.cur_dig_depth <= 0.08 else FORCE_TARGET_DEEP_N
                if not in_contact and self.fz_filt < 1.0:
                    # 내리막에서 공중에 뜬 경우: Fz=0 포화로 인한 느린 하강 방지 → 빠른 재접촉 하강
                    dz = -FORCE_RECONTACT_RATE_MPS * dt
                else:
                    err_f = self.fz_filt - f_target
                    if abs(err_f) < FORCE_DEADBAND_N:
                        dz = 0.0
                    else:
                        dz = FORCE_ADMITTANCE_GAIN * err_f * dt
                if self.fx_filt > FORCE_DRAG_RELIEF_X_N:
                    dz += 0.04 * dt
                dz = max(-0.035, min(0.025, dz))
                z_min = self.fallback_plant_z - 0.08
                z_max = self.fallback_plant_z + 0.45
                self.cur_target_base_xyz[2] = max(z_min, min(z_max, self.cur_target_base_xyz[2] + dz))
                _, raw_pitch = self._robot_body_z_and_pitch()
                self.pitch_filt = 0.25 * raw_pitch + 0.75 * self.pitch_filt
                goal = self._dict_to_vec(
                    _solve_2link_ik(tuple(self.cur_target_base_xyz), self.pitch_filt, rake_pitch_target_rad=RAKE_PITCH_DIG_RAD)
                )
                max_step = ARM_SLEW_RATE_RAD_S * dt
                self.arm_cur = self.arm_cur + np.clip(goal - self.arm_cur, -max_step, max_step)
                self._apply_arm_angles()

        # 매 프레임 갈퀴 물리 충돌체를 시각 갈퀴 위치에 동기화 (후진 견인 중 낙엽을 실제로 긁어냄)
        self._sync_rake_collider()

        now = time.monotonic()
        if now - self.last_status_t >= 0.05:  # 20 Hz
            self.last_status_t = now
            msg = String()
            msg.data = json.dumps({
                "state": self.arm_state,
                "max_joint_error_rad": 0.01,
                "contact": self.arm_state == "PLANTED",
                "force_z_n": round(self.last_fz, 2),
                "force_x_n": round(self.last_fx, 2),
                "terrain_z_m": round(self.last_terrain_z, 4),
                "rake_tip_z_m": round(self.last_tip_z, 4),
                "force_control_active": bool(self.contact_sensor_available or ENABLE_CURVED_TERRAIN or self.surface is not None),
            })
            self.arm_status_pub.publish(msg)

        if self.publish_odom and self.ready and self.spot is not None and (now - self.last_odom_t >= 0.033):
            self.last_odom_t = now
            pos, quat = self.spot.robot.get_world_pose()
            lin_vel = self.spot.robot.get_linear_velocity()
            ang_vel = self.spot.robot.get_angular_velocity()
            # 월드 선속도를 base_link 전방 속도로 변환
            w, x, y, z = (float(v) for v in quat)
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            vx_b = float(lin_vel[0]) * math.cos(yaw) + float(lin_vel[1]) * math.sin(yaw)

            odom = Odometry()
            odom.header.frame_id = "odom"
            odom.child_frame_id = "base_link"
            odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = (
                float(pos[0]), float(pos[1]), float(pos[2])
            )
            odom.pose.pose.orientation.w, odom.pose.pose.orientation.x = w, x
            odom.pose.pose.orientation.y, odom.pose.pose.orientation.z = y, z
            odom.twist.twist.linear.x = vx_b
            odom.twist.twist.angular.z = float(ang_vel[2])
            self.odom_pub.publish(odom)

    async def setup(self) -> None:
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from std_msgs.msg import String
        from isaacsim.core.api import World
        from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy

        stage = omni.usd.get_context().get_stage()
        if not omni.timeline.get_timeline_interface().is_stopped():
            raise RuntimeError("Stop 후 굴착 브리지를 실행하세요.")
        phase5 = getattr(builtins, "_fire_digger_phase5_drive", None)
        if phase5 is not None:
            phase5.cleanup()
            builtins._fire_digger_phase5_drive = None
            print("[arm_bridge] 이전 Phase 5 콜백과 /cmd_vel 구독 해제")
        for old_path in (
            SPOT_PATH,
            "/World/ExcavationPhysicsGround",
            "/World/TestCurvedTerrain",
            "/World/TestExcavationTarget",
            "/World/RakePhysicsCollider",
        ):
            if stage.GetPrimAtPath(old_path).IsValid():
                stage.RemovePrim(old_path)

        if stage.GetPrimAtPath(SPOT_PATH):
            raise RuntimeError("기존 Spot이 다른 레이어에 남아 있습니다. 지형만 있는 씬을 여세요.")
        World.clear_instance()
        self.world = World(stage_units_in_meters=1.0, physics_dt=PHYSICS_DT, rendering_dt=RENDERING_DT)
        await self.world.initialize_simulation_context_async()
        if not self.surface:
            _ensure_physics_ground(stage)
            _spawn_curved_terrain(stage)
        # 빈 씬(File → New)에서 바로 실행해도 잘 보이도록 기본 조명 보장
        if not any(p.GetTypeName().endswith("Light") for p in stage.Traverse()):
            from pxr import UsdLux
            light = UsdLux.DomeLight.Define(stage, "/World/DefaultDomeLight")
            light.CreateIntensityAttr(1000.0)

        # spot_goto.py와 동일한 검증된 12축 노란 Spot 배치
        local_usd = Path.home() / "rokey3_ws/Fire_Digger/isaac_sim/rl/.assets/spot.usd"
        self.spot = SpotFlatTerrainPolicy(
            prim_path=SPOT_PATH, name="Spot", position=np.array(self.spawn), orientation=self.spawn_q.copy(),
            usd_path=str(local_usd) if local_usd.is_file() else None,
        )
        root = stage.GetPrimAtPath(SPOT_PATH)
        if not root or not root.HasAPI(UsdPhysics.ArticulationRootAPI):
            raise RuntimeError(f"{SPOT_PATH}에 Spot 물리 관절 루트가 없습니다.")
        print(f"[arm_bridge] Spot 물리 루트 확인 · 시작 위치 {self.spawn}", flush=True)
        if self.surface:
            _bind_foot_material(stage)
        # /World/Spot/body 위에 Spot Arm + 4발 갈퀴 부착
        body_path = _find_body_path(stage, SPOT_PATH)
        self.joint_ops = _build_arm_and_rake_rig(stage, body_path)
        self.rake_root_path = (
            f"{body_path}/arm_rig/arm0_link_sh0/arm0_link_sh1/arm0_link_el0/"
            "arm0_link_el1/arm0_link_wr0/arm0_link_wr1/rake"
        )
        self.rake_col_ops = _create_rake_kinematic_collider(stage)
        self._init_contact_sensor()

        if SPAWN_TEST_SOIL_COVER and not self.surface:
            _spawn_test_soil_cover(stage, TEST_EMBER_XYZ)

        self.world.add_physics_callback("spot_arm_excavate", callback_fn=self._on_physics_step)
        tl = omni.timeline.get_timeline_interface()
        self._tl_sub = tl.get_timeline_event_stream().create_subscription_to_pop_by_type(
            int(omni.timeline.TimelineEventType.STOP), self._on_stop
        )

        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("spot_arm_excavate_bridge")
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.node.create_subscription(String, "/excavate/arm_command", self._on_arm_cmd, reliable)
        self.node.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, reliable)
        self.arm_status_pub = self.node.create_publisher(String, "/excavate/arm_status", reliable)
        if self.publish_odom:
            self.odom_pub = self.node.create_publisher(Odometry, "/odom", qos_profile_sensor_data)

        stream = omni.kit.app.get_app().get_update_event_stream()
        self._update_sub = stream.create_subscription_to_pop(self._on_update, name="spot_arm_excavate_update")
        print("[arm_bridge] 노란 Spot + 팔·갈퀴 배치 완료! Play(▶)를 누른 뒤 /excavate_ember Goal을 보내세요.", flush=True)

    def cleanup(self) -> None:
        if self.world is not None:
            try:
                if self.world.physics_callback_exists("spot_arm_excavate"):
                    self.world.remove_physics_callback("spot_arm_excavate")
            except Exception:
                pass
        if self._tl_sub is not None:
            try:
                self._tl_sub.unsubscribe()
            except Exception:
                pass
            self._tl_sub = None
        if self._update_sub is not None:
            try:
                self._update_sub.unsubscribe()
            except Exception:
                pass
            self._update_sub = None
        if self.node is not None:
            try:
                self.node.destroy_node()
            except Exception:
                pass
            self.node = None


def main() -> None:
    import traceback

    if not omni.timeline.get_timeline_interface().is_stopped():
        raise RuntimeError("Stop 후 굴착 브리지를 실행하세요.")
    folder = _stage_terrain(omni.usd.get_context().get_stage())
    old = getattr(builtins, "_fire_digger_arm_bridge", None)
    if old is not None:
        old.cleanup()
    bridge = SpotArmExcavateBridge(folder, SPAWN_XYZ[:2])
    builtins._fire_digger_arm_bridge = bridge

    async def _run():
        try:
            await bridge.setup()
        except Exception:
            bridge.cleanup()
            traceback.print_exc()

    asyncio.ensure_future(_run())


if __name__ == "__main__":
    main()

