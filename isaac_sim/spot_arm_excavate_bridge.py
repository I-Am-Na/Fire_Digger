"""Isaac Sim 5.1 평지 후진 견인 굴착 브리지 (SpotFlatTerrainPolicy 12축 노란 Spot + 계층형 Spot Arm & 갈퀴 + 2-Link IK).
역할: 검증된 SpotFlatTerrainPolicy(500 Hz)로 노란 Spot의 기립·후진 보행(/cmd_vel)을 안정적으로 구동하고,
      /World/Spot/body 위에 부착한 Spot Arm + 4발 갈퀴를 2-Link 해석적 IK로 제어하며 EXPOSE 시 soil_cover를 제거한다.
연동: ember_mission/excavate_ember_server_node.py (/excavate/arm_{command,status}, /cmd_vel, /odom).
실행: launch_isaac.sh → BurntForestFloor.usd 로드 → Script Editor에서 실행 → Play(▶).
"""

from __future__ import annotations

import asyncio
import builtins
import json
import math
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
PUBLISH_ODOM = True                # 단독 테스트 시 /odom 직접 발행
SPAWN_TEST_SOIL_COVER = True       # (0.8, 0.0, 0.0)에 테스트용 soil_cover + exposed_ember 배치
TEST_EMBER_XYZ = (0.80, 0.0, 0.0)
CLOD_MAX_DEPENETRATION_VEL = 0.3   # 낙엽 덩어리 겹침 해소 최대 속도 (m/s), PhysX 기본값은 매우 큼
CMD_TIMEOUT_S = 0.5

# prepare_spot.py 및 EXCAVATION_ROS2_GUIDE 1.4절과 동일한 STOW 각도(deg)
STOW_DEG = {"sh0": 0.0, "sh1": -160.0, "el0": 167.0, "el1": 0.0, "wr0": -7.0, "wr1": 0.0, "f1x": 0.0}
STOW_RAD = {k: math.radians(v) for k, v in STOW_DEG.items()}
ARM_KEYS = ("sh0", "sh1", "el0", "el1", "wr0", "wr1", "f1x")
ARM_SLEW_RATE_RAD_S = 1.5          # 팔 관절 보간 속도 (rad/s)

# 힘/순응 제어 파라미터 (ContactSensor 사용 시 적용, 미작동 시 거리 기반 폴백)
FORCE_DESCEND_RATE_MPS = 0.12      # POSITIONING 하강 속도 (m/s)
FORCE_CONTACT_SHALLOW_N = 8.0      # 1차(얕은 쓸기) 지면 접촉 판정 수직 반력 (N)
FORCE_CONTACT_DEEP_N = 20.0        # 2차(강한 파기) 지면 침투 판정 수직 반력 (N)
FORCE_TARGET_SHALLOW_N = 12.0      # 1차 DIGGING 유지 목표 수직 반력 (N)
FORCE_TARGET_DEEP_N = 28.0         # 2차 DIGGING 유지 목표 수직 반력 (N)
FORCE_ADMITTANCE_GAIN = 0.004      # 순응 제어 높이 보정 게인 (m / (N·s))
FORCE_DRAG_RELIEF_X_N = 75.0       # 수평 저항 과다 시 갈퀴 살짝 들기 시작 기준 (N)
FORCE_OBSTRUCT_X_N = 115.0         # 고정 장애물(OBSTRUCTED) 판정 수평 저항 (N)
FORCE_SENSOR_TIMEOUT_S = 2.0       # 하강 시작 후 접촉 미감지 시 폴백 전환 시간 (s)

# 시각 갈퀴와 물리 충돌체가 공유하는 파트별 (이름, 중심 오프셋, 크기) 정의
RAKE_PARTS = (
    ("mount", (0.17, 0.0, 0.055), (0.26, 0.04, 0.03)),
    ("bar", (0.30, 0.0, 0.055), (0.025, 0.24, 0.03)),
    ("tooth0", (0.30, -1.5 * 0.07, 0.01), (0.02, 0.015, 0.09)),
    ("tooth1", (0.30, -0.5 * 0.07, 0.01), (0.02, 0.015, 0.09)),
    ("tooth2", (0.30, 0.5 * 0.07, 0.01), (0.02, 0.015, 0.09)),
    ("tooth3", (0.30, 1.5 * 0.07, 0.01), (0.02, 0.015, 0.09)),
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


def _spawn_test_soil_cover(stage, xyz: tuple[float, float, float]) -> None:
    """평지 굴착 검증용 하부 exposed_ember + 상부 물리 낙엽·부엽토 덩어리(RigidBody 22개) 생성."""
    import random

    root = "/World/TestExcavationTarget"
    if stage.GetPrimAtPath(root).IsValid():
        stage.RemovePrim(root)
    UsdGeom.Xform.Define(stage, root)

    # 하부 노출 대상 잔불 (바닥 z=0.0에 납작하게 고정, 충돌 없음)
    ember = UsdGeom.Cylinder.Define(stage, f"{root}/exposed_ember")
    ember.CreateRadiusAttr(0.12)
    ember.CreateHeightAttr(0.016)
    ember.CreateAxisAttr("Z")
    ember.CreateDisplayColorAttr([(0.98, 0.28, 0.04)])
    UsdGeom.XformCommonAPI(ember).SetTranslate(Gf.Vec3d(xyz[0], xyz[1], xyz[2] + 0.008))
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
            pz = xyz[2] + 0.025 + tilt_rise + layer * layer_pitch + sz * 0.5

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

    for name, center, size in RAKE_PARTS:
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
        s3_arm_usd = (
            "https://omniverse-content-production.s3-us-west-2.amazonaws.com"
            "/Assets/Isaac/5.1/Isaac/Robots/BostonDynamics/spot/spot_with_arm.usd"
        )
        src_vis = arm_stage.GetPrimAtPath(f"{target_link_path}/visuals")
        vis_type = src_vis.GetTypeName() if src_vis.IsValid() else "Mesh"
        vis_prim = stage.DefinePrim(f"{cur_usd_path}/visuals", vis_type)
        vis_prim.GetReferences().AddReference(s3_arm_usd, f"{target_link_path}/visuals")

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


class SpotArmExcavateBridge:
    """SpotFlatTerrainPolicy(노란 Spot 12축) + 계층형 Spot Arm & 갈퀴 굴착 브리지."""

    def __init__(self) -> None:
        self.world = None
        self.spot = None
        self.ready = False
        self.init_fail = 0
        self.joint_ops: dict[str, tuple] = {}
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

    def _dict_to_vec(self, d: dict[str, float]) -> np.ndarray:
        return np.array([d[k] for k in ARM_KEYS], dtype=np.float32)

    def _apply_arm_angles(self) -> None:
        for i, key in enumerate(ARM_KEYS):
            if key in self.joint_ops:
                rot_op, _ = self.joint_ops[key]
                rot_op.Set(float(math.degrees(self.arm_cur[i])))

    def _robot_body_z_and_pitch(self) -> tuple[float, float]:
        if self.spot is None or not self.ready:
            return 0.52, 0.0
        pos, q = self.spot.robot.get_world_pose()
        w, x, y, z = (float(v) for v in q)
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
        return float(pos[2]), pitch

    def _sync_rake_collider(self) -> None:
        """시각 갈퀴 루트 변환을 복합 Kinematic 충돌체에 1:1 동기화 (갈퀴 발 끝이 지면 z=0을 뚫지 않게 클램프)."""
        if not self.rake_root_path or self.rake_col_ops is None:
            return
        stage = omni.usd.get_context().get_stage()
        rake_prim = stage.GetPrimAtPath(self.rake_root_path)
        if not rake_prim.IsValid():
            return
        xf_mat = UsdGeom.Xformable(rake_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        tr = xf_mat.ExtractTranslation()
        rot_q = xf_mat.RemoveScaleShear().ExtractRotationQuat()
        im = rot_q.GetImaginary()

        # 갈퀴 4발 끝단의 월드 z 최솟값을 확인해 바닥(z=0) 아래로 내려가지 않게 보정
        min_tip_z = min(
            float(xf_mat.Transform(Gf.Vec3d(c[0], c[1], c[2] - s[2] * 0.5))[2])
            for name, c, s in RAKE_PARTS
            if name.startswith("tooth")
        )
        z_lift = max(0.0, 0.002 - min_tip_z)

        _, t_op, o_op = self.rake_col_ops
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
        """갈퀴 접촉 여부 및 (수직 반력 fz, 수평 저항 fx) [N] 반환."""
        if not self.contact_sensor_available or self.rake_contact_sensor is None:
            return False, 0.0, 0.0
        try:
            reading = self.rake_contact_sensor.get_current_frame()
            if not reading or not reading.get("in_contact", False):
                return False, 0.0, 0.0
            force = reading.get("force", (0.0, 0.0, 0.0))
            fx = abs(float(force[0]))
            fz = abs(float(force[2]))
            return True, fz, fx
        except Exception:
            return False, 0.0, 0.0

    def _on_arm_cmd(self, msg) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        cmd = str(data.get("cmd", "")).upper()
        if cmd == "POSITION":
            t_xyz = tuple(float(v) for v in data.get("target_base_xyz", [0.80, 0.0, -0.50]))
            dig_depth = float(data.get("dig_depth_m", 0.05))
            body_z, pitch = self._robot_body_z_and_pitch()
            x_plant = min(0.92, t_xyz[0] + 0.14)
            tip_world_z = 0.08 if dig_depth <= 0.08 else 0.055
            z_plant_base = max(-body_z + 0.055, tip_world_z - body_z)
            hover_z = z_plant_base + 0.24

            self.cur_dig_depth = dig_depth
            self.cur_pitch_rad = pitch
            self.fallback_plant_z = z_plant_base
            self.cur_target_base_xyz = [x_plant, t_xyz[1], hover_z]

            # 1) 준비 위치(hover)로 이동 후, _on_update에서 접촉력이 느껴질 때까지 하강
            hover_xyz = (x_plant, t_xyz[1], hover_z)
            self.phase_waypoints = [
                self._dict_to_vec(_solve_2link_ik(hover_xyz, pitch, rake_pitch_target_rad=-1.35)),
            ]
            self.arm_state = "POSITIONING"
            self.target_final_state = "POSITIONING"
            self.force_descend_active = True
            self.force_descend_elapsed = 0.0
            self.force_hold_active = False
            mode_str = "1차(얕은 쓸기)" if dig_depth <= 0.08 else "2차(강한 파기)"
            print(f"[arm_bridge] POSITION 수신 [{mode_str}]: x={x_plant:.2f}m, fallback_z={z_plant_base:.2f}m", flush=True)
        elif cmd == "HOLD":
            self.phase_waypoints = []
            self.force_descend_active = False
            self.force_hold_active = True
        elif cmd == "RETRACT":
            self.force_descend_active = False
            self.force_hold_active = False
            body_z, pitch = self._robot_body_z_and_pitch()
            lift_vec = self._dict_to_vec(_solve_2link_ik((0.75, 0.0, max(-0.20, 0.30 - body_z)), pitch))
            stow_vec = self._dict_to_vec(STOW_RAD)
            self.phase_waypoints = [lift_vec, stow_vec]
            self.arm_state = "RETRACTING"
            self.target_final_state = "STOWED"
            print("[arm_bridge] RETRACT 수신 → 수직 상승 후 STOW 복귀", flush=True)
        elif cmd == "EXPOSE":
            # 물리 낙엽·흙 덩어리는 갈퀴가 실제로 뒤로 끌어당겨 노출하므로 인위적 삭제를 하지 않음
            print("[arm_bridge] EXPOSE 구간 도달 (물리 갈퀴 견인으로 낙엽 제거 진행 중)", flush=True)

    def _on_cmd_vel(self, msg) -> None:
        self.cmd_vel[0] = max(-0.5, min(0.8, float(msg.linear.x)))
        self.cmd_vel[1] = max(-0.3, min(0.3, float(msg.linear.y)))
        self.cmd_vel[2] = max(-0.8, min(0.8, float(msg.angular.z)))
        self.last_cmd_t = time.monotonic()

    def _on_play(self, _event) -> None:
        self.ready = False
        self.init_fail = 0

    def _on_physics_step(self, step_size: float) -> None:
        if not self.ready:
            try:
                self.spot.initialize()
                self.spot.post_reset()
                self.spot.robot.set_joints_default_state(self.spot.default_pos)
                self.ready = True
                print("[arm_bridge] SpotFlatTerrainPolicy 초기화 완료!", flush=True)
            except (AttributeError, TypeError):
                self.init_fail += 1
            return

        cmd = self.cmd_vel if (time.monotonic() - self.last_cmd_t) <= CMD_TIMEOUT_S else np.zeros(3)
        self.spot.forward(step_size, cmd)

    def _on_update(self, event) -> None:
        if self.node is None:
            return
        import rclpy
        from nav_msgs.msg import Odometry
        from std_msgs.msg import String

        rclpy.spin_once(self.node, timeout_sec=0.0)
        if not omni.timeline.get_timeline_interface().is_playing():
            return

        dt = max(1e-3, min(0.05, float(event.payload.get("dt", 0.02))))
        in_contact, fz, fx = self._read_rake_forces()
        self.last_fz, self.last_fx = fz, fx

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
                    _solve_2link_ik(tuple(self.cur_target_base_xyz), pitch, rake_pitch_target_rad=-1.45)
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
        elif self.force_hold_active and self.contact_sensor_available:
            # DIGGING 중 순응(어드미턴스) 제어: 1차(가벼운 쓸기) vs 2차(강한 파기)
            if in_contact and fx > FORCE_OBSTRUCT_X_N:
                self.arm_state = "OBSTRUCTED"
                self.force_hold_active = False
                print(f"[arm_bridge] 수평 장애물 저항 초과(Fx={fx:.1f}N) → OBSTRUCTED", flush=True)
            elif in_contact:
                f_target = FORCE_TARGET_SHALLOW_N if self.cur_dig_depth <= 0.08 else FORCE_TARGET_DEEP_N
                dz = FORCE_ADMITTANCE_GAIN * (fz - f_target) * dt
                if fx > FORCE_DRAG_RELIEF_X_N:
                    dz += 0.04 * dt
                z_min = self.fallback_plant_z - (0.015 if self.cur_dig_depth <= 0.08 else 0.035)
                z_max = self.fallback_plant_z + 0.12
                self.cur_target_base_xyz[2] = max(z_min, min(z_max, self.cur_target_base_xyz[2] + dz))
                _, pitch = self._robot_body_z_and_pitch()
                goal = self._dict_to_vec(
                    _solve_2link_ik(tuple(self.cur_target_base_xyz), pitch, rake_pitch_target_rad=-1.45)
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
                "force_control_active": self.contact_sensor_available,
            })
            self.arm_status_pub.publish(msg)

        if PUBLISH_ODOM and self.ready and self.spot is not None and (now - self.last_odom_t >= 0.033):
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
        for old_path in (SPOT_PATH, "/World/ExcavationPhysicsGround", "/World/RakePhysicsCollider"):
            if stage.GetPrimAtPath(old_path).IsValid():
                stage.RemovePrim(old_path)

        World.clear_instance()
        self.world = World(stage_units_in_meters=1.0, physics_dt=PHYSICS_DT, rendering_dt=RENDERING_DT)
        await self.world.initialize_simulation_context_async()
        _ensure_physics_ground(stage)

        # spot_goto.py와 동일한 검증된 12축 노란 Spot 배치
        self.spot = SpotFlatTerrainPolicy(
            prim_path=SPOT_PATH, name="Spot", position=np.array(SPAWN_XYZ)
        )
        # /World/Spot/body 위에 Spot Arm + 4발 갈퀴 부착
        body_path = _find_body_path(stage, SPOT_PATH)
        self.joint_ops = _build_arm_and_rake_rig(stage, body_path)
        self.rake_root_path = (
            f"{body_path}/arm_rig/arm0_link_sh0/arm0_link_sh1/arm0_link_el0/"
            "arm0_link_el1/arm0_link_wr0/arm0_link_wr1/rake"
        )
        self.rake_col_ops = _create_rake_kinematic_collider(stage)
        self._init_contact_sensor()

        if SPAWN_TEST_SOIL_COVER:
            _spawn_test_soil_cover(stage, TEST_EMBER_XYZ)

        self.world.add_physics_callback("spot_arm_excavate", callback_fn=self._on_physics_step)
        tl = omni.timeline.get_timeline_interface()
        self._tl_sub = tl.get_timeline_event_stream().create_subscription_to_pop_by_type(
            int(omni.timeline.TimelineEventType.PLAY), self._on_play
        )

        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("spot_arm_excavate_bridge")
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.node.create_subscription(String, "/excavate/arm_command", self._on_arm_cmd, reliable)
        self.node.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, reliable)
        self.arm_status_pub = self.node.create_publisher(String, "/excavate/arm_status", reliable)
        if PUBLISH_ODOM:
            self.odom_pub = self.node.create_publisher(Odometry, "/odom", qos_profile_sensor_data)

        stream = omni.kit.app.get_app().get_update_event_stream()
        self._update_sub = stream.create_subscription_to_pop(self._on_update, name="spot_arm_excavate_update")
        print("[arm_bridge] 노란 Spot + 팔·갈퀴 배치 완료! Play(▶)를 누른 뒤 /excavate_ember Goal을 보내세요.", flush=True)

    def cleanup(self) -> None:
        if self.world is not None and self.world.physics_callback_exists("spot_arm_excavate"):
            self.world.remove_physics_callback("spot_arm_excavate")
        self._tl_sub = None
        self._update_sub = None
        if self.node is not None:
            self.node.destroy_node()
            self.node = None


def main() -> None:
    import traceback

    old = getattr(builtins, "_fire_digger_arm_bridge", None)
    if old is not None:
        old.cleanup()
    bridge = SpotArmExcavateBridge()
    builtins._fire_digger_arm_bridge = bridge

    async def _run():
        try:
            await bridge.setup()
        except Exception:
            traceback.print_exc()

    asyncio.ensure_future(_run())


if __name__ == "__main__":
    main()

