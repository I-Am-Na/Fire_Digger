"""Isaac Sim 5.1 Spot 보행과 후진 견인 굴착 브리지. 경사면에서는 월드 수직 하강 목표를 차체 자세로 역변환한다.
일반 PostFire와 Smooth 모두 curriculum_phase5_best.pt로 보행한다. Smooth는 지형별 스폰·낙엽 처리를 사용한다. 직접 연 effects_litter 장면에도 LitterRake를 연결한다. 발은 둔덕 아래 지면을 밟고 갈퀴는 낙엽을 걷는다. 접촉력은 센서 크기와 충격량 방향으로 계산한다.
/spray/command를 받으면 spray_controller가 팔을 조준해 분사하고 /spray/status를 발행한다.
/cmd_vel과 /excavate/arm_command는 프레임별 횟수·시간을 제한해 처리한다. 단독 시연도 /excavate/arm_status를 발행한다.
rl/.assets/suppression의 소화 킷(탱크·노즐·호스)은 외형만 붙인다. 충돌은 끄고, 호스는 팔이 움직일 때만 갱신한다.
runtime/setup_sensor_graph.py가 /odom과 /tf를 발행한다. Stop 시 팔과 주행, 낙엽과 매립 잔불을 초기화하고 Pause 시 자세와 굴착 결과를 유지한다. 하강 중 접지 실패는 OBSTRUCTED로 보고한다.
"""

from __future__ import annotations

import asyncio
import builtins
from datetime import datetime
import importlib
import json
import math
import os
import runpy
import sys
import time
from pathlib import Path

_builtin_print = builtins.print


def print(*args, **kwargs):  # noqa: A001
    """PC B/C ROS 로그와 시간축 대조를 위해 모듈 내 모든 출력에 타임스탬프를 붙인다."""
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    kwargs.setdefault("flush", True)
    _builtin_print(f"[{ts}]", *args, **kwargs)

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics

# ── 설정 상수 ──
SPOT_PATH = "/World/Spot"
RAKE_COLLIDER_PATH = "/World/RakePhysicsCollider"
DEFAULT_SPAWN_XYZ = (0.0, 0.0, 0.80)  # terrain_meta.json 이 없을 때만 사용
SPAWN_Z_CLEARANCE_M = 0.80         # terrain_meta spawn_xyz(지면) 위 여유 높이 (m, create_postfire_world.py 권장 +0.80m)

# 보행 정책: "rl" = 험지 RL(curriculum_phase5_best.pt, 200 Hz 물리) | "flat" = Isaac 기본 SpotFlatTerrainPolicy(평지 전용)
LOCOMOTION = "rl"
ISAAC_SIM_DIR_CANDIDATES = (        # Script Editor 에서는 __file__ 이 임시 경로라 저장소 위치를 직접 탐색
    Path.home() / "Fire_Digger/isaac_sim",
    Path.home() / "rokey3_ws/Fire_Digger/isaac_sim",
)
RL_CHECKPOINT_CANDIDATES = (        # 환경변수 FIRE_DIGGER_RL_CKPT 가 최우선
    os.environ.get("FIRE_DIGGER_RL_CKPT", ""),
    *(str(d / "rl/checkpoints/curriculum_phase5_best.pt") for d in ISAAC_SIM_DIR_CANDIDATES),
)
RL_STOWED_USD_CANDIDATES = tuple(str(d / "rl/.assets/spot_stowed.usda") for d in ISAAC_SIM_DIR_CANDIDATES)
SUPPRESSION_RIG_CANDIDATES = tuple(d / "rl/.assets/suppression/suppression_rig.py" for d in ISAAC_SIM_DIR_CANDIDATES)
HOSE_SETTLE_S = 1.0                # 팔이 멈춘 뒤 호스를 더 갱신하는 시간 (s). 이후에는 계산을 쉬어 프레임 부하를 줄인다
PHYSICS_DT = 0.005 if LOCOMOTION == "rl" else 1.0 / 500.0   # RL: 학습 sim.dt(200 Hz, decimation 4 → 50 Hz 정책)
RENDERING_DT = 0.02
PUBLISH_ODOM = False               # setup_sensor_graph.py(ROBOT="spot")가 /odom·/tf 발행. 센서 그래프 없이 단독 실행 시에만 True
CMD_TIMEOUT_S = 0.5
COMMAND_SPINS_PER_FRAME = 8
COMMAND_BUDGET_S = 0.002  # 실행 중인 콜백은 끝까지 처리하고 다음 호출 전에 검사한다.

# 지형 높이 조회 (갈퀴 접지·반력 모델·충돌체 보정 기준면)
WORLD_DIR_CANDIDATES = tuple(      # terrain_meta.json / terrain_height.npy 탐색 경로
    d / "postfire_world_refined" for d in ISAAC_SIM_DIR_CANDIDATES
)
GROUND_RAY_TOP_M = 8.0             # 레이 시작 높이 (map z, m). postfire 지형 높이 범위 -2.6 ~ 2.7 m 보다 위
GROUND_RAY_LEN_M = 20.0            # 레이 길이 (m)
GROUND_IGNORE_PATH_KEYS = (        # 지면으로 보지 않는 충돌체 (로봇·갈퀴·굴착 대상 낙엽 덩어리)
    SPOT_PATH, "/World/RakePhysicsCollider", "SoilCovers", "soil_cover",
)
RAKE_TIP_CLEARANCE_SHALLOW_M = 0.08  # 1차(얕은 쓸기) 폴백 접지 시 지면 위 갈퀴 끝 높이 (m)
RAKE_TIP_CLEARANCE_DEEP_M = 0.055    # 2차(강한 파기) 폴백 접지 시 지면 위 갈퀴 끝 높이 (m)
RAKE_PLANT_X_OFFSET_M = 0.14         # 목표점보다 앞에 접지해 후진 견인 시 목표 위를 긁고 지나가도록 하는 오프셋 (m)
RAKE_PLANT_X_MAX_M = 0.92            # 수평 전방 접지 거리 상한 (yaw 기준, m)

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
FORCE_SENSOR_TIMEOUT_S = 10.0      # 하강 시작 후 접지를 확인하지 못하면 실패 처리하는 시간 (s, 저배속 3-PC 실시간 환경 고려)
PLANT_GAP_M = 0.02                 # 힘 미감지 시 허용하는 끝단과 해당 지면 사이의 거리 (m)

# 지형 침투 반력 모델 (Kinematic 갈퀴 ↔ Static 지형 사이에는 PhysX 반력이 없으므로 침투 깊이로 보완)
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


class TerrainHeight:
    """실제 지형 높이 z(x, y) [m, map] 조회: PhysX 하향 레이캐스트 우선, 실패 시 postfire 높이맵 이중선형 보간.

    로봇·갈퀴·soil_cover 덩어리 충돌체는 무시하므로 덮개 아래 실제 지면 높이를 돌려준다.
    둘 다 실패하면 None (호출 측에서 명령으로 받은 목표 높이로 폴백).
    """

    def __init__(self) -> None:
        self.H = None
        self.origin = (0.0, 0.0)
        self.res = 0.1
        self.meta: dict = {}
        self._load_heightmap()

    def _load_heightmap(self) -> None:
        for d in WORLD_DIR_CANDIDATES:
            meta_path = Path(d) / "terrain_meta.json"
            if not meta_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text())
                self.H = np.load(Path(d) / meta.get("file", "terrain_height.npy"))
                self.origin = (float(meta["origin_x"]), float(meta["origin_y"]))
                self.res = float(meta["resolution"])
                self.meta = meta
                print(f"[arm_bridge] 지형 높이맵 로드: {d} (shape={self.H.shape}, res={self.res}m)", flush=True)
                return
            except Exception as exc:  # noqa: BLE001
                print(f"[arm_bridge] 높이맵 로드 실패 {d}: {exc}", flush=True)
        print("[arm_bridge] 높이맵 없음 → PhysX 레이캐스트만 사용", flush=True)

    def spawn_xyz(self) -> tuple[float, float, float]:
        sp = self.meta.get("spawn_xyz")
        if sp and len(sp) == 3:
            return (float(sp[0]), float(sp[1]), float(sp[2]) + SPAWN_Z_CLEARANCE_M)
        return DEFAULT_SPAWN_XYZ

    @staticmethod
    def _raycast(x: float, y: float, ignore_keys: tuple = GROUND_IGNORE_PATH_KEYS) -> float | None:
        try:
            from omni.physx import get_physx_scene_query_interface
        except ImportError:
            return None
        best: list[float] = []

        def _report(hit) -> bool:
            path = str(getattr(hit, "collision", "") or getattr(hit, "rigid_body", ""))
            if any(k in path for k in ignore_keys):
                return True  # 무시하고 계속
            pos = hit.position
            z = float(pos.z) if hasattr(pos, "z") else float(pos[2])
            if not best or z > best[0]:
                best[:] = [z]
            return True

        try:
            get_physx_scene_query_interface().raycast_all(
                carb_float3(x, y, GROUND_RAY_TOP_M), carb_float3(0.0, 0.0, -1.0), GROUND_RAY_LEN_M, _report
            )
        except Exception:  # noqa: BLE001
            return None
        return best[0] if best else None

    def heightmap(self, x: float, y: float) -> float | None:
        if self.H is None:
            return None
        fx = (x - self.origin[0]) / self.res
        fy = (y - self.origin[1]) / self.res
        ny, nx = self.H.shape
        if not (0.0 <= fx <= nx - 1 and 0.0 <= fy <= ny - 1):
            return None
        ix, iy = min(int(fx), nx - 2), min(int(fy), ny - 2)
        tx, ty = fx - ix, fy - iy
        h = self.H
        return float(
            (1 - tx) * (1 - ty) * h[iy, ix] + tx * (1 - ty) * h[iy, ix + 1]
            + (1 - tx) * ty * h[iy + 1, ix] + tx * ty * h[iy + 1, ix + 1]
        )

    def z(self, x: float, y: float) -> float | None:
        z = self._raycast(x, y)
        return z if z is not None else self.heightmap(x, y)

    def raycast(self, x: float, y: float, ignore_keys: tuple) -> float | None:
        return self._raycast(x, y, ignore_keys)


def carb_float3(x: float, y: float, z: float):
    import carb
    return carb.Float3(float(x), float(y), float(z))


def _use_ground_below_litter(stage) -> None:
    """보행 지면은 유지하고 현재 세션에서 낙엽 더미의 Base 충돌만 끈다."""
    terrain = stage.GetPrimAtPath("/World/PostFireWorld/Terrain")
    if not (terrain and terrain.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(terrain).GetCollisionEnabledAttr().Get()):
        print("[arm_bridge] 지면 충돌 미확인 · 낙엽 둔덕 충돌 유지", flush=True)
        return
    # PhysX에서 강성 0은 스프링 접촉을 끄고 일반 강체 접촉을 사용한다.
    # 발이 지면까지 내려가려면 재질 변경 대신 둔덕의 충돌 자체를 꺼야 한다.
    count = 0
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for pile in stage.GetPrimAtPath("/World/PostFireWorld/Litter").GetChildren():
            base = pile.GetChild("Base")
            if base and base.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(base).CreateCollisionEnabledAttr().Set(False)
                count += 1
    print(f"[arm_bridge] 낙엽 둔덕 {count}개 충돌 해제 · 지면 보행", flush=True)


def _create_rake_kinematic_collider(stage) -> tuple:
    """Articulation 바깥의 독립 Kinematic 복합 충돌체 생성 (갈퀴 mount·bar·4발 tooth 실제 형상 1:1 반영)."""
    col_path = RAKE_COLLIDER_PATH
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

    # 충돌이 활성화된 경우에만 정적 둔덕은 발을 계속 받친다. 낙엽 이동은 LitterRake가 처리하고 지면 접촉은 유지한다.
    litter = stage.GetPrimAtPath("/World/PostFireWorld/Litter")
    bases = []
    if litter:
        for pile in litter.GetChildren():
            base = pile.GetChild("Base")
            if (base and base.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(base).GetCollisionEnabledAttr().Get()):
                bases.append(base.GetPath())

    for name, center, size in RAKE_PARTS:
        if name == "mount":
            # mount 막대는 Spot 앞다리/몸체와 겹치기 쉬우므로 시각 전용으로 두고, bar + 4발 tooth만 물리 충돌체 생성
            continue
        part = UsdGeom.Cube.Define(stage, f"{col_path}/{name}")
        part.CreateSizeAttr(1.0)
        part.AddTranslateOp().Set(Gf.Vec3d(*center))
        part.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(part.GetPrim())
        if bases:
            pairs = UsdPhysics.FilteredPairsAPI.Apply(part.GetPrim()).CreateFilteredPairsRel()
            for base_path in bases:
                pairs.AddTarget(base_path)
        part.CreatePurposeAttr(UsdGeom.Tokens.guide)
        part.MakeInvisible()

    if bases:
        print(f"[arm_bridge] 갈퀴와 낙엽 둔덕 {len(bases)}개 사이 충돌 제외", flush=True)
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


def _attach_suppression_kit(stage, body_path: str):
    """소화 킷 외형을 몸통과 팔 링크에 붙이고 HoseRig를 반환한다. 끄거나 파일이 없으면 None이다.

    킷 질량 3 kg은 spot_rl_policy.DEPLOY_PAYLOAD_KG가 이미 더하므로 여기서는 바꾸지 않는다.
    """
    if os.environ.get("FIRE_DIGGER_SUPPRESSION_KIT", "1") == "0":
        print("[arm_bridge] 소화 킷 사용 안 함 (FIRE_DIGGER_SUPPRESSION_KIT=0)")
        return None
    script = next((p for p in SUPPRESSION_RIG_CANDIDATES if p.is_file()), None)
    if script is None or not script.with_name("suppression_kit.usda").is_file():
        print("[arm_bridge] 소화 킷 파일 없음 → 킷 없이 진행 (rl/.assets/suppression/ 복사 필요)")
        return None
    try:
        rig = runpy.run_path(str(script))["attach"](stage, body_path)
        # 충돌체 프림을 비활성화한다. collisionEnabled=False만으로는 팔이 움직일 때 PhysX가 노즐 충돌체를
        # 다시 만들면서 로봇 상태 조회(physics.tensors view)가 무효가 되어 보행 제어가 멈춘다.
        colliders = [p for p in Usd.PrimRange(stage.GetPrimAtPath(body_path))
                     if "/suppression_" in str(p.GetPath()) and p.HasAPI(UsdPhysics.CollisionAPI)]
        for prim in colliders:
            prim.SetActive(False)
        rig.update(RENDERING_DT)
    except Exception as e:  # 외형 문제로 보행·굴착을 막지 않는다.
        print(f"[arm_bridge] 소화 킷 부착 실패 → 킷 없이 진행: {e}")
        return None
    print("[arm_bridge] 소화 킷 부착 완료 (탱크·노즐·호스, 충돌 없음)")
    return rig


def _bind_foot_material(stage):
    """Smooth 시험용이다. 인스턴스 내부 구체에 상속되도록 충돌 그룹에만 바인딩한다."""
    from pxr import PhysxSchema, UsdShade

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
    """험지 RL(또는 평지) 보행 Spot 12축 + 계층형 Spot Arm & 갈퀴 굴착 브리지."""

    def __init__(self, terrain_dir=None, spawn_xy=None, spawn_yaw=0.) -> None:
        self.physics_dt = PHYSICS_DT
        self.spawn_yaw = spawn_yaw
        self.spawn_q = np.array([math.cos(spawn_yaw/2), 0., 0., math.sin(spawn_yaw/2)])
        self.surface = _smooth_height(terrain_dir) if terrain_dir is not None else None
        self.publish_odom = PUBLISH_ODOM and self.surface is None
        self.spawn = DEFAULT_SPAWN_XYZ
        if self.surface:
            x, y = spawn_xy if spawn_xy is not None else DEFAULT_SPAWN_XYZ[:2]
            highest = max(self.surface(px, py) for px, py in _footprint(x, y, spawn_yaw))
            self.spawn = (x, y, highest + .55)
        self.world = None
        self.spot = None
        self.ready = False
        self.init_fail = 0
        self.init_failed = False
        self.joint_ops: dict[str, tuple] = {}
        self.litter_rake = None  # 기존에는 litter-arm에서만 갈퀴 궤적을 낙엽에 반영한다. 이제 직접 실행 시에도 자동 연결한다.
        self.hose_rig = None               # 소화 킷 호스 (suppression_rig.HoseRig)
        self._hose_arm = None              # 호스를 마지막으로 갱신한 팔 자세
        self._hose_active_s = 0.0
        self.rake_root_path: str = ""
        self.rake_col_ops = None           # (col_path, translate_op, orient_op)
        self.rake_contact_sensor = None
        self.contact_sensor_available = False

        self.node = None
        self.arm_status_pub = None
        self.odom_pub = None
        self._tl_sub = None
        self._update_sub = None
        self._command_qos = None
        self._command_received = False
        self._arm_sub = None
        self._vel_sub = None
        self._spray_sub = None
        self.spray_status_pub = None
        self.spray_ctl = None
        self.local_demo = None

        self.terrain = TerrainHeight() if self.surface is None else None
        self.cmd_vel = np.zeros(3, dtype=np.float32)
        self._reset_control()

    def _reset_control(self) -> None:
        """브리지 생성과 Timeline Stop에서 같은 주행·굴착 초기값을 사용한다."""
        self.cmd_vel.fill(0)
        self.demo_dt = 0.
        if self.local_demo is not None:
            self.local_demo.reset()
        self.last_cmd_t = 0.0
        if self.spray_ctl is not None:
            self.spray_ctl.reset()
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
        self.plant_world = np.zeros(3)
        self.descent_offset_m = 0.0
        self.tip_clearance = None
        self.force_descend_active = False
        self.force_descend_elapsed = 0.0
        self.force_hold_active = False
        self.last_sensor_force_n = 0.0
        self._sensor_warning = False
        self.last_fz = 0.0
        self.last_fx = 0.0
        self.fz_filt = 0.0
        self.fx_filt = 0.0
        self.pitch_filt = 0.0
        self.last_terrain_z = 0.0
        self.last_tip_z = 0.0
        self.cur_ground_z = 0.0            # 현재 굴착 목표점의 지면 높이 (map z, m)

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

    def _update_hose(self, dt: float) -> None:
        """팔이 움직이는 동안과 멈춘 직후에만 호스 모양을 갱신한다."""
        if self.hose_rig is None:
            return
        if self._hose_arm is None or not np.allclose(self.arm_cur, self._hose_arm, atol=1e-4):
            self._hose_arm = self.arm_cur.copy()
            self._hose_active_s = HOSE_SETTLE_S
        if self._hose_active_s <= 0.0:
            return
        self._hose_active_s -= dt
        try:
            self.hose_rig.update(dt)
        except Exception as e:
            print(f"[arm_bridge] 호스 갱신 중단: {e}")
            self.hose_rig = None

    def _robot_body_z_and_pitch(self) -> tuple[float, float]:
        if self.spot is None or not self.ready:
            return 0.52, 0.0
        pos, q = self.spot.robot.get_world_pose()
        w, x, y, z = (float(v) for v in q)
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
        return float(pos[2]), pitch

    def _robot_pose_xy_yaw(self) -> tuple[float, float, float]:
        if self.spot is None or not self.ready:
            return 0.0, 0.0, 0.0
        pos, q = self.spot.robot.get_world_pose()
        w, x, y, z = (float(v) for v in q)
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return float(pos[0]), float(pos[1]), yaw

    def _arm_pose(self):
        """같은 프레임의 차체 원점과 base_link → map 회전행렬, pitch를 반환한다. Isaac 순서는 wxyz."""
        if self.spot is None or not self.ready:
            return np.array([0., 0., .52]), np.eye(3), 0.
        pos, q = self.spot.robot.get_world_pose()
        q = np.asarray(q, dtype=float)
        w, x, y, z = q / np.linalg.norm(q)
        rotation = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
        ])
        pitch = math.asin(float(np.clip(-rotation[2, 0], -1., 1.)))
        return np.asarray(pos, dtype=float), rotation, pitch

    def _set_descent_target(self, pos, rotation):
        """접지점은 map에 고정하고 월드 수직 변위를 매 프레임 팔 좌표로 변환한다."""
        plant = rotation.T @ (self.plant_world - pos)
        self.fallback_plant_z = float(plant[2])
        self.cur_target_base_xyz = (plant + rotation[2] * self.descent_offset_m).tolist()

    def _ground_z_at(self, x: float, y: float, fallback: float) -> float:
        z = self.surface(x, y) if self.surface else self.terrain.z(x, y)
        return fallback if z is None else z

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

        # 갈퀴 끝단이 현재 지면 아래로 내려가지 않도록 높이를 보정한다.
        # Smooth에서는 각 끝단 바로 아래의 지면을 기준으로 보정한다.
        tips = [
            xf_mat.Transform(Gf.Vec3d(c[0], c[1], c[2] - s[2] * 0.5))
            for name, c, s in RAKE_PARTS
            if name.startswith("tooth")
        ]
        clearance = min(z - (self.surface(x, y) if self.surface else self.last_terrain_z) for x, y, z in tips)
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
                prim_path=f"{RAKE_COLLIDER_PATH}/ContactSensor",
                name="rake_contact_sensor",
                min_threshold=0.1,
                max_threshold=1000.0,
                radius=-1.0,
            )
            self.rake_contact_sensor.initialize()
            self.rake_contact_sensor.add_raw_contact_data_to_frame()
            self.contact_sensor_available = True
            print("[arm_bridge] ContactSensor 초기화 완료 → 힘/순응 제어 활성", flush=True)
        except Exception as exc:
            self.rake_contact_sensor = None
            self.contact_sensor_available = False
            print(f"[arm_bridge] ContactSensor 미사용 ({exc}) → 거리 기반 안전 폴백 사용", flush=True)

    def _sensor_components(self, reading) -> tuple[float, float]:
        """월드 Z와 수평 견인축으로 투영한다. 스칼라 힘만으로 접지 방향을 추정하지 않는다."""
        force = np.asarray(reading["force"], dtype=float)
        if not np.isfinite(force).all():
            raise ValueError("유효하지 않은 센서 힘")
        if force.shape == (3,):
            # 기존 벡터 입력은 브리지의 견인·수직축 성분이다.
            self.last_sensor_force_n = float(np.linalg.norm(force))
            return abs(float(force[2])), abs(float(force[0]))
        if force.ndim != 0 or force < 0:
            raise ValueError("센서 힘 형식 오류")
        self.last_sensor_force_n = float(force)
        if self.last_sensor_force_n == 0.:
            return 0., 0.

        # Isaac Sim 5.1의 force는 N 단위 크기다. 접촉 쌍 순서를 갈퀴 기준으로 맞춘다.
        impulse = np.zeros(3)
        for contact in reading.get("contacts", ()):
            vector = np.asarray(contact["impulse"], dtype=float)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError("접촉 충격량 형식 오류")
            if contact.get("body1") == RAKE_COLLIDER_PATH:
                impulse -= vector
            else:
                impulse += vector
        magnitude = float(np.linalg.norm(impulse))
        if magnitude <= 1e-10 or not math.isfinite(magnitude):
            raise ValueError("접촉 충격량 방향 없음")
        fx, fy, fz = impulse * (self.last_sensor_force_n / magnitude)
        _, _, yaw = self._robot_pose_xy_yaw()
        drag = fx * math.cos(yaw) + fy * math.sin(yaw)
        return abs(float(fz)), abs(float(drag))

    def _read_rake_forces(self) -> tuple[bool, float, float]:
        """갈퀴 접촉 여부 및 (수직 반력 fz, 수평 저항 fx) [N] 반환 (PhysX ContactSensor + 곡면 침투 모델 결합)."""
        in_contact = False
        fz = 0.0
        fx = 0.0

        # 1) PhysX ContactSensor (동적 낙엽·장애물 반력)
        self.last_sensor_force_n = 0.0
        if self.contact_sensor_available and self.rake_contact_sensor is not None:
            try:
                reading = self.rake_contact_sensor.get_current_frame()
                if reading and reading.get("in_contact", False):
                    in_contact = True
                    fz, fx = self._sensor_components(reading)
                self._sensor_warning = False
            except Exception as exc:
                if not self._sensor_warning:
                    print(f"[arm_bridge] 접촉력 성분 계산 실패 · {self.last_sensor_force_n:.1f} N · "
                          f"{exc} · 지형 반력 사용", flush=True)
                    self._sensor_warning = True

        self.tip_clearance = None
        # 2) 실제 지형 표면 침투 기반 물리 반력 모델 (Kinematic↔Static 반력 보완)
        if self.rake_root_path:
            stage = omni.usd.get_context().get_stage()
            rake_prim = stage.GetPrimAtPath(self.rake_root_path)
            if rake_prim.IsValid():
                xf_mat = UsdGeom.Xformable(rake_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                # 경사면에서는 각 이빨의 높이와 바로 아래 지면을 한 쌍으로 비교한다.
                for name, c, s in RAKE_PARTS:
                    if not name.startswith("tooth"):
                        continue
                    pt = xf_mat.Transform(Gf.Vec3d(c[0], c[1], c[2] - s[2] * 0.5))
                    wx, wy, wz = map(float, pt)
                    if not all(map(math.isfinite, (wx, wy, wz))):
                        continue
                    sz = self.surface(wx, wy) if self.surface else self.terrain.z(wx, wy)
                    if sz is None or not math.isfinite(sz):
                        continue
                    gap = wz - sz
                    if self.tip_clearance is None or gap < self.tip_clearance:
                        self.tip_clearance = gap
                        self.last_terrain_z = sz
                        self.last_tip_z = wz
                if self.tip_clearance is not None and self.tip_clearance < 0.0:
                    terrain_fz = SOIL_STIFFNESS_N_PER_M * -self.tip_clearance
                    terrain_fx = SOIL_FRICTION_MU * terrain_fz
                    in_contact = True
                    fz = max(fz, terrain_fz)
                    fx = max(fx, terrain_fx)

        return in_contact, fz, fx

    def _spraying(self) -> bool:
        return self.spray_ctl is not None and self.spray_ctl.active

    def _on_spray_cmd(self, msg) -> None:
        self._command_received = True
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict) or self.spray_ctl is None:
            print(f"[arm_bridge] /spray/command 무시: {str(msg.data)[:120]}", flush=True)
            return
        self.spray_ctl.on_command(data, self.arm_state)
        if self.spray_ctl.active:
            self.cmd_vel.fill(0)

    def _publish_spray_status(self, payload) -> None:
        from std_msgs.msg import String
        self.spray_status_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def _connect_spray(self, stage, body_path) -> None:
        """분사 상태 기계를 만든다. 소화 킷이나 Flow가 없으면 명령에 FAILED로 답한다."""
        tools = {name: runpy.run_path(str(Path(__file__).resolve().parent / f"{name}.py"))
                 for name in ("water_spray", "spray_controller")}
        aim = spray = None
        try:
            aim = tools["water_spray"]["NozzleAim"].from_stage(stage, body_path, self.joint_ops)
            spray = tools["water_spray"]["WaterSpray"](stage)
        except Exception as exc:
            print(f"[arm_bridge] 분사 준비 실패: {type(exc).__name__}: {exc}", flush=True)
        ready = tools["spray_controller"]["READY_DEG"]
        self.spray_ctl = tools["spray_controller"]["SprayController"](
            aim, spray, self._dict_to_vec(STOW_RAD),
            np.array([math.radians(ready[k]) for k in ARM_KEYS]), self._publish_spray_status,
            tools["spray_controller"]["EmberField"](stage))

    def _on_arm_cmd(self, msg) -> None:
        self._command_received = True
        if self._spraying():
            print("[arm_bridge] 분사 중이라 /excavate/arm_command 무시", flush=True)
            return
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            print(f"[arm_bridge] 잘못된 /excavate/arm_command JSON 무시 ({exc}): {str(msg.data)[:120]}")
            return
        cmd = str(data.get("cmd", "")).upper()
        if cmd == "POSITION":
            raw = data.get("target_base_xyz")
            if not isinstance(raw, (list, tuple)) or len(raw) != 3:
                print(f"[arm_bridge] POSITION 무시: target_base_xyz 누락/형식 오류 ({raw})", flush=True)
                return
            t_xyz = tuple(float(v) for v in raw)
            dig_depth = float(data.get("dig_depth_m", 0.05))
            pos, rotation, pitch = self._arm_pose()
            body_z = float(pos[2])
            # PC B의 map_point_to_base_link는 yaw만 적용한다. 수평 오프셋도 같은 기준으로 복원한다.
            yaw = math.atan2(rotation[1, 0], rotation[0, 0])
            c, s = math.cos(yaw), math.sin(yaw)
            x_plant = min(RAKE_PLANT_X_MAX_M, t_xyz[0] + RAKE_PLANT_X_OFFSET_M)
            # 접지 지점의 실제 지면 높이 (map z). 조회 실패 시 서버가 보낸 목표 높이(= 탐지 좌표 z, 지표면) 사용
            plant_wx = pos[0] + c * x_plant - s * t_xyz[1]
            plant_wy = pos[1] + s * x_plant + c * t_xyz[1]
            self.cur_ground_z = self._ground_z_at(plant_wx, plant_wy, body_z + t_xyz[2])
            self.last_terrain_z = self.cur_ground_z
            tip_clearance = RAKE_TIP_CLEARANCE_SHALLOW_M if dig_depth <= 0.08 else RAKE_TIP_CLEARANCE_DEEP_M
            self.plant_world = np.array([plant_wx, plant_wy, self.cur_ground_z + tip_clearance])
            self.descent_offset_m = 0.44
            self._set_descent_target(pos, rotation)

            self.cur_dig_depth = dig_depth
            self.cur_pitch_rad = pitch
            self.tip_clearance = None
            self.cmd_vel.fill(0)

            # 1) 준비 위치(hover)로 이동 후, _on_update에서 접촉력이 느껴질 때까지 하강
            hover_xyz = tuple(self.cur_target_base_xyz)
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
            print(
                f"[arm_bridge] POSITION 수신 [{mode_str}]: horizontal=({x_plant:.2f}, {t_xyz[1]:.2f}) "
                f"map=({plant_wx:.2f}, {plant_wy:.2f}) ground_z={self.cur_ground_z:.2f}m fallback_z={self.fallback_plant_z:.2f}m",
                flush=True,
            )
        elif cmd == "HOLD":
            if self.arm_state != "PLANTED":
                return
            self.phase_waypoints = []
            self.force_descend_active = False
            self.force_hold_active = True
        elif cmd == "RETRACT":
            self.cmd_vel.fill(0)
            self.force_descend_active = False
            self.force_hold_active = False
            pos, rotation, pitch = self._arm_pose()
            up = rotation[2]
            # 현재 갈퀴 높이(cur_target_base_xyz[2])에서 위로 +0.20m 수직 상승 (곡면 위에서도 아래로 꽂히지 않음)
            current = np.asarray(self.cur_target_base_xyz)
            lift_height = max(0.20, self.last_terrain_z + 0.30 - pos[2] - up @ current)
            lift = current + up * lift_height
            lift[0] = np.clip(lift[0], 0.65, 0.85)
            # 전방 거리 제한으로 달라진 월드 높이를 기존 관절 목표 상한 내에서 보상한다.
            if up[2] > 1e-6:
                lift[2] += (lift_height - up @ (lift - current)) / up[2]
            lift_z = lift[2] = min(0.25, lift[2])
            lift_vec = self._dict_to_vec(_solve_2link_ik(tuple(lift), pitch))
            stow_vec = self._dict_to_vec(STOW_RAD)
            self.phase_waypoints = [lift_vec, stow_vec]
            self.arm_state = "RETRACTING"
            self.target_final_state = "STOWED"
            print(f"[arm_bridge] RETRACT 수신 → 수직 상승(z={lift_z:.2f}m) 후 STOW 복귀", flush=True)
        elif cmd == "EXPOSE":
            # 물리 낙엽·흙 덩어리는 갈퀴가 실제로 뒤로 끌어당겨 노출하므로 인위적 삭제를 하지 않음
            tgt = data.get("target_map_xyz")
            print(f"[arm_bridge] EXPOSE 구간 도달 target_map={tgt} (물리 갈퀴 견인으로 soil_cover 제거 진행 중)", flush=True)

    def _on_cmd_vel(self, msg) -> None:
        self._command_received = True
        if self._spraying() or self.arm_state in ("POSITIONING", "OBSTRUCTED", "RETRACTING"):
            self.cmd_vel.fill(0)
            return
        self.cmd_vel[0] = max(-0.8, min(0.8, float(msg.linear.x)))
        self.cmd_vel[1] = max(-0.3, min(0.3, float(msg.linear.y)))
        self.cmd_vel[2] = max(-0.8, min(0.8, float(msg.angular.z)))
        self.last_cmd_t = time.monotonic()

    def _process_commands(self) -> None:
        """명령을 기다리지 않고 처리한다. 명령 콜백이 없거나 예산을 소진하면 제어로 복귀한다."""
        import rclpy

        deadline = time.perf_counter() + COMMAND_BUDGET_S
        for _ in range(COMMAND_SPINS_PER_FRAME):
            # spin_once의 반환값으로는 명령 수신 여부를 알 수 없다.
            self._command_received = False
            rclpy.spin_once(self.node, timeout_sec=0.0)
            if not self._command_received or time.perf_counter() >= deadline:
                break

    def _subscribe_commands(self) -> None:
        from geometry_msgs.msg import Twist
        from std_msgs.msg import String

        if self._arm_sub is None:
            self._arm_sub = self.node.create_subscription(
                String, "/excavate/arm_command", self._on_arm_cmd, self._command_qos
            )
        if self._spray_sub is None:
            self._spray_sub = self.node.create_subscription(
                String, "/spray/command", self._on_spray_cmd, self._command_qos
            )
        if self._vel_sub is None:
            self._vel_sub = self.node.create_subscription(
                Twist, "/cmd_vel", self._on_cmd_vel, self._command_qos
            )

    def _on_stop(self, _event) -> None:
        # Pause 후 계속할 때는 주행 위치를 유지한다. Stop 후에만 재배치한다.
        self.ready = self.init_failed = False
        self.init_fail = 0
        self._reset_control()
        # 구독 큐에 남은 이전 굴착·후진 명령까지 버리고 기립 후 다시 구독한다.
        if self.node is not None:
            for subscription in (self._arm_sub, self._vel_sub, self._spray_sub):
                if subscription is not None:
                    self.node.destroy_subscription(subscription)
        self._arm_sub = self._vel_sub = self._spray_sub = None
        if self.litter_rake is not None:
            self.litter_rake.reset()
        self._apply_arm_angles()
        self._sync_rake_collider()
        if self.hose_rig is not None:
            self.hose_rig.hose.p = self.hose_rig.hose.last = None  # 접힌 자세에서 호스 모양을 새로 잡는다
        self._update_hose(RENDERING_DT)

    def _initialize_stance(self):
        if self.surface is None:
            self.spot.initialize()
            self.spot.post_reset()
            self.spot.robot.set_joints_default_state(self.spot.default_pos)
            return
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
        # RL 정책은 post_reset()에서 이전 행동과 추론 주기를 초기화한다.
        if LOCOMOTION == "flat":
            self.spot._previous_action.fill(0)
            self.spot._policy_counter = 0
        self.spot.forward(self.physics_dt, np.zeros(3))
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

        if self.local_demo is not None:
            self.demo_dt += step_size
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

    def _fail_plant(self, fz):
        self.force_descend_active = False
        self.force_hold_active = False
        self.arm_state = "OBSTRUCTED"
        self.cmd_vel.fill(0)
        print(f"[arm_bridge] 접지 시간 초과 · Fz={fz:.1f}N · 간격(m)={self.tip_clearance} → OBSTRUCTED", flush=True)

    def _step_descent(self, dt, in_contact, fz):
        """하강 시작부터 3초 동안 수직 반력 또는 목표와 실제 끝단 위치로 접지를 확인한다."""
        if self.force_descend_elapsed > FORCE_SENSOR_TIMEOUT_S + 1e-9:
            self._fail_plant(fz)
            return
        threshold = FORCE_CONTACT_SHALLOW_N if self.cur_dig_depth <= 0.08 else FORCE_CONTACT_DEEP_N
        if in_contact and fz >= threshold:
            self.force_descend_active = False
            self.arm_state = "PLANTED"
            print(f"[arm_bridge] 지면 접촉 감지(Fz={fz:.1f}N >= {threshold:.1f}N) → PLANTED", flush=True)
            return

        # 힘 기반 하강 중 미감지 시 fallback_plant_z 도달 후 같은 프레임의 관절과 끝단을 대조한다.
        pos, rotation, pitch = self._arm_pose()
        gap = self.tip_clearance
        reached = self.descent_offset_m <= 1e-4
        limit = 0.0
        if reached:
            limit = self.descent_offset_m
            if gap is not None and math.isfinite(gap) and gap > PLANT_GAP_M:
                # 인위적 높이맵 하한을 두지 않고, 힘 접지 또는 실제 끝단 접지까지 기구학 한계 내에서 계속 하강한다.
                limit = self.descent_offset_m - gap
        self.descent_offset_m = max(limit, self.descent_offset_m - FORCE_DESCEND_RATE_MPS * dt)
        self._set_descent_target(pos, rotation)
        target = self.cur_target_base_xyz
        goal = self._dict_to_vec(
            _solve_2link_ik(tuple(target), pitch, rake_pitch_target_rad=RAKE_PITCH_DIG_RAD)
        )
        error = goal - self.arm_cur
        if reached and gap is not None and gap <= PLANT_GAP_M and np.max(np.abs(error)) < .02:
            self.force_descend_active = False
            self.arm_state = "PLANTED"
            print(f"[arm_bridge] 목표·관절 도달 및 끝단 간격 {gap:.3f}m → PLANTED", flush=True)
            return
        if self.force_descend_elapsed >= FORCE_SENSOR_TIMEOUT_S - 1e-9:
            self._fail_plant(fz)
            return
        max_step = ARM_SLEW_RATE_RAD_S * dt
        self.arm_cur = self.arm_cur + np.clip(error, -max_step, max_step)
        self._apply_arm_angles()

    def _on_update(self, event) -> None:
        if self.node is None or not self.ready:
            return
        if not omni.timeline.get_timeline_interface().is_playing():
            # 일시정지 시간을 하강·관절 보간 시간에 포함하지 않는다.
            self.last_update_t = 0.0
            return
        from nav_msgs.msg import Odometry
        from std_msgs.msg import String

        if self.local_demo is not None:
            # 단독 시연에서는 외부 팔·속도 명령을 구독하지 않는다.
            if self.demo_dt <= 0.:
                return
            elapsed = self.demo_dt
            self.demo_dt = 0.
            self.local_demo.step(self, elapsed)
            self.last_cmd_t = time.monotonic()
        elif self._command_qos is not None and (self._arm_sub is None or self._vel_sub is None):
            self._subscribe_commands()
        else:
            self._process_commands()

        if self.local_demo is None:
            now = time.monotonic()
            if self.last_update_t <= 0.0:
                elapsed = 0.02
            else:
                elapsed = now - self.last_update_t
            self.last_update_t = now
        # 관절의 한 프레임 이동량만 제한하고, 하강 제한 시간에는 전체 경과 시간을 반영한다.
        dt = max(1e-3, min(0.25, elapsed))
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
            self.force_descend_elapsed += elapsed
            self._step_descent(dt, in_contact, fz)
        elif self.force_hold_active:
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
        if self.spray_ctl is not None:
            self.spray_ctl.step(self, dt)
        self._sync_rake_collider()
        self._update_hose(dt)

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
                "force_control_active": True,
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

    def _create_locomotion(self, spawn_xyz):
        spawn_options = {}
        if self.surface is not None:
            local_usd = Path.home() / "rokey3_ws/Fire_Digger/isaac_sim/rl/.assets/spot.usd"
            spawn_options = dict(orientation=self.spawn_q.copy(),
                                 usd_path=str(local_usd) if local_usd.is_file() else None)
        if LOCOMOTION == "flat":
            from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy
            return SpotFlatTerrainPolicy(prim_path=SPOT_PATH, name="Spot", position=np.array(spawn_xyz), **spawn_options)

        src_dir = next((d for d in ISAAC_SIM_DIR_CANDIDATES if (d / "spot_rl_policy.py").is_file()), None)
        if src_dir is None:
            raise FileNotFoundError(f"spot_rl_policy.py 없음: {ISAAC_SIM_DIR_CANDIDATES}")
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        import spot_rl_policy
        importlib.reload(spot_rl_policy)  # Script Editor 재실행 시 수정 내용 반영

        ckpt = spot_rl_policy.find_file(RL_CHECKPOINT_CANDIDATES)
        if ckpt is None:
            raise FileNotFoundError(
                "험지 RL 체크포인트(curriculum_phase5_best.pt) 없음 → isaac_sim/rl/checkpoints/ 에 두거나 "
                f"FIRE_DIGGER_RL_CKPT 로 지정. 탐색: {RL_CHECKPOINT_CANDIDATES}"
            )
        # Smooth 장면의 스캔 실패 지점은 현재 장면의 높이맵으로 보완한다.
        raycast = TerrainHeight._raycast if self.surface is not None else self.terrain.raycast
        ground_z_many = spot_rl_policy.make_ground_z_many(
            lambda x, y: raycast(x, y, spot_rl_policy.SCAN_IGNORE_PATH_KEYS),
            self.surface if self.surface is not None else self.terrain.heightmap,
        )
        return spot_rl_policy.SpotRLLocomotion(
            prim_path=SPOT_PATH,
            position=spawn_xyz,
            checkpoint=ckpt,
            ground_z_many=ground_z_many,
            stowed_usd=spot_rl_policy.find_file(RL_STOWED_USD_CANDIDATES),
            **spawn_options,
        )

    def _connect_litter_rake(self, stage) -> None:
        """현재 장면의 낙엽 레이어를 사용하고 통합 실행기가 연결한 객체는 유지한다."""
        if self.litter_rake is not None or self.surface is None:
            return
        litter = stage.GetPrimAtPath("/World/PostFireWorld/Litter")
        if not litter:
            return
        for spec in litter.GetPrimStack():
            folder = Path(spec.layer.realPath).parent
            if folder.name != "effects_litter":
                continue
            scripts = [p / "runtime/litter_rake.py" for p in ISAAC_SIM_DIR_CANDIDATES]
            script = next((p for p in scripts if p.is_file()), None)
            if script is None:
                raise FileNotFoundError(f"낙엽 처리 스크립트 누락: {scripts}")
            tools = runpy.run_path(str(script))
            self.litter_rake = tools["LitterRake"](stage, folder, self.surface)
            print(f"[arm_bridge] LitterRake 연결 완료 · 낙엽 더미 {len(self.litter_rake.piles)}개", flush=True)
            return

    async def setup(self) -> None:
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from std_msgs.msg import String
        from isaacsim.core.api import World

        stage = omni.usd.get_context().get_stage()
        if not omni.timeline.get_timeline_interface().is_stopped():
            raise RuntimeError("Stop 후 굴착 브리지를 실행하세요.")
        self._connect_litter_rake(stage)
        if self.litter_rake is not None:
            _use_ground_below_litter(stage)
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
        self.world = World(stage_units_in_meters=1.0, physics_dt=self.physics_dt, rendering_dt=RENDERING_DT)
        await self.world.initialize_simulation_context_async()
        # 빈 씬(File → New)에서 바로 실행해도 잘 보이도록 기본 조명 보장
        if not any(p.GetTypeName().endswith("Light") for p in stage.Traverse()):
            from pxr import UsdLux
            light = UsdLux.DomeLight.Define(stage, "/World/DefaultDomeLight")
            light.CreateIntensityAttr(1000.0)

        if self.surface is None:
            self.spawn = self.terrain.spawn_xyz()
        self.spot = self._create_locomotion(self.spawn)
        print(f"[arm_bridge] Spot 스폰 위치: {self.spawn} (보행={LOCOMOTION})", flush=True)
        if self.surface:
            root = stage.GetPrimAtPath(SPOT_PATH)
            if not root or not root.HasAPI(UsdPhysics.ArticulationRootAPI):
                raise RuntimeError(f"{SPOT_PATH}에 Spot 물리 관절 루트가 없습니다.")
            print(f"[arm_bridge] Spot 물리 루트 확인 · 시작 위치 {self.spawn}", flush=True)
            _bind_foot_material(stage)
        # /World/Spot/body 위에 Spot Arm + 4발 갈퀴 부착
        body_path = _find_body_path(stage, SPOT_PATH)
        self.joint_ops = _build_arm_and_rake_rig(stage, body_path)
        self.hose_rig = _attach_suppression_kit(stage, body_path)
        self.rake_root_path = (
            f"{body_path}/arm_rig/arm0_link_sh0/arm0_link_sh1/arm0_link_el0/"
            "arm0_link_el1/arm0_link_wr0/arm0_link_wr1/rake"
        )
        self.rake_col_ops = _create_rake_kinematic_collider(stage)
        self._init_contact_sensor()

        self.world.add_physics_callback("spot_arm_excavate", callback_fn=self._on_physics_step)
        tl = omni.timeline.get_timeline_interface()
        self._tl_sub = tl.get_timeline_event_stream().create_subscription_to_pop_by_type(
            int(omni.timeline.TimelineEventType.STOP), self._on_stop
        )

        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("spot_arm_excavate_bridge")
        if self.local_demo is None:
            self._connect_spray(stage, body_path)
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._command_qos = reliable
        self.arm_status_pub = self.node.create_publisher(String, "/excavate/arm_status", reliable)
        self.spray_status_pub = self.node.create_publisher(String, "/spray/status", reliable)
        if self.publish_odom:
            self.odom_pub = self.node.create_publisher(Odometry, "/odom", qos_profile_sensor_data)

        stream = omni.kit.app.get_app().get_update_event_stream()
        self._update_sub = stream.create_subscription_to_pop(self._on_update, name="spot_arm_excavate_update")
        if self.local_demo is not None:
            print("[arm_bridge] 단독 시연 준비 · 전면 카메라 연결 후 Play를 누르세요.", flush=True)
        else:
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
        self._arm_sub = self._vel_sub = self._spray_sub = None


def main() -> None:
    import traceback

    if not omni.timeline.get_timeline_interface().is_stopped():
        raise RuntimeError("Stop 후 굴착 브리지를 실행하세요.")
    folder = _stage_terrain(omni.usd.get_context().get_stage())
    old = getattr(builtins, "_fire_digger_arm_bridge", None)
    if old is not None:
        old.cleanup()
    bridge = SpotArmExcavateBridge(folder, DEFAULT_SPAWN_XYZ[:2])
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

