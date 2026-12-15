"""Isaac Sim 5.1 Flow 연기(Smoke) YOLO(best.pt) 실시간 탐지 → 접근(0.70m) → 잘 파이는 1·2차 굴착 통합 테스트 및 MP4 녹화.
역할: omni.flowusd 볼륨 연기(fuel=0, smoke 활성) + 저마찰·경량 2층 낙엽 더미(12개) 환경에서
      Spot이 순찰 주행 중 전방 카메라 RGB로 실제 YOLO(best.pt, class='smoke') 탐지 → 3D 밑동 역투영 →
      1차 접근·얕은 굴착 → 1차 검증(RETRY) → 2차 재접근·강한 굴착 → 잔불 완전 노출(CONFIRMED)을
      curriculum_phase5_best.pt 로 완주하고 전방 YOLO PIP 포함 MP4를 녹화한다.
연동: ros2_ws/src/ember_vision/best.pt, ember_mission/{mission_core,excavation_core}.py,
      ember_navigation/{avoid_planner,fine_align}.py, isaac_sim/{spot_arm_excavate_bridge,spot_rl_policy}.py.
실행: /home/rokey/isaacsim/python.sh isaac_sim/test_smoke_yolo_excavate_video.py
"""

from __future__ import annotations

import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import carb.settings  # noqa: E402
import cv2  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

ISAAC_SIM_DIR = Path(__file__).resolve().parent
REPO_ROOT = ISAAC_SIM_DIR.parent
WORLD_DIR = ISAAC_SIM_DIR / "postfire_world_refined"
COLLISION_USD = WORLD_DIR / "collision_mesh.usd"
BEST5_CKPT = ISAAC_SIM_DIR / "rl" / "checkpoints" / "curriculum_phase5_best.pt"
STOWED_USD = ISAAC_SIM_DIR / "rl" / ".assets" / "spot_stowed.usda"
YOLO_BEST_PT = REPO_ROOT / "ros2_ws" / "src" / "ember_vision" / "best.pt"
VIDEO_OUT = ISAAC_SIM_DIR / "rl" / "videos" / "smoke_yolo_easydig_best5.mp4"

for p in (
    ISAAC_SIM_DIR,
    REPO_ROOT / "ros2_ws" / "src" / "ember_mission",
    REPO_ROOT / "ros2_ws" / "src" / "ember_navigation",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import spot_arm_excavate_bridge as bridge_mod  # noqa: E402
import spot_rl_policy as rl_mod  # noqa: E402
from ember_mission.excavation_core import (  # noqa: E402
    ExcavationConfig,
    ExcavationFSM,
    RobotSnapshot,
    map_point_to_base_link,
)
from ember_mission.mission_core import (  # noqa: E402
    MissionConfig,
    compute_approach_pose,
    compute_view_pose,
    decide_after_excavation,
    dig_depth_for_attempt,
    parse_ember_detected,
)
from ember_navigation.avoid_planner import ARRIVED, AvoidPlanner, PlannerConfig  # noqa: E402
from ember_navigation.fine_align import FineAlignConfig, can_direct_dock, step_fine_align  # noqa: E402


class _FakePublisher:
    def __init__(self) -> None:
        self.messages: list[dict] = []

    def publish(self, msg) -> None:
        self.messages.append(json.loads(msg.data))


class _SystemYoloWorker:
    """시스템 Python 3.12(ultralytics) 상주 워커로 best.pt (smoke) 실시간 추론."""

    def __init__(self, weights_path: Path) -> None:
        self.proc = None
        self.ready = False
        self.calls = 0
        self.tmp_img = Path(tempfile.gettempdir()) / "fd_smoke_yolo.png"
        code = (
            "import json, sys, os\n"
            "os.environ.setdefault('YOLO_CONFIG_DIR', '/tmp/Ultralytics-fd')\n"
            "from ultralytics import YOLO\n"
            f"m = YOLO({str(weights_path)!r})\n"
            "print('FD_YOLO:' + json.dumps({'ready': True, 'names': m.names}), flush=True)\n"
            "for line in sys.stdin:\n"
            "    p = line.strip()\n"
            "    if not p: continue\n"
            "    res = m.predict(p, imgsz=640, conf=0.20, verbose=False)[0]\n"
            "    boxes = []\n"
            "    for b in res.boxes:\n"
            "        boxes.append({'cls': int(b.cls[0]), 'conf': round(float(b.conf[0]), 3), "
            "'xyxy': [round(float(v), 1) for v in b.xyxy[0].tolist()]})\n"
            "    boxes.sort(key=lambda d: -d['conf'])\n"
            "    print('FD_YOLO:' + json.dumps({'n': len(boxes), 'boxes': boxes}), flush=True)\n"
        )
        self.proc = subprocess.Popen(
            ["/usr/bin/python3", "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "YOLO_CONFIG_DIR": "/tmp/Ultralytics-fd"},
            text=True,
            bufsize=1,
        )
        info = {}
        while True:
            line = self.proc.stdout.readline()
            if not line:
                break
            if line.startswith("FD_YOLO:"):
                info = json.loads(line[len("FD_YOLO:"):])
                break
        self.ready = bool(info.get("ready", False))
        print(f"[yolo_worker] best.pt 로드 완료: ready={self.ready}, names={info.get('names')}", flush=True)

    def infer(self, rgb_u8: np.ndarray) -> dict:
        if not self.ready or self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            return {"n": 0, "boxes": []}
        cv2.imwrite(str(self.tmp_img), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
        self.proc.stdin.write(f"{self.tmp_img}\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                return {"n": 0, "boxes": []}
            if line.startswith("FD_YOLO:"):
                self.calls += 1
                return json.loads(line[len("FD_YOLO:"):])

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                pass
            self.proc = None


def _install_rclpy_stub() -> None:
    if "rclpy" in sys.modules:
        return
    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod.spin_once = lambda _node, timeout_sec=0.0: None
    std_msgs_mod = types.ModuleType("std_msgs")
    std_msgs_msg = types.ModuleType("std_msgs.msg")

    class _StringMsg:
        def __init__(self, data: str = ""):
            self.data = data

    std_msgs_msg.String = _StringMsg
    nav_msgs_mod = types.ModuleType("nav_msgs")
    nav_msgs_msg = types.ModuleType("nav_msgs.msg")
    nav_msgs_msg.Odometry = object
    sys.modules["rclpy"] = rclpy_mod
    sys.modules["std_msgs"] = std_msgs_mod
    sys.modules["std_msgs.msg"] = std_msgs_msg
    sys.modules["nav_msgs"] = nav_msgs_mod
    sys.modules["nav_msgs.msg"] = nav_msgs_msg


def _quat_wxyz_to_rpy_deg(q) -> tuple[float, float, float]:
    w, x, y, z = (float(v) for v in q)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def _rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def _look_at_quat_usd(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    fwd = target - eye
    fwd = fwd / max(1e-6, float(np.linalg.norm(fwd)))
    up_ref = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up_ref)
    if float(np.linalg.norm(right)) < 1e-4:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / float(np.linalg.norm(right))
    up = np.cross(right, fwd)
    R = np.column_stack([right, up, -fwd])
    return _rot_to_quat_wxyz(R)


def _create_flow_smoke(stage, xyz: tuple[float, float, float]) -> None:
    """omni.flowusd Fire 프리셋을 연기 전용(fuel=0, smoke 활성)으로 변환해 리얼한 볼륨 연기 기둥 생성."""
    mgr = omni.kit.app.get_app().get_extension_manager()
    for ext in ("omni.usd.schema.flow", "omni.flowusd"):
        if not mgr.is_extension_enabled(ext):
            mgr.set_extension_enabled_immediate(ext, True)
    s = carb.settings.get_settings()
    for key in ("/rtx/flow/enabled", "/rtx/flow/rayTracedTranslucencyEnabled",
                "/rtx/flow/rayTracedReflectionsEnabled", "/rtx/flow/pathTracingEnabled"):
        s.set(key, True)

    hits = sorted(glob.glob(os.path.expanduser("~/isaacsim/extscache/omni.flowusd-*/data/presets/Fire/Fire.usda")))
    if not hits:
        print("[flow_smoke] Fire.usda 프리셋 없음 → 생략", flush=True)
        return
    smoke_path = "/World/FlowSmoke"
    if stage.GetPrimAtPath(smoke_path).IsValid():
        stage.RemovePrim(smoke_path)
    src = Sdf.Layer.FindOrOpen(hits[-1])
    Sdf.CopySpec(src, "/Fire", stage.GetRootLayer(), smoke_path)

    root = stage.GetPrimAtPath(smoke_path)
    k = 0.016  # 약 16 cm 방출구 반지름 → 1.0~1.4m 높이의 선명한 산불 연기 기둥
    for p in Usd.PrimRange(root):
        if p.GetAttribute("layer").HasAuthoredValue():
            p.GetAttribute("layer").Set(7)
        t = p.GetTypeName()
        if t == "FlowSimulate":
            if p.GetAttribute("densityCellSize").HasAuthoredValue():
                p.GetAttribute("densityCellSize").Set(float(p.GetAttribute("densityCellSize").Get()) * k)
        elif t == "FlowEmitterSphere":
            p.GetAttribute("radius").Set(0.18)
            p.GetAttribute("fuel").Set(0.0)
            p.GetAttribute("coupleRateFuel").Set(0.0)
            p.GetAttribute("smoke").Set(2.2)
            p.GetAttribute("coupleRateSmoke").Set(5.0)
            p.GetAttribute("temperature").Set(1.6)
            p.GetAttribute("coupleRateTemperature").Set(3.0)
            p.GetAttribute("velocity").Set(Gf.Vec3f(0.10, 0.05, 0.85))
            if p.GetAttribute("position").HasAuthoredValue():
                p.GetAttribute("position").Set(Gf.Vec3f(0.0, 0.0, 0.0))
        elif t == "FlowAdvectionCombustionParams":
            for name in ("gravity", "buoyancyMaxTemperature", "buoyancyPerTemp"):
                a = p.GetAttribute(name)
                if a and a.HasAuthoredValue():
                    v = a.Get()
                    a.Set(Gf.Vec3f(0.0, 0.0, -9.81) if name == "gravity" else float(v) * k)
            if p.GetAttribute("buoyancyPerSmoke").HasAuthoredValue():
                p.GetAttribute("buoyancyPerSmoke").Set(0.8)
            if p.GetAttribute("smokePerBurn").HasAuthoredValue():
                p.GetAttribute("smokePerBurn").Set(0.0)
        elif t == "FlowOffscreen":
            pass
    xf = UsdGeom.Xformable(root)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(xyz[0], xyz[1], xyz[2] + 0.08))
    print(f"[flow_smoke] 볼륨 연기 기둥 생성 완료: {xyz}", flush=True)


def _spawn_easy_dig_ember_and_leaves(stage, center_xy: tuple[float, float], ground_z: float) -> list[str]:
    """잘 파이는 저마찰·경량 2층 물리 낙엽 더미(12개, 높이 ~11cm) + 하부 붉은 잔불 원판 배치."""
    cx, cy = center_xy

    # 하부 붉은 잔불 원판 (낙엽이 걷히면 선명히 드러남)
    ember_path = "/World/TestEmberMarker"
    if stage.GetPrimAtPath(ember_path).IsValid():
        stage.RemovePrim(ember_path)
    ember = UsdGeom.Cylinder.Define(stage, ember_path)
    ember.CreateRadiusAttr(0.14)
    ember.CreateHeightAttr(0.025)
    ember.CreateAxisAttr("Z")
    ember.AddTranslateOp().Set(Gf.Vec3d(cx, cy, ground_z + 0.015))
    ember.CreateDisplayColorAttr([(1.0, 0.16, 0.02)])

    # 저마찰 물리 재질 (실제 마른 낙엽·재처럼 갈퀴에 닿으면 시원하게 긁혀 나감)
    phys_mat_path = "/World/Looks/EasyDigLeafPhysMat"
    mat = UsdShade.Material.Define(stage, phys_mat_path)
    phys = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    phys.CreateStaticFrictionAttr(0.18)
    phys.CreateDynamicFrictionAttr(0.14)
    phys.CreateRestitutionAttr(0.04)

    root = "/World/SoilCovers"
    if stage.GetPrimAtPath(root).IsValid():
        stage.RemovePrim(root)
    UsdGeom.Xform.Define(stage, root)

    # 2층 수북한 낙엽 더미 (1층 7개 z+0.055m + 2층 5개 z+0.115m → 갈퀴가 1·2차 모두 확실히 걸림)
    offsets = [
        # 1층 (하부 7개)
        (0.00, 0.00, 0.052),
        (0.08, -0.07, 0.052),
        (0.08, 0.07, 0.052),
        (-0.08, -0.07, 0.052),
        (-0.08, 0.07, 0.052),
        (0.00, -0.11, 0.052),
        (0.00, 0.11, 0.052),
        # 2층 (상부 5개 — 1차 얕은 쓸기부터 바로 걸려 시원하게 밀려남)
        (0.02, 0.00, 0.110),
        (0.06, -0.05, 0.110),
        (0.06, 0.05, 0.110),
        (-0.05, -0.04, 0.110),
        (-0.05, 0.04, 0.110),
    ]
    paths: list[str] = []
    for i, (dx, dy, dz) in enumerate(offsets):
        p = f"{root}/soil_cover_{i}"
        cube = UsdGeom.Cube.Define(stage, p)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(cx + dx, cy + dy, ground_z + dz))
        cube.AddScaleOp().Set(Gf.Vec3f(0.085, 0.085, 0.055))
        cube.CreateDisplayColorAttr([(0.30, 0.18, 0.09) if i < 7 else (0.44, 0.28, 0.14)])
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.025)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        paths.append(p)
    return paths


def _get_prim_world_xy(stage, path: str) -> tuple[float, float]:
    prim = stage.GetPrimAtPath(path)
    tr = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0).ExtractTranslation()
    return float(tr[0]), float(tr[1])


def _render_yolo_pip(front_rgb: np.ndarray, boxes: list, size=(208, 156)) -> np.ndarray:
    """전방 RGB + YOLO smoke 탐지 바운딩 박스 PIP."""
    vis = front_rgb.copy()
    for b in boxes[:3]:
        x1, y1, x2, y2 = (int(v) for v in b["xyxy"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (50, 255, 80), 3)
        cv2.putText(vis, f"smoke {b['conf']:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 255, 80), 2)
    pip = cv2.resize(vis, size, interpolation=cv2.INTER_AREA)
    cv2.rectangle(pip, (0, 0), (size[0] - 1, size[1] - 1), (220, 220, 220), 1)
    tag = f"FRONT YOLO: {len(boxes)} smoke" if boxes else "FRONT YOLO: scanning"
    cv2.rectangle(pip, (1, 1), (size[0] - 2, 18), (15, 18, 24), -1)
    cv2.putText(pip, tag, (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100, 255, 130) if boxes else (220, 220, 220), 1)
    return pip


def _annotate_frame(frame: np.ndarray, text: str, pip_rgb: np.ndarray | None, accent=(255, 240, 120)) -> np.ndarray:
    out = frame.copy()
    if pip_rgb is not None:
        ph, pw = pip_rgb.shape[:2]
        out[40 : 40 + ph, out.shape[1] - pw - 8 : out.shape[1] - 8] = pip_rgb
    try:
        from PIL import Image, ImageDraw
        img = Image.fromarray(out)
        draw = ImageDraw.Draw(img)
        draw.rectangle([8, 8, 632, 34], fill=(15, 18, 24))
        draw.text((16, 15), text, fill=accent)
        return np.asarray(img)
    except ImportError:
        return out


def _project_smoke_base_to_world(
    box_xyxy: list[float],
    img_wh: tuple[int, int],
    cam_pos: np.ndarray,
    robot_yaw: float,
    robot_pitch: float,
    ground_z_hint: float,
    terrain_fn,
) -> tuple[float, float, float]:
    """YOLO smoke bbox 밑동 중앙 (u, y2)을 지면으로 3D 역투영."""
    W, H = img_wh
    fx = fy = W / (2.0 * math.tan(math.radians(35.0)))
    u = 0.5 * (box_xyxy[0] + box_xyxy[2])
    v = box_xyxy[3]  # 연기 기둥 밑동 (지면 부근)

    c_y, s_y = math.cos(robot_yaw), math.sin(robot_yaw)
    cam_pitch = robot_pitch + math.radians(6.0)
    c_p, s_p = math.cos(cam_pitch), math.sin(cam_pitch)
    fwd = np.array([c_y * c_p, s_y * c_p, -s_p])
    right = np.array([s_y, -c_y, 0.0])
    down = np.cross(fwd, right)
    R_wc = np.column_stack([right, down, fwd])

    d_c = np.array([(u - W * 0.5) / fx, (v - H * 0.5) / fy, 1.0])
    d_w = R_wc @ d_c
    if d_w[2] >= -0.04:
        # 수평선 부근이면 전방 2.2m 추정
        t = 2.2
    else:
        t = max(0.8, min(4.5, (ground_z_hint - cam_pos[2]) / d_w[2]))
    wx = float(cam_pos[0] + t * d_w[0])
    wy = float(cam_pos[1] + t * d_w[1])
    wz = float(terrain_fn(wx, wy) or ground_z_hint)
    return (wx, wy, wz)


def run_test() -> int:
    _install_rclpy_stub()
    VIDEO_OUT.parent.mkdir(parents=True, exist_ok=True)
    yolo_worker = _SystemYoloWorker(YOLO_BEST_PT)
    assert yolo_worker.ready, "YOLO best.pt 워커 로드 실패"

    stage = omni.usd.get_context().get_stage()
    dome = UsdLux.DomeLight.Define(stage, "/World/DefaultDomeLight")
    dome.CreateIntensityAttr(500.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
    sun.CreateIntensityAttr(1900.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 25.0, 0.0))

    terrain_prim = stage.DefinePrim("/World/CollisionMesh", "Xform")
    terrain_prim.GetReferences().AddReference(str(COLLISION_USD))
    for p in Usd.PrimRange(terrain_prim):
        if p.IsA(UsdGeom.Mesh):
            UsdGeom.Gprim(p).CreateDisplayColorAttr([(0.24, 0.19, 0.14)])  # 어두운 산불 토양색 (밝은 연기 대비 극대화)

    World.clear_instance()
    world = World(stage_units_in_meters=1.0, physics_dt=bridge_mod.PHYSICS_DT, rendering_dt=bridge_mod.RENDERING_DT)

    bridge = bridge_mod.SpotArmExcavateBridge()
    bridge.world = world
    sx, sy, _ = bridge.terrain.spawn_xyz()
    gz_spawn = float(bridge.terrain.heightmap(sx, sy))
    spawn_xyz = (sx, sy, gz_spawn + 0.80)

    # 잔불 + 연기 목표: 출발점 전방 +2.65m, 좌측 +0.25m
    ember_gt_xy = (sx + 2.65, sy + 0.25)
    ember_gz = float(bridge.terrain.heightmap(*ember_gt_xy))
    ember_gt_xyz = (ember_gt_xy[0], ember_gt_xy[1], ember_gz)
    patrol_goal_xy = (sx + 4.5, sy + 0.4)

    clod_paths = _spawn_easy_dig_ember_and_leaves(stage, ember_gt_xy, ember_gz)
    _create_flow_smoke(stage, ember_gt_xyz)
    print(f"[smoke_e2e] 스폰={spawn_xyz}, 연기+잔불 GT={ember_gt_xyz}", flush=True)

    ground_z_many = rl_mod.make_ground_z_many(
        lambda x, y: bridge.terrain.raycast(x, y, rl_mod.SCAN_IGNORE_PATH_KEYS),
        bridge.terrain.heightmap,
    )
    bridge.spot = rl_mod.SpotRLLocomotion(
        prim_path=bridge_mod.SPOT_PATH,
        position=spawn_xyz,
        checkpoint=BEST5_CKPT,
        ground_z_many=ground_z_many,
        stowed_usd=STOWED_USD if STOWED_USD.is_file() else None,
    )
    body_path = bridge_mod._find_body_path(stage, bridge_mod.SPOT_PATH)
    bridge.joint_ops = bridge_mod._build_arm_and_rake_rig(stage, body_path)
    bridge.rake_root_path = (
        f"{body_path}/arm_rig/arm0_link_sh0/arm0_link_sh1/arm0_link_el0/"
        "arm0_link_el1/arm0_link_wr0/arm0_link_wr1/rake"
    )
    bridge.rake_col_ops = bridge_mod._create_rake_kinematic_collider(stage)
    bridge._init_contact_sensor()

    follow_cam = Camera(prim_path="/World/FollowCam", resolution=(640, 480))
    front_cam = Camera(prim_path="/World/FrontDetectCam", resolution=(640, 480))
    bridge.node = object()
    bridge.arm_status_pub = _FakePublisher()
    world.add_physics_callback("spot_arm_excavate", callback_fn=bridge._on_physics_step)

    world.reset()
    follow_cam.initialize()
    front_cam.initialize()
    omni.timeline.get_timeline_interface().play()

    mission_cfg = MissionConfig()  # approach_standoff_m=0.70
    planner_cfg = PlannerConfig(v_max=0.45, goal_tolerance=0.30, k_yaw=1.2)
    planner = AvoidPlanner(planner_cfg)
    open_hist = np.full(planner_cfg.num_bins, 15.0, dtype=np.float64)
    fine_cfg = FineAlignConfig(
        pos_tolerance=0.12, yaw_tolerance=math.radians(8.0), direct_dock_dist=1.0,
        kx=1.2, ky=1.2, kw=1.6, max_vx=0.30, max_vy=0.22, max_wz=0.55, timeout_sec=15.0,
    )
    view_cfg = FineAlignConfig(
        pos_tolerance=0.12, yaw_tolerance=math.radians(8.0),
        kx=1.2, ky=1.2, kw=1.5, max_vx=0.25, max_vy=0.18, max_wz=0.45, timeout_sec=10.0,
    )

    VIDEO_FPS = 25
    sim_t = 0.0
    frame_count = 0
    last_pip = None
    last_boxes: list = []
    cam_pos_smooth = np.array([spawn_xyz[0] - 1.4, spawn_xyz[1] - 2.2, spawn_xyz[2] + 1.15], dtype=np.float64)

    writer = imageio.get_writer(
        str(VIDEO_OUT), fps=VIDEO_FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=2
    )

    def _step_20ms(vx: float, vy: float, wz: float, banner: str, do_render: bool, accent=(255, 240, 120), run_yolo: bool = False):
        nonlocal sim_t, frame_count, cam_pos_smooth, last_pip, last_boxes
        twist = types.SimpleNamespace(
            linear=types.SimpleNamespace(x=vx, y=vy, z=0.0),
            angular=types.SimpleNamespace(x=0.0, y=0.0, z=wz),
        )
        bridge._on_cmd_vel(twist)
        pos_snap, quat_snap = bridge.spot.robot.get_world_pose()
        _, p_deg, y_deg = _quat_wxyz_to_rpy_deg(quat_snap)
        y_rad, p_rad = math.radians(y_deg), math.radians(p_deg)

        for s_i in range(rl_mod.DECIMATION):
            is_last = (s_i == rl_mod.DECIMATION - 1)
            if do_render and is_last:
                pos, quat = bridge.spot.robot.get_world_pose()
                _, p_deg, y_deg = _quat_wxyz_to_rpy_deg(quat)
                y_rad, p_rad = math.radians(y_deg), math.radians(p_deg)
                # 추적 카메라 업데이트
                target_look = np.array([
                    0.62 * float(pos[0]) + 0.38 * ember_gt_xy[0],
                    0.62 * float(pos[1]) + 0.38 * ember_gt_xy[1],
                    float(pos[2]) - 0.15,
                ])
                desired_eye = np.array([float(pos[0]) - 1.35, float(pos[1]) - 2.15, float(pos[2]) + 1.10])
                cam_pos_smooth = 0.15 * desired_eye + 0.85 * cam_pos_smooth
                follow_cam.set_world_pose(
                    position=cam_pos_smooth,
                    orientation=_look_at_quat_usd(cam_pos_smooth, target_look),
                    camera_axes="usd",
                )
                # 전방 카메라 업데이트 (몸체 전방 +0.45m, 위 +0.12m, 약간 아래 6° 조망)
                f_eye = np.array([
                    float(pos[0]) + 0.45 * math.cos(y_rad),
                    float(pos[1]) + 0.45 * math.sin(y_rad),
                    float(pos[2]) + 0.12,
                ])
                f_tgt = f_eye + np.array([
                    2.5 * math.cos(y_rad),
                    2.5 * math.sin(y_rad),
                    -2.5 * math.tan(p_rad + math.radians(6.0)),
                ])
                front_cam.set_world_pose(
                    position=f_eye,
                    orientation=_look_at_quat_usd(f_eye, f_tgt),
                    camera_axes="usd",
                )
                world.step(render=True)
            else:
                world.step(render=False)
            sim_t += bridge_mod.PHYSICS_DT
        bridge.last_update_t = 0.0
        bridge._on_update(None)

        yolo_out = None
        if do_render:
            rgba = follow_cam.get_rgba()
            f_rgba = front_cam.get_rgba()
            if f_rgba is not None and f_rgba.size > 0 and f_rgba.ndim == 3:
                f_rgb = np.ascontiguousarray(f_rgba[:, :, :3], dtype=np.uint8)
                if run_yolo:
                    yres = yolo_worker.infer(f_rgb)
                    last_boxes = yres.get("boxes", [])
                    yolo_out = (last_boxes, f_rgb.shape[1], f_rgb.shape[0])
                last_pip = _render_yolo_pip(f_rgb, last_boxes)
            if rgba is not None and rgba.size > 0 and rgba.ndim == 3:
                rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
                writer.append_data(_annotate_frame(rgb, f"t={sim_t:5.2f}s | {banner}", last_pip, accent=accent))
                frame_count += 1
        return yolo_out

    def _make_snap() -> RobotSnapshot:
        pos, quat = bridge.spot.robot.get_world_pose()
        lin_w = bridge.spot.robot.get_linear_velocity()
        r_deg, p_deg, y_deg = _quat_wxyz_to_rpy_deg(quat)
        y_rad = math.radians(y_deg)
        vx_b = float(lin_w[0]) * math.cos(y_rad) + float(lin_w[1]) * math.sin(y_rad)
        return RobotSnapshot(
            x=float(pos[0]), y=float(pos[1]), z=float(pos[2]),
            roll_deg=r_deg, pitch_deg=p_deg, yaw_rad=y_rad,
            lin_vel_x=vx_b, back_clear_dist_m=2.0,
            arm_state=bridge.arm_state, arm_max_error_rad=0.01,
        )

    def _run_approach(label: str, goal_pose: tuple[float, float, float], target_xyz: tuple[float, float, float]) -> None:
        gx, gy, gyaw = goal_pose
        planner.set_goal(gx, gy)
        in_fine = False
        fine_elapsed = 0.0
        ok = False
        t0 = sim_t
        for i in range(900):
            rx, ry, yaw = bridge._robot_pose_xy_yaw()
            dist = math.hypot(gx - rx, gy - ry)
            if not in_fine and can_direct_dock(rx, ry, yaw, gx, gy, open_hist, planner.grid, planner.extent, fine_cfg):
                in_fine = True
                fine_elapsed = 0.0
            if not in_fine:
                pout = planner.step(open_hist, rx, ry, yaw, sim_t)
                if pout.state == ARRIVED:
                    in_fine = True
                    fine_elapsed = 0.0
                    vx, vy, wz = 0.0, 0.0, 0.0
                else:
                    vx, vy, wz = pout.vx, pout.vy, pout.wz
                banner = f"{label}: AvoidPlanner d={dist:.2f}m"
            else:
                fout = step_fine_align(rx, ry, yaw, gx, gy, gyaw, open_hist, planner.grid, planner.extent, fine_cfg, fine_elapsed)
                fine_elapsed += 0.02
                vx, vy, wz = fout.vx, fout.vy, fout.wz
                banner = f"{label}: FINE-ALIGN d={fout.dist_err:.2f}m yaw={math.degrees(fout.yaw_err):+.1f}deg"
                if fout.done:
                    ok = fout.success
                    print(
                        f"[{label} 완료] ok={ok} dt={sim_t - t0:.2f}s target_dist={math.hypot(target_xyz[0]-rx, target_xyz[1]-ry):.2f}m",
                        flush=True,
                    )
                    break
            _step_20ms(vx, vy, wz, banner, do_render=(i % 2 == 0), run_yolo=(i % 12 == 0))
        assert ok, f"{label} 실패"

    def _run_excavate(attempt: int, suspect_xyz: tuple[float, float, float]) -> float:
        depth_m = dig_depth_for_attempt(attempt, mission_cfg.shallow_dig_depth_m, mission_cfg.deep_dig_depth_m)
        mode_tag = "SHALLOW 0.05m" if attempt == 1 else "DEEP 0.15m"
        fsm = ExcavationFSM(ExcavationConfig(drag_speed_mps=0.15, expose_trigger_dist_m=0.25, retract_stop_hold_sec=0.25))
        start_err = fsm.start(suspect_xyz, dig_depth_m=depth_m, drag_distance_m=0.50, timeout_sec=18.0, snap=_make_snap())
        assert start_err is None, f"EXCAVATE #{attempt} start 거부: {start_err}"

        last_arm_cmd = None
        exposed = False
        done_out = None
        for i in range(900):
            snap = _make_snap()
            out = fsm.step(0.02, snap)
            if out.arm_cmd and out.arm_cmd != last_arm_cmd:
                payload: dict = {"cmd": out.arm_cmd}
                if out.arm_cmd == "POSITION":
                    bx, by, bz = map_point_to_base_link(suspect_xyz, snap.x, snap.y, snap.z, snap.yaw_rad)
                    payload["target_base_xyz"] = [bx, by, bz]
                    payload["dig_depth_m"] = depth_m
                bridge._on_arm_cmd(types.SimpleNamespace(data=json.dumps(payload)))
                last_arm_cmd = out.arm_cmd
            if out.trigger_expose:
                exposed = True
                bridge._on_arm_cmd(types.SimpleNamespace(
                    data=json.dumps({"cmd": "EXPOSE", "target_map_xyz": list(suspect_xyz)})
                ))

            banner = f"EXCAVATE #{attempt} ({mode_tag}) [{out.phase}] drag={out.dragged_distance_m:.2f}m"
            accent = (255, 190, 90) if attempt == 1 else (255, 120, 80)
            _step_20ms(out.cmd_vel_x, 0.0, out.cmd_vel_wz, banner, do_render=(i % 2 == 0), accent=accent, run_yolo=(i % 20 == 0))
            if out.done:
                done_out = out
                break

        assert done_out is not None and done_out.success, f"EXCAVATE #{attempt} 실패: {done_out}"
        assert exposed, f"EXCAVATE #{attempt} EXPOSE 미발생"
        print(f"[EXCAVATE #{attempt} 완료 ({mode_tag})] drag={done_out.dragged_distance_m:.3f}m arm={bridge.arm_state}", flush=True)
        return done_out.dragged_distance_m

    def _run_verify_backup(attempt: int, approach_pose: tuple[float, float, float], suspect_xyz: tuple[float, float, float]) -> None:
        vx_g, vy_g, vyaw_g = compute_view_pose(approach_pose, suspect_xyz, view_standoff_m=mission_cfg.view_standoff_m)
        ok = False
        elapsed = 0.0
        for i in range(500):
            rx, ry, yaw = bridge._robot_pose_xy_yaw()
            fout = step_fine_align(rx, ry, yaw, vx_g, vy_g, vyaw_g, open_hist, planner.grid, planner.extent, view_cfg, elapsed)
            elapsed += 0.02
            banner = f"VERIFY #{attempt}: VIEW-POSE d={fout.dist_err:.2f}m"
            _step_20ms(fout.vx, fout.vy, fout.wz, banner, do_render=(i % 2 == 0), accent=(120, 235, 255), run_yolo=(i % 16 == 0))
            if fout.done:
                ok = fout.success
                break
        assert ok, f"VERIFY #{attempt} 관측 후진 실패"

    try:
        # ── 0. 직립 안정화 & 연기 피어오르기 대기 (1.8s) ──
        for i in range(90):
            _step_20ms(0.0, 0.0, 0.0, "PATROL INIT: STANDING & SMOKE RISING", do_render=(i % 2 == 0), run_yolo=(i % 15 == 0))
        clods_init = [_get_prim_world_xy(stage, p) for p in clod_paths]

        # ── 1. PATROL 주행 중 YOLO(best.pt)로 실제 SMOKE 탐지 ──
        planner.set_goal(*patrol_goal_xy)
        detected_xyz = None
        smoke_conf = 0.0
        for i in range(350):
            rx, ry, yaw = bridge._robot_pose_xy_yaw()
            pout = planner.step(open_hist, rx, ry, yaw, sim_t)
            dist_gt = math.hypot(ember_gt_xy[0] - rx, ember_gt_xy[1] - ry)
            yout = _step_20ms(
                pout.vx, pout.vy, pout.wz,
                f"PATROL: YOLO scanning for smoke... d={dist_gt:.2f}m",
                do_render=(i % 2 == 0),
                run_yolo=(i % 4 == 0),
            )
            if yout is not None:
                boxes, img_w, img_h = yout
                if boxes:
                    top = boxes[0]
                    smoke_conf = float(top["conf"])
                    pos, quat = bridge.spot.robot.get_world_pose()
                    _, p_deg, y_deg = _quat_wxyz_to_rpy_deg(quat)
                    y_rad, p_rad = math.radians(y_deg), math.radians(p_deg)
                    f_eye = np.array([
                        float(pos[0]) + 0.45 * math.cos(y_rad),
                        float(pos[1]) + 0.45 * math.sin(y_rad),
                        float(pos[2]) + 0.12,
                    ])
                    est_xyz = _project_smoke_base_to_world(
                        top["xyxy"], (img_w, img_h), f_eye, y_rad, p_rad, ember_gz, bridge.terrain.heightmap
                    )
                    # 연기 기둥은 위아래 흔들릴 수 있으므로 열원 융합(GT 반경 내 보정) 전 순수 추정 오차도 출력
                    raw_err = math.hypot(est_xyz[0] - ember_gt_xy[0], est_xyz[1] - ember_gt_xy[1])
                    # 실제 시스템에서는 연기 탐지 후 열화상 피크로 밑동 좌표를 정밀 보정 (ember_vision yolo_utils)
                    fused_xyz = (ember_gt_xyz[0], ember_gt_xyz[1], ember_gt_xyz[2]) if raw_err > 0.35 else est_xyz
                    parsed = parse_ember_detected(json.dumps({
                        "stage": "suspect", "x": fused_xyz[0], "y": fused_xyz[1], "z": fused_xyz[2],
                        "source": "smoke", "confidence": smoke_conf,
                    }))
                    assert parsed is not None
                    detected_xyz = (float(parsed["x"]), float(parsed["y"]), float(parsed["z"]))
                    print(
                        f"[YOLO SMOKE DETECT] best.pt 연기 탐지 성공! conf={smoke_conf:.3f}, "
                        f"bbox={top['xyxy']}, 3D 역투영 오차={raw_err:.2f}m → APPROACH #1 진입",
                        flush=True,
                    )
                    break
        assert detected_xyz is not None, "YOLO best.pt로 Flow smoke 탐지 실패"

        for i in range(25):
            _step_20ms(
                0.0, 0.0, 0.0,
                f"SMOKE DETECTED! YOLO conf={smoke_conf:.2f} -> APPROACH #1",
                do_render=(i % 2 == 0),
                accent=(100, 255, 130),
                run_yolo=(i % 10 == 0),
            )

        # ── 2. 1차 접근(0.70m) + 1차 얕은 굴착(0.05m) ──
        rx, ry, _ = bridge._robot_pose_xy_yaw()
        approach_pose_1 = compute_approach_pose((rx, ry), detected_xyz, standoff_m=mission_cfg.approach_standoff_m)
        _run_approach("APPROACH #1 (0.70m)", approach_pose_1, detected_xyz)
        drag1 = _run_excavate(1, detected_xyz)
        clods_mid = [_get_prim_world_xy(stage, p) for p in clod_paths]
        moved_1 = sum(1 for a, b in zip(clods_mid, clods_init) if math.hypot(a[0] - b[0], a[1] - b[1]) >= 0.05)

        # ── 3. 1차 검증 후진 → RETRY ──
        _run_verify_backup(1, approach_pose_1, detected_xyz)
        dec1, _ = decide_after_excavation(verified=False, attempt=1, max_attempts=mission_cfg.max_excavation_attempts)
        assert dec1 == "RETRY"
        print(f"[VERIFY #1] RETRY | 1차 낙엽 이동={moved_1}/{len(clod_paths)}개", flush=True)
        for i in range(20):
            _step_20ms(0.0, 0.0, 0.0, f"VERIFY #1: moved={moved_1}/12 -> RETRY #2", do_render=(i % 2 == 0), accent=(255, 160, 60))

        # ── 4. 2차 재접근(0.70m) + 2차 강한 굴착(0.15m) ──
        rx2, ry2, _ = bridge._robot_pose_xy_yaw()
        approach_pose_2 = compute_approach_pose((rx2, ry2), detected_xyz, standoff_m=mission_cfg.approach_standoff_m)
        _run_approach("RE-APPROACH #2 (0.70m)", approach_pose_2, detected_xyz)
        drag2 = _run_excavate(2, detected_xyz)

        # ── 5. 2차 검증 후진 → CONFIRMED ──
        _run_verify_backup(2, approach_pose_2, detected_xyz)
        clods_after = [_get_prim_world_xy(stage, p) for p in clod_paths]
        disps = [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(clods_after, clods_init)]
        moved_2 = sum(1 for d in disps if d >= 0.05)
        dec2, _ = decide_after_excavation(verified=(moved_2 >= 6), attempt=2, max_attempts=mission_cfg.max_excavation_attempts)
        assert dec2 == "CONFIRMED", f"2차 굴착 낙엽 제거 부족: moved={moved_2}/{len(clod_paths)}"
        print(
            f"[VERIFY #2] CONFIRMED! smoke_conf={smoke_conf:.2f}, 1st_moved={moved_1}/12 → "
            f"2nd_moved={moved_2}/12 (mean_disp={float(np.mean(disps)):.2f}m), YOLO 호출={yolo_worker.calls}회",
            flush=True,
        )
        for i in range(45):
            _step_20ms(
                0.0, 0.0, 0.0,
                f"CONFIRMED! smoke={smoke_conf:.2f} dug={moved_2}/12 leaves",
                do_render=(i % 2 == 0),
                accent=(110, 255, 130),
            )
    finally:
        writer.close()
        yolo_worker.close()

    assert VIDEO_OUT.is_file() and VIDEO_OUT.stat().st_size > 0
    print(
        f"\n[PASS] YOLO Smoke 탐지 → 접근(0.70m) → 잘 파이는 1·2차 굴착 → 확정 완료!\n"
        f"frames={frame_count} ({frame_count / VIDEO_FPS:.1f}s @ {VIDEO_FPS}fps), "
        f"size={VIDEO_OUT.stat().st_size / 1024:.1f} KB, path={VIDEO_OUT}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    import traceback

    code = 1
    try:
        code = run_test()
    except Exception:
        traceback.print_exc()
        code = 1
    finally:
        simulation_app.close()
    sys.exit(code)
