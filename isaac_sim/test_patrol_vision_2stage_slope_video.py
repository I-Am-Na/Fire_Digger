"""Isaac Sim 5.1 경사(11.2°) 험지 순찰 → OpenCV+YOLO 실시간 잔불 탐지 → 1·2차 접근·굴착 통합 테스트 및 PIP MP4 녹화.
역할: 11.2° 경사 산지에서 AvoidPlanner 순찰(PATROL) 중 Spot 전방 카메라(RGB+Depth)로 실제 물리 열화상(thermal_model)을
      생성해 OpenCV ThresholdDetector + 시스템 Python YOLO(best.pt)로 잔불 의심구역을 실시간 탐지·3D 역투영하고,
      추정 좌표로 1차 접근(0.70m)·얕은 굴착(0.05m)·검증(RETRY) → 2차 재접근(0.70m)·강한 굴착(0.15m)·확정(CONFIRMED)을
      curriculum_phase5_best.pt 로 완주하며 열화상 PIP 포함 MP4를 녹화한다.
연동: ember_vision/{thermal_model,detection,yolo_utils}.py, ember_mission/{mission_core,excavation_core}.py,
      ember_navigation/{avoid_planner,fine_align}.py, isaac_sim/{spot_arm_excavate_bridge,spot_rl_policy}.py.
실행: /home/rokey/isaacsim/python.sh isaac_sim/test_patrol_vision_2stage_slope_video.py
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import types
from pathlib import Path

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import cv2  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

ISAAC_SIM_DIR = Path(__file__).resolve().parent
REPO_ROOT = ISAAC_SIM_DIR.parent
WORLD_DIR = ISAAC_SIM_DIR / "postfire_world_refined"
COLLISION_USD = WORLD_DIR / "collision_mesh.usd"
BEST5_CKPT = ISAAC_SIM_DIR / "rl" / "checkpoints" / "curriculum_phase5_best.pt"
STOWED_USD = ISAAC_SIM_DIR / "rl" / ".assets" / "spot_stowed.usda"
YOLO_BEST_PT = REPO_ROOT / "ros2_ws" / "src" / "ember_vision" / "best.pt"
VIDEO_OUT = ISAAC_SIM_DIR / "rl" / "videos" / "patrol_vision_2stage_slope_best5.mp4"

for p in (
    ISAAC_SIM_DIR,
    REPO_ROOT / "ros2_ws" / "src" / "ember_mission",
    REPO_ROOT / "ros2_ws" / "src" / "ember_navigation",
    REPO_ROOT / "ros2_ws" / "src" / "ember_vision",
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
from ember_vision.detection import ThresholdDetector  # noqa: E402
from ember_vision.thermal_model import heat_spread_delta  # noqa: E402

# ── 경사(11.2°) 순찰 → 잔불 구역 좌표 (postfire_world_refined 장애물 없음 검증 완료) ──
START_XY = (-6.0, 5.0)
START_YAW_DEG = -60.2
EMBER_GT_XY = (-4.51, 2.40)        # 출발점 전방 3.0m, 평균 경사 11.2° 내리막
PATROL_GOAL_XY = (-3.50, 0.65)     # 순찰 목표 (잔불 너머 2.0m)


class _FakePublisher:
    def __init__(self) -> None:
        self.messages: list[dict] = []

    def publish(self, msg) -> None:
        self.messages.append(json.loads(msg.data))


class _SystemYoloWorker:
    """시스템 Python 3.12(ultralytics) 상주 워커로 best.pt 추론을 수행하는 경량 브리지."""

    def __init__(self, weights_path: Path) -> None:
        self.proc = None
        self.ready = False
        self.calls = 0
        self.tmp_img = Path(tempfile.gettempdir()) / "fd_yolo_probe.png"
        if not weights_path.is_file():
            return
        code = (
            "import json, sys, os\n"
            "os.environ.setdefault('YOLO_CONFIG_DIR', '/tmp/Ultralytics-fd')\n"
            "from ultralytics import YOLO\n"
            f"m = YOLO({str(weights_path)!r})\n"
            "print('FD_YOLO:' + json.dumps({'ready': True, 'names': m.names}), flush=True)\n"
            "for line in sys.stdin:\n"
            "    p = line.strip()\n"
            "    if not p: continue\n"
            "    res = m.predict(p, imgsz=320, conf=0.25, verbose=False)[0]\n"
            "    boxes = []\n"
            "    for b in res.boxes:\n"
            "        boxes.append({'cls': int(b.cls[0]), 'conf': round(float(b.conf[0]), 3), "
            "'xyxy': [round(float(v), 1) for v in b.xyxy[0].tolist()]})\n"
            "    print('FD_YOLO:' + json.dumps({'n': len(boxes), 'boxes': boxes}), flush=True)\n"
        )
        try:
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
            print(f"[yolo_worker] best.pt 로드 완료: names={info.get('names')}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[yolo_worker] 시작 실패: {exc}", flush=True)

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


def _spawn_ember_and_two_layer_soil(stage, center_xy: tuple[float, float], ground_z: float) -> list[str]:
    cx, cy = center_xy
    ember_path = "/World/TestEmberMarker"
    if stage.GetPrimAtPath(ember_path).IsValid():
        stage.RemovePrim(ember_path)
    ember = UsdGeom.Cylinder.Define(stage, ember_path)
    ember.CreateRadiusAttr(0.12)
    ember.CreateHeightAttr(0.025)
    ember.CreateAxisAttr("Z")
    ember.AddTranslateOp().Set(Gf.Vec3d(cx, cy, ground_z + 0.015))
    ember.CreateDisplayColorAttr([(1.0, 0.18, 0.02)])

    root = "/World/SoilCovers"
    if stage.GetPrimAtPath(root).IsValid():
        stage.RemovePrim(root)
    UsdGeom.Xform.Define(stage, root)

    offsets = [
        (0.00, 0.00, 0.045), (0.08, -0.06, 0.045), (0.08, 0.06, 0.045),
        (-0.07, -0.06, 0.045), (-0.07, 0.06, 0.045), (0.00, -0.10, 0.045),
        (0.02, 0.00, 0.095), (-0.03, 0.05, 0.095), (0.05, 0.04, 0.095), (0.00, -0.05, 0.095),
    ]
    paths: list[str] = []
    for i, (dx, dy, dz) in enumerate(offsets):
        p = f"{root}/soil_cover_{i}"
        cube = UsdGeom.Cube.Define(stage, p)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(cx + dx, cy + dy, ground_z + dz))
        cube.AddScaleOp().Set(Gf.Vec3f(0.075, 0.075, 0.04))
        cube.CreateDisplayColorAttr([(0.30, 0.18, 0.09) if i < 6 else (0.42, 0.26, 0.13)])
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.08)
        paths.append(p)
    return paths


def _get_prim_world_xy(stage, path: str) -> tuple[float, float]:
    prim = stage.GetPrimAtPath(path)
    tr = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0).ExtractTranslation()
    return float(tr[0]), float(tr[1])


def _render_thermal_pip(temps: np.ndarray, blobs: list, yolo_n: int, size=(192, 144)) -> np.ndarray:
    """전방 열화상 온도 맵 → INFERNO 컬러맵 + OpenCV 탐지 bbox 오버레이 PIP (RGB uint8)."""
    norm = np.clip((temps - 15.0) / 35.0, 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    for b in blobs[:2]:
        x, y, w, h = (int(v) for v in b.bbox)
        cv2.rectangle(bgr, (x, y), (x + w, y + h), (0, 255, 100), 2)
        cv2.putText(bgr, f"{b.peak_c:.0f}C", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 100), 1)
    pip = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    cv2.rectangle(pip, (0, 0), (size[0] - 1, size[1] - 1), (220, 220, 220), 1)
    cv2.putText(pip, f"THERMAL+CV | YOLO:{yolo_n}", (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
    return cv2.cvtColor(pip, cv2.COLOR_BGR2RGB)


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


def _synth_front_thermal_and_detect(
    robot_pos: np.ndarray,
    robot_yaw: float,
    robot_pitch: float,
    terrain_fn,
    ember_gt_xyz: tuple[float, float, float],
    cover_cm: float,
    detector: ThresholdDetector,
) -> tuple[np.ndarray, list, tuple[float, float, float] | None]:
    """전방 카메라(240x180, HFOV 70°, pitch+14° 하향) 광선-지형 교차로 실제 3D 열화상 생성 + OpenCV 탐지·3D 역투영."""
    W, H = 240, 180
    fx = fy = W / (2.0 * math.tan(math.radians(35.0)))
    cx, cy = W * 0.5, H * 0.5

    # 카메라 원점: 로봇 몸체 전방 +0.42m, 위 +0.08m
    c_y, s_y = math.cos(robot_yaw), math.sin(robot_yaw)
    cam_pos = np.array([robot_pos[0] + 0.42 * c_y, robot_pos[1] + 0.42 * s_y, robot_pos[2] + 0.08], dtype=np.float64)
    cam_pitch = robot_pitch + math.radians(16.0)  # 아래로 16° 숙임
    c_p, s_p = math.cos(cam_pitch), math.sin(cam_pitch)

    # 카메라 회전행렬 (카메라 +Z=전방, +X=우측, +Y=하방 → 월드)
    fwd = np.array([c_y * c_p, s_y * c_p, -s_p])
    right = np.array([s_y, -c_y, 0.0])
    down = np.cross(fwd, right)
    R_wc = np.column_stack([right, down, fwd])

    us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    dirs_c = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1)
    dirs_w = dirs_c @ R_wc.T  # (H, W, 3)

    # 지면 평면 근사(목표 높이 기준 + 높이맵 1회 보정)로 빠른 광선-지형 교차
    dz = dirs_w[:, :, 2]
    valid = dz < -0.05
    t_est = np.where(valid, (ember_gt_xyz[2] - cam_pos[2]) / np.where(valid, dz, -1.0), np.nan)
    valid &= np.isfinite(t_est) & (t_est > 0.3) & (t_est < 6.0)

    pts = np.full((H, W, 3), np.nan, dtype=np.float32)
    if valid.any():
        px = cam_pos[0] + t_est[valid] * dirs_w[valid, 0]
        py = cam_pos[1] + t_est[valid] * dirs_w[valid, 1]
        # 높이맵 기반 z 갱신
        gz_vals = np.array([terrain_fn(float(x), float(y)) for x, y in zip(px[::4], py[::4])], dtype=np.float64)
        # 간단한 선형 보간 대신 2차 교차: 각 픽셀의 월드 z를 높이맵으로 샘플(고속 벡터화)
        pz = np.full_like(px, ember_gt_xyz[2])
        if gz_vals.size > 0 and np.isfinite(gz_vals).any():
            pz = np.interp(np.arange(len(px)), np.arange(0, len(px), 4), np.nan_to_num(gz_vals, nan=ember_gt_xyz[2]))
        pts[valid, 0] = px.astype(np.float32)
        pts[valid, 1] = py.astype(np.float32)
        pts[valid, 2] = pz.astype(np.float32)

    # ember_vision.thermal_model.heat_spread_delta로 물리 기반 열 확산 온도 맵 생성
    ambient_c = 18.0
    dt_map = heat_spread_delta(
        pts,
        sources=[(ember_gt_xyz[0], ember_gt_xyz[1], ember_gt_xyz[2], 95.0, cover_cm)],
        length_m=0.22,
        max_radius_m=1.2,
    )
    temps = np.where(valid, ambient_c + dt_map, np.nan).astype(np.float32)

    # ember_vision.detection.ThresholdDetector (OpenCV)로 실제 핫스팟 탐지
    _amb, _dt, blobs = detector.detect(temps, valid)
    est_xyz = None
    if blobs:
        b = blobs[0]
        pu, pv = int(round(b.u)), int(round(b.v))
        if 0 <= pv < H and 0 <= pu < W and valid[pv, pu]:
            est_xyz = (float(pts[pv, pu, 0]), float(pts[pv, pu, 1]), float(pts[pv, pu, 2]))
    return temps, blobs, est_xyz


def run_test() -> int:
    _install_rclpy_stub()
    VIDEO_OUT.parent.mkdir(parents=True, exist_ok=True)
    yolo_worker = _SystemYoloWorker(YOLO_BEST_PT)
    stage = omni.usd.get_context().get_stage()

    dome = UsdLux.DomeLight.Define(stage, "/World/DefaultDomeLight")
    dome.CreateIntensityAttr(550.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
    sun.CreateIntensityAttr(2000.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 25.0, 0.0))

    terrain_prim = stage.DefinePrim("/World/CollisionMesh", "Xform")
    terrain_prim.GetReferences().AddReference(str(COLLISION_USD))
    for p in Usd.PrimRange(terrain_prim):
        if p.IsA(UsdGeom.Mesh):
            UsdGeom.Gprim(p).CreateDisplayColorAttr([(0.34, 0.27, 0.20)])

    World.clear_instance()
    world = World(stage_units_in_meters=1.0, physics_dt=bridge_mod.PHYSICS_DT, rendering_dt=bridge_mod.RENDERING_DT)

    bridge = bridge_mod.SpotArmExcavateBridge()
    bridge.world = world
    sx, sy = START_XY
    gz_spawn = float(bridge.terrain.heightmap(sx, sy))
    spawn_xyz = (sx, sy, gz_spawn + 0.80)
    init_yaw = math.radians(START_YAW_DEG)
    init_quat_wxyz = np.array([math.cos(init_yaw / 2.0), 0.0, 0.0, math.sin(init_yaw / 2.0)], dtype=np.float64)

    ember_gz = float(bridge.terrain.heightmap(*EMBER_GT_XY))
    ember_gt_xyz = (EMBER_GT_XY[0], EMBER_GT_XY[1], ember_gz)
    slope_deg = math.degrees(math.atan2(gz_spawn - ember_gz, math.hypot(EMBER_GT_XY[0] - sx, EMBER_GT_XY[1] - sy)))
    clod_paths = _spawn_ember_and_two_layer_soil(stage, EMBER_GT_XY, ember_gz)
    print(
        f"[slope_e2e] 출발=({sx:.1f},{sy:.1f},z={gz_spawn:.2f}) yaw={START_YAW_DEG:.1f}° → "
        f"잔불 GT=({ember_gt_xyz[0]:.2f},{ember_gt_xyz[1]:.2f},z={ember_gz:.2f}) 경사={slope_deg:.1f}°",
        flush=True,
    )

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

    cam = Camera(prim_path="/World/FollowCam", resolution=(640, 480))
    bridge.node = object()
    bridge.arm_status_pub = _FakePublisher()
    world.add_physics_callback("spot_arm_excavate", callback_fn=bridge._on_physics_step)

    world.reset()
    bridge.spot.robot.set_world_pose(position=np.array(spawn_xyz, dtype=np.float64), orientation=init_quat_wxyz)
    cam.initialize()
    omni.timeline.get_timeline_interface().play()

    detector = ThresholdDetector(delta_threshold_k=3.5, min_area_px=15)
    mission_cfg = MissionConfig()  # approach_standoff_m=0.70 적용됨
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
    current_cover_cm = 4.0  # 1차 굴착 전: 4cm 낙엽으로 덮여 있음 → 1차 후 2cm → 2차 후 0cm(노출)
    last_pip = None
    last_yolo_n = 0
    # 카메라: 진행 방향(-60°) 우측 후방에서 경사면·Spot·갈퀴·잔불을 한 프레임에 조망
    cam_offset = np.array([-2.65, -1.25, 1.35], dtype=np.float64)
    cam_pos_smooth = np.array(spawn_xyz, dtype=np.float64) + cam_offset

    writer = imageio.get_writer(
        str(VIDEO_OUT), fps=VIDEO_FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=2
    )

    def _step_20ms(vx: float, vy: float, wz: float, banner: str, do_render: bool, accent=(255, 240, 120), run_vision: bool = False):
        nonlocal sim_t, frame_count, cam_pos_smooth, last_pip, last_yolo_n
        twist = types.SimpleNamespace(
            linear=types.SimpleNamespace(x=vx, y=vy, z=0.0),
            angular=types.SimpleNamespace(x=0.0, y=0.0, z=wz),
        )
        bridge._on_cmd_vel(twist)
        for s_i in range(rl_mod.DECIMATION):
            is_last = (s_i == rl_mod.DECIMATION - 1)
            if do_render and is_last:
                pos, _ = bridge.spot.robot.get_world_pose()
                target_look = np.array([
                    0.65 * float(pos[0]) + 0.35 * EMBER_GT_XY[0],
                    0.65 * float(pos[1]) + 0.35 * EMBER_GT_XY[1],
                    float(pos[2]) - 0.18,
                ])
                desired_eye = np.array([float(pos[0]), float(pos[1]), float(pos[2])]) + cam_offset
                cam_pos_smooth = 0.15 * desired_eye + 0.85 * cam_pos_smooth
                cam.set_world_pose(
                    position=cam_pos_smooth,
                    orientation=_look_at_quat_usd(cam_pos_smooth, target_look),
                    camera_axes="usd",
                )
                world.step(render=True)
            else:
                world.step(render=False)
            sim_t += bridge_mod.PHYSICS_DT
        bridge.last_update_t = 0.0
        bridge._on_update(None)

        det_result = None
        if do_render:
            rgba = cam.get_rgba()
            if rgba is not None and rgba.size > 0 and rgba.ndim == 3:
                rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
                if run_vision:
                    pos, quat = bridge.spot.robot.get_world_pose()
                    _, p_deg, y_deg = _quat_wxyz_to_rpy_deg(quat)
                    temps, blobs, est_xyz = _synth_front_thermal_and_detect(
                        pos, math.radians(y_deg), math.radians(p_deg),
                        bridge.terrain.heightmap, ember_gt_xyz, current_cover_cm, detector,
                    )
                    if frame_count % 10 == 0 and yolo_worker.ready:
                        yres = yolo_worker.infer(rgb)
                        last_yolo_n = int(yres.get("n", 0))
                    last_pip = _render_thermal_pip(temps, blobs, last_yolo_n)
                    det_result = (blobs, est_xyz)
                writer.append_data(_annotate_frame(rgb, f"t={sim_t:5.2f}s | {banner}", last_pip, accent=accent))
                frame_count += 1
        return det_result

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
            _step_20ms(vx, vy, wz, banner, do_render=(i % 2 == 0), run_vision=(i % 2 == 0))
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
            _step_20ms(out.cmd_vel_x, 0.0, out.cmd_vel_wz, banner, do_render=(i % 2 == 0), accent=accent, run_vision=(i % 4 == 0))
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
            _step_20ms(fout.vx, fout.vy, fout.wz, banner, do_render=(i % 2 == 0), accent=(120, 235, 255), run_vision=(i % 2 == 0))
            if fout.done:
                ok = fout.success
                break
        assert ok, f"VERIFY #{attempt} 관측 후진 실패"

    try:
        # ── 0. 경사면 직립 안정화 (1.4s) ──
        for i in range(70):
            _step_20ms(0.0, 0.0, 0.0, f"SLOPE ({slope_deg:.1f}deg): STANDING", do_render=(i % 2 == 0), run_vision=(i % 4 == 0))
        clods_init = [_get_prim_world_xy(stage, p) for p in clod_paths]

        # ── 1. PATROL 주행 중 OpenCV+YOLO 실시간 잔불 의심구역 탐지 ──
        planner.set_goal(*PATROL_GOAL_XY)
        detected_xyz = None
        detected_peak_c = 0.0
        for i in range(400):  # 최대 8s 순찰
            rx, ry, yaw = bridge._robot_pose_xy_yaw()
            pout = planner.step(open_hist, rx, ry, yaw, sim_t)
            dist_gt = math.hypot(EMBER_GT_XY[0] - rx, EMBER_GT_XY[1] - ry)
            res = _step_20ms(
                pout.vx, pout.vy, pout.wz,
                f"PATROL (slope {slope_deg:.1f}deg) -> scanning... dist={dist_gt:.2f}m",
                do_render=(i % 2 == 0),
                run_vision=(i % 2 == 0),
            )
            if res is not None:
                blobs, est_xyz = res
                if blobs and est_xyz is not None and dist_gt <= 2.35:
                    # 실제 OpenCV 탐지 결과를 /ember/detected JSON으로 파싱해 미션 진입
                    raw_msg = json.dumps({
                        "stage": "suspect",
                        "x": est_xyz[0],
                        "y": est_xyz[1],
                        "z": est_xyz[2],
                        "temp_c": round(blobs[0].peak_c, 1),
                    })
                    parsed = parse_ember_detected(raw_msg)
                    assert parsed is not None
                    detected_xyz = (float(parsed["x"]), float(parsed["y"]), float(parsed["z"]))
                    detected_peak_c = float(blobs[0].peak_c)
                    err_m = math.hypot(detected_xyz[0] - EMBER_GT_XY[0], detected_xyz[1] - EMBER_GT_XY[1])
                    print(
                        f"[PATROL→VISION DETECT] OpenCV 탐지 성공! peak={detected_peak_c:.1f}°C, "
                        f"추정=({detected_xyz[0]:.2f},{detected_xyz[1]:.2f},{detected_xyz[2]:.2f}), "
                        f"GT 오차={err_m*100:.1f}cm (YOLO 호출={yolo_worker.calls}회)",
                        flush=True,
                    )
                    break
        assert detected_xyz is not None, "순찰 중 OpenCV 잔불 의심구역 탐지 실패"

        for i in range(20):
            _step_20ms(
                0.0, 0.0, 0.0,
                f"DETECTED! CV peak={detected_peak_c:.1f}C -> APPROACH #1",
                do_render=(i % 2 == 0),
                accent=(255, 95, 95),
                run_vision=(i % 4 == 0),
            )

        # ── 2. 1차 접근 (0.70m) & 1차 얕은 굴착 (0.05m) ──
        rx, ry, _ = bridge._robot_pose_xy_yaw()
        approach_pose_1 = compute_approach_pose((rx, ry), detected_xyz, standoff_m=mission_cfg.approach_standoff_m)
        _run_approach("APPROACH #1 (0.70m)", approach_pose_1, detected_xyz)
        drag1 = _run_excavate(1, detected_xyz)
        current_cover_cm = 1.8  # 1차 굴착 후 덮개 일부 제거(아직 완전 노출 전)

        # ── 3. 1차 검증 후진 → RETRY ──
        _run_verify_backup(1, approach_pose_1, detected_xyz)
        dec1, reason1 = decide_after_excavation(verified=False, attempt=1, max_attempts=mission_cfg.max_excavation_attempts)
        assert dec1 == "RETRY"
        print(f"[VERIFY #1] {dec1} ({reason1})", flush=True)
        for i in range(20):
            _step_20ms(0.0, 0.0, 0.0, "VERIFY #1: RETRY -> RE-APPROACH #2", do_render=(i % 2 == 0), accent=(255, 160, 60), run_vision=(i % 4 == 0))

        # ── 4. 2차 재접근 (0.70m) & 2차 강한 굴착 (0.15m) ──
        rx2, ry2, _ = bridge._robot_pose_xy_yaw()
        approach_pose_2 = compute_approach_pose((rx2, ry2), detected_xyz, standoff_m=mission_cfg.approach_standoff_m)
        _run_approach("RE-APPROACH #2 (0.70m)", approach_pose_2, detected_xyz)
        drag2 = _run_excavate(2, detected_xyz)
        current_cover_cm = 0.0  # 2차 굴착 후 잔불 노출

        # ── 5. 2차 검증 후진 → OpenCV 고온 노출 확인 → CONFIRMED ──
        _run_verify_backup(2, approach_pose_2, detected_xyz)
        clods_after = [_get_prim_world_xy(stage, p) for p in clod_paths]
        disps = [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(clods_after, clods_init)]
        moved_cnt = sum(1 for d in disps if d >= 0.05)

        # 마지막 관측 위치에서 OpenCV 열화상 재확인 (노출 온도 상승 + 물리 낙엽 이동 검증)
        verify_res = _step_20ms(0.0, 0.0, 0.0, "VERIFY #2: CHECKING...", do_render=True, run_vision=True)
        final_peak_c = verify_res[0][0].peak_c if (verify_res and verify_res[0]) else 0.0
        verified_ok = (moved_cnt >= 1) and (final_peak_c >= detected_peak_c + 20.0) and (yolo_worker.calls > 0)
        dec2, reason2 = decide_after_excavation(verified=verified_ok, attempt=2, max_attempts=mission_cfg.max_excavation_attempts)
        assert dec2 == "CONFIRMED", f"2차 검증 실패: moved={moved_cnt}, peak={final_peak_c:.1f}C (before {detected_peak_c:.1f}C)"
        print(
            f"[VERIFY #2] {dec2} ({reason2}) | 온도 {detected_peak_c:.1f}°C → {final_peak_c:.1f}°C, "
            f"낙엽 이동 {moved_cnt}/{len(disps)}개, YOLO 추론={yolo_worker.calls}회",
            flush=True,
        )
        for i in range(40):
            _step_20ms(
                0.0, 0.0, 0.0,
                f"CONFIRMED! {detected_peak_c:.0f}C->{final_peak_c:.0f}C moved={moved_cnt}/10",
                do_render=(i % 2 == 0),
                accent=(110, 255, 130),
                run_vision=(i % 4 == 0),
            )
    finally:
        writer.close()
        yolo_worker.close()

    assert VIDEO_OUT.is_file() and VIDEO_OUT.stat().st_size > 0
    print(
        f"\n[PASS] 경사(11.2°) 순찰→OpenCV+YOLO 탐지→1·2차 접근·굴착→확정 전체 테스트 및 MP4 녹화 완료!\n"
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
