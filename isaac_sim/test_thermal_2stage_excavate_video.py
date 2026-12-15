"""Isaac Sim 5.1 열 탐지 → 1차 접근·굴착·검증(RETRY) → 2차 재접근·강한 굴착·확정(CONFIRMED) 통합 테스트 및 MP4 녹화.
역할: parse_ember_detected(suspect) 수신부터 compute_approach_pose + AvoidPlanner + step_fine_align,
      ExcavationFSM(1차 0.05m 얕은 쓸기 / 2차 0.15m 강한 파기), compute_view_pose, decide_after_excavation까지
      전체 2차 굴착 재시도 파이프라인을 curriculum_phase5_best.pt 실물리로 검증하고 MP4로 녹화한다.
연동: ember_mission/{mission_core,excavation_core}.py, ember_navigation/{avoid_planner,fine_align}.py,
      isaac_sim/{spot_arm_excavate_bridge,spot_rl_policy}.py.
실행: /home/rokey/isaacsim/python.sh isaac_sim/test_thermal_2stage_excavate_video.py
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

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
VIDEO_OUT = ISAAC_SIM_DIR / "rl" / "videos" / "thermal_2stage_excavate_standoff070_best5.mp4"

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
    """하부 붉은 잔불 마커 + 2층 구조 물리 낙엽/토양 덩어리(10개) 배치."""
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
        # 1층(하부 6개)
        (0.00, 0.00, 0.045),
        (0.08, -0.06, 0.045),
        (0.08, 0.06, 0.045),
        (-0.07, -0.06, 0.045),
        (-0.07, 0.06, 0.045),
        (0.00, -0.10, 0.045),
        # 2층(상부 4개 — 1차 얕은 쓸기 후 2차 강한 파기로 완전 제거 확인용)
        (0.02, 0.00, 0.095),
        (-0.03, 0.05, 0.095),
        (0.05, 0.04, 0.095),
        (0.00, -0.05, 0.095),
    ]
    paths: list[str] = []
    for i, (dx, dy, dz) in enumerate(offsets):
        p = f"{root}/soil_cover_{i}"
        cube = UsdGeom.Cube.Define(stage, p)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(cx + dx, cy + dy, ground_z + dz))
        cube.AddScaleOp().Set(Gf.Vec3f(0.075, 0.075, 0.04))
        color = (0.30, 0.18, 0.09) if i < 6 else (0.42, 0.26, 0.13)
        cube.CreateDisplayColorAttr([color])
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


def _annotate_frame(frame: np.ndarray, text: str, accent=(255, 240, 120)) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return frame
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, 632, 34], fill=(15, 18, 24))
    draw.text((16, 15), text, fill=accent)
    return np.asarray(img)


def run_test() -> int:
    _install_rclpy_stub()
    VIDEO_OUT.parent.mkdir(parents=True, exist_ok=True)
    stage = omni.usd.get_context().get_stage()

    # 조명 및 실제 산지 충돌 메시 로드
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
    sx, sy, _ = bridge.terrain.spawn_xyz()
    gz_spawn = bridge.terrain.heightmap(sx, sy)
    assert gz_spawn is not None
    spawn_xyz = (sx, sy, gz_spawn + 0.80)

    # 열원 의심 지점 (전방 +2.10m, 좌측 +0.30m)
    raw_suspect_xy = (sx + 2.10, sy + 0.30)
    raw_suspect_gz = float(bridge.terrain.heightmap(*raw_suspect_xy))
    clod_paths = _spawn_ember_and_two_layer_soil(stage, raw_suspect_xy, raw_suspect_gz)

    # best5 RL 보행기 + Spot Arm 7축 & 4발 갈퀴 부착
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
    cam.initialize()
    omni.timeline.get_timeline_interface().play()

    VIDEO_FPS = 25
    sim_t = 0.0
    frame_count = 0
    cam_pos_smooth = np.array([spawn_xyz[0] - 1.5, spawn_xyz[1] - 2.1, spawn_xyz[2] + 1.05], dtype=np.float64)
    writer = imageio.get_writer(
        str(VIDEO_OUT), fps=VIDEO_FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=2
    )

    def _step_20ms(vx: float, vy: float, wz: float, banner: str, do_render: bool, accent=(255, 240, 120)) -> None:
        nonlocal sim_t, frame_count, cam_pos_smooth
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
                    0.65 * float(pos[0]) + 0.35 * raw_suspect_xy[0],
                    0.65 * float(pos[1]) + 0.35 * raw_suspect_xy[1],
                    float(pos[2]) - 0.18,
                ])
                desired_eye = np.array([float(pos[0]) - 1.30, float(pos[1]) - 2.05, float(pos[2]) + 1.05])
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
        if do_render:
            rgba = cam.get_rgba()
            if rgba is not None and rgba.size > 0 and rgba.ndim == 3:
                rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
                writer.append_data(_annotate_frame(rgb, f"t={sim_t:5.2f}s | {banner}", accent=accent))
                frame_count += 1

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

    mission_cfg = MissionConfig()
    planner_cfg = PlannerConfig(v_max=0.45, goal_tolerance=0.30, k_yaw=1.2)
    planner = AvoidPlanner(planner_cfg)
    open_hist = np.full(planner_cfg.num_bins, 15.0, dtype=np.float64)
    fine_cfg = FineAlignConfig(
        pos_tolerance=0.12,
        yaw_tolerance=math.radians(8.0),
        direct_dock_dist=1.0,
        kx=1.2,
        ky=1.2,
        kw=1.6,
        max_vx=0.30,
        max_vy=0.22,
        max_wz=0.55,
        timeout_sec=15.0,
    )
    view_cfg = FineAlignConfig(
        pos_tolerance=0.12,
        yaw_tolerance=math.radians(8.0),
        kx=1.2,
        ky=1.2,
        kw=1.5,
        max_vx=0.25,
        max_vy=0.18,
        max_wz=0.45,
        timeout_sec=10.0,
    )

    def _run_approach(label: str, goal_pose: tuple[float, float, float]) -> None:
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
                        f"[{label} 완료] ok={ok} ({fout.reason}) dt={sim_t - t0:.2f}s "
                        f"target_dist={math.hypot(raw_suspect_xy[0]-rx, raw_suspect_xy[1]-ry):.2f}m",
                        flush=True,
                    )
                    break
            _step_20ms(vx, vy, wz, banner, do_render=(i % 2 == 0))
        assert ok, f"{label} 실패"

    def _run_excavate(attempt: int, suspect_xyz: tuple[float, float, float]) -> tuple[float, bool]:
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

            banner = f"EXCAVATE #{attempt} ({mode_tag}) [{out.phase}] drag={out.dragged_distance_m:.2f}m Fz={bridge.last_fz:.1f}N"
            accent = (255, 190, 90) if attempt == 1 else (255, 120, 80)
            _step_20ms(out.cmd_vel_x, 0.0, out.cmd_vel_wz, banner, do_render=(i % 2 == 0), accent=accent)
            if out.done:
                done_out = out
                break

        assert done_out is not None and done_out.success, f"EXCAVATE #{attempt} 실패: {done_out}"
        assert exposed, f"EXCAVATE #{attempt} EXPOSE 미발생"
        print(
            f"[EXCAVATE #{attempt} 완료 ({mode_tag})] drag={done_out.dragged_distance_m:.3f}m "
            f"exposed={exposed} arm_state={bridge.arm_state}",
            flush=True,
        )
        return done_out.dragged_distance_m, exposed

    def _run_verify_backup(attempt: int, approach_pose: tuple[float, float, float], suspect_xyz: tuple[float, float, float]) -> None:
        vx_g, vy_g, vyaw_g = compute_view_pose(approach_pose, suspect_xyz, view_standoff_m=mission_cfg.view_standoff_m)
        ok = False
        elapsed = 0.0
        for i in range(500):
            rx, ry, yaw = bridge._robot_pose_xy_yaw()
            fout = step_fine_align(rx, ry, yaw, vx_g, vy_g, vyaw_g, open_hist, planner.grid, planner.extent, view_cfg, elapsed)
            elapsed += 0.02
            banner = f"VERIFY #{attempt}: VIEW-POSE d={fout.dist_err:.2f}m target={math.hypot(suspect_xyz[0]-rx, suspect_xyz[1]-ry):.2f}m"
            _step_20ms(fout.vx, fout.vy, fout.wz, banner, do_render=(i % 2 == 0), accent=(120, 235, 255))
            if fout.done:
                ok = fout.success
                print(
                    f"[VERIFY #{attempt} 관측 위치 완료] ok={ok} target_dist={math.hypot(suspect_xyz[0]-rx, suspect_xyz[1]-ry):.2f}m",
                    flush=True,
                )
                break
        assert ok, f"VERIFY #{attempt} 관측 후진 실패"

    try:
        # ── 0. 직립 안정화 (1.4s) ──
        for i in range(70):
            _step_20ms(0.0, 0.0, 0.0, "PATROL: STANDING (best5 RL)", do_render=(i % 2 == 0))
        clods_init = [_get_prim_world_xy(stage, p) for p in clod_paths]

        # ── 1. 열 탐지 이벤트 수신 (/ember/detected, stage="suspect") ──
        detect_json = json.dumps({
            "stage": "suspect",
            "x": raw_suspect_xy[0],
            "y": raw_suspect_xy[1],
            "z": raw_suspect_gz,
            "confidence": 0.87,
            "temp_c": 148.5,
        })
        detected = parse_ember_detected(detect_json)
        assert detected is not None and detected["stage"] == "suspect"
        suspect_xyz = (float(detected["x"]), float(detected["y"]), float(detected["z"]))
        print(f"[THERMAL DETECT] suspect={suspect_xyz} temp={detected['temp_c']}°C → APPROACH #1 시작", flush=True)
        for i in range(20):  # 0.4s 배너 표시
            _step_20ms(0.0, 0.0, 0.0, f"THERMAL DETECTED! stage=suspect temp={detected['temp_c']}C", do_render=(i % 2 == 0), accent=(255, 95, 95))

        # ── 2. 1차 접근 (APPROACH #1) ──
        rx, ry, _ = bridge._robot_pose_xy_yaw()
        approach_pose_1 = compute_approach_pose((rx, ry), suspect_xyz, standoff_m=mission_cfg.approach_standoff_m)
        _run_approach("APPROACH #1", approach_pose_1)

        # ── 3. 1차 굴착 (EXCAVATE #1 — 얕은 쓸기 0.05m) ──
        drag1, _ = _run_excavate(1, suspect_xyz)
        clods_after_1 = [_get_prim_world_xy(stage, p) for p in clod_paths]
        disp1 = [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(clods_after_1, clods_init)]

        # ── 4. 1차 검증 후진 (VERIFY #1 → 미노출 판정 → RETRY) ──
        _run_verify_backup(1, approach_pose_1, suspect_xyz)
        decision1, reason1 = decide_after_excavation(verified=False, attempt=1, max_attempts=mission_cfg.max_excavation_attempts)
        assert decision1 == "RETRY"
        print(f"[VERIFY #1 판정] {decision1} ({reason1}) | 1차 낙엽 이동 max={max(disp1):.3f}m", flush=True)
        for i in range(25):  # 0.5s RETRY 판정 표시
            _step_20ms(0.0, 0.0, 0.0, "VERIFY #1: NOT EXPOSED -> RETRY (RE-APPROACH #2)", do_render=(i % 2 == 0), accent=(255, 160, 60))

        # ── 5. 2차 굴착을 위한 재접근 (APPROACH #2) ──
        rx2, ry2, _ = bridge._robot_pose_xy_yaw()
        approach_pose_2 = compute_approach_pose((rx2, ry2), suspect_xyz, standoff_m=mission_cfg.approach_standoff_m)
        _run_approach("RE-APPROACH #2", approach_pose_2)

        # ── 6. 2차 굴착 (EXCAVATE #2 — 강한 파기 0.15m) ──
        drag2, _ = _run_excavate(2, suspect_xyz)
        clods_after_2 = [_get_prim_world_xy(stage, p) for p in clod_paths]
        disp2 = [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(clods_after_2, clods_init)]
        moved_cnt = sum(1 for d in disp2 if d >= 0.05)

        # ── 7. 2차 검증 후진 (VERIFY #2 → 노출 확정 → CONFIRMED) ──
        _run_verify_backup(2, approach_pose_2, suspect_xyz)
        verified_2 = max(disp2) >= 0.10
        decision2, reason2 = decide_after_excavation(verified=verified_2, attempt=2, max_attempts=mission_cfg.max_excavation_attempts)
        assert decision2 == "CONFIRMED", f"2차 굴착 후 CONFIRMED 실패: max_disp={max(disp2):.3f}m"
        print(
            f"[VERIFY #2 판정] {decision2} ({reason2}) | 누적 낙엽 이동 max={max(disp2):.3f}m, "
            f"mean={float(np.mean(disp2)):.3f}m, moved(>=5cm)={moved_cnt}/{len(disp2)}",
            flush=True,
        )
        for i in range(40):  # 0.8s 최종 성공 장면 유지
            _step_20ms(
                0.0, 0.0, 0.0,
                f"VERIFY #2: CONFIRMED! 1st={drag1:.2f}m 2nd={drag2:.2f}m max_disp={max(disp2)*100:.1f}cm",
                do_render=(i % 2 == 0),
                accent=(110, 255, 130),
            )
    finally:
        writer.close()

    assert VIDEO_OUT.is_file() and VIDEO_OUT.stat().st_size > 0
    print(
        f"\n[PASS] 열 탐지 → 1차 접근·굴착(RETRY) → 2차 재접근·강한 굴착(CONFIRMED) 통합 테스트 및 MP4 녹화 완료!\n"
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
