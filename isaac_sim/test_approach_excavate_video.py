"""Isaac Sim 5.1 접근(APPROACH) + 굴착(EXCAVATE) + 관측 후진(VERIFY) 통합 실물리 테스트 및 MP4 녹화.
역할: 실제 AvoidPlanner + step_fine_align + compute_approach_pose + ExcavationFSM + SpotArmExcavateBridge +
      curriculum_phase5_best.pt 를 postfire_world_refined/collision_mesh.usd 위에서 폐루프 결합 검증하고,
      추적 카메라로 전체 시퀀스를 MP4 영상(isaac_sim/rl/videos/approach_excavate_best5.mp4)으로 녹화한다.
연동: ember_mission/{mission_core,excavation_core}.py, ember_navigation/{avoid_planner,fine_align}.py,
      isaac_sim/{spot_arm_excavate_bridge,spot_rl_policy}.py.
실행: /home/rokey/isaacsim/python.sh isaac_sim/test_approach_excavate_video.py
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
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

ISAAC_SIM_DIR = Path(__file__).resolve().parent
REPO_ROOT = ISAAC_SIM_DIR.parent
WORLD_DIR = ISAAC_SIM_DIR / "postfire_world_refined"
COLLISION_USD = WORLD_DIR / "collision_mesh.usd"
BEST5_CKPT = ISAAC_SIM_DIR / "rl" / "checkpoints" / "curriculum_phase5_best.pt"
STOWED_USD = ISAAC_SIM_DIR / "rl" / ".assets" / "spot_stowed.usda"
VIDEO_OUT = ISAAC_SIM_DIR / "rl" / "videos" / "approach_excavate_best5.mp4"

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
from ember_mission.mission_core import compute_approach_pose, compute_view_pose  # noqa: E402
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
    """3x3 회전 행렬 → 단위 쿼터니언 (w, x, y, z)."""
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
    """USD 카메라(-Z 전방, +Y 상방, +X 우측)용 Look-At 쿼터니언 (w, x, y, z)."""
    fwd = target - eye
    fwd = fwd / max(1e-6, float(np.linalg.norm(fwd)))
    up_ref = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up_ref)
    if float(np.linalg.norm(right)) < 1e-4:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / float(np.linalg.norm(right))
    up = np.cross(right, fwd)
    # USD camera local axes: X=right, Y=up, Z=-fwd
    R = np.column_stack([right, up, -fwd])
    return _rot_to_quat_wxyz(R)


def _spawn_ember_and_soil_clods(stage, center_xy: tuple[float, float], ground_z: float) -> list[str]:
    """목표 지점에 붉은 잔불 마커(하부)와 물리 낙엽 덩어리(상부 8개) 배치."""
    cx, cy = center_xy

    # 하부 잔불 시각 마커 (낙엽이 긁히면 붉은 잔불이 드러남)
    ember_path = "/World/TestEmberMarker"
    if stage.GetPrimAtPath(ember_path).IsValid():
        stage.RemovePrim(ember_path)
    ember = UsdGeom.Cylinder.Define(stage, ember_path)
    ember.CreateRadiusAttr(0.11)
    ember.CreateHeightAttr(0.025)
    ember.CreateAxisAttr("Z")
    ember.AddTranslateOp().Set(Gf.Vec3d(cx, cy, ground_z + 0.015))
    ember.CreateDisplayColorAttr([(1.0, 0.22, 0.02)])

    # 상부 물리 낙엽/흙 덩어리 (SoilCovers)
    root = "/World/SoilCovers"
    if stage.GetPrimAtPath(root).IsValid():
        stage.RemovePrim(root)
    UsdGeom.Xform.Define(stage, root)

    offsets = [
        (0.00, 0.00, 0.05),
        (0.07, -0.06, 0.05),
        (0.07, 0.06, 0.05),
        (-0.06, -0.06, 0.05),
        (-0.06, 0.06, 0.05),
        (0.00, -0.09, 0.05),
        (0.00, 0.09, 0.05),
        (0.01, 0.00, 0.10),
    ]
    paths: list[str] = []
    for i, (dx, dy, dz) in enumerate(offsets):
        p = f"{root}/soil_cover_{i}"
        cube = UsdGeom.Cube.Define(stage, p)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(cx + dx, cy + dy, ground_z + dz))
        cube.AddScaleOp().Set(Gf.Vec3f(0.08, 0.08, 0.04))
        cube.CreateDisplayColorAttr([(0.32, 0.20, 0.10)])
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


def _annotate_frame(frame: np.ndarray, text: str) -> np.ndarray:
    """PIL이 있으면 좌상단 상태 배너 오버레이를 추가, 없으면 원본 반환."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return frame
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, 560, 34], fill=(15, 18, 24))
    draw.text((16, 15), text, fill=(255, 240, 120))
    return np.asarray(img)


def run_test() -> int:
    _install_rclpy_stub()
    VIDEO_OUT.parent.mkdir(parents=True, exist_ok=True)
    stage = omni.usd.get_context().get_stage()

    # 조명 및 실제 산지 충돌 메시 로드 (지면 색상 적용으로 영상 시인성 확보)
    dome = UsdLux.DomeLight.Define(stage, "/World/DefaultDomeLight")
    dome.CreateIntensityAttr(550.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
    sun.CreateIntensityAttr(2000.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 25.0, 0.0))

    terrain_prim = stage.DefinePrim("/World/CollisionMesh", "Xform")
    terrain_prim.GetReferences().AddReference(str(COLLISION_USD))
    # 충돌 메시가 회색 기본색 대신 산지 토양색으로 보이도록 설정
    from pxr import Usd as _Usd
    for p in _Usd.PrimRange(terrain_prim):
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

    # 의심 잔불 목표: 스폰 지점에서 전방 +2.2m, 좌측 +0.35m (접근 주행 + 방향 정렬이 모두 필요한 위치)
    suspect_xy = (sx + 2.20, sy + 0.35)
    suspect_gz = bridge.terrain.heightmap(*suspect_xy)
    assert suspect_gz is not None
    suspect_xyz = (suspect_xy[0], suspect_xy[1], float(suspect_gz))
    clod_paths = _spawn_ember_and_soil_clods(stage, suspect_xy, float(suspect_gz))
    print(f"[integrated] 스폰={spawn_xyz}, 잔불 목표={suspect_xyz} (거리={math.hypot(2.20, 0.35):.2f}m)", flush=True)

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

    # 추적 녹화 카메라 (640x480, 25 FPS)
    cam = Camera(prim_path="/World/FollowCam", resolution=(640, 480))
    bridge.node = object()
    bridge.arm_status_pub = _FakePublisher()
    world.add_physics_callback("spot_arm_excavate", callback_fn=bridge._on_physics_step)

    world.reset()
    cam.initialize()
    omni.timeline.get_timeline_interface().play()

    # 영상 녹화 설정: 200Hz 물리 8스텝(=0.04s)마다 1프레임 렌더 → 25 FPS 실시간 속도
    VIDEO_FPS = 25
    PHYS_PER_FRAME = 8  # 8 * 0.005s = 0.04s
    sim_t = 0.0
    frame_count = 0
    cam_pos_smooth = np.array([spawn_xyz[0] - 1.6, spawn_xyz[1] - 2.2, spawn_xyz[2] + 1.1], dtype=np.float64)

    writer = imageio.get_writer(
        str(VIDEO_OUT), fps=VIDEO_FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=2
    )

    def _step_20ms(vx: float, vy: float, wz: float, banner: str, do_render: bool) -> None:
        """0.02s (200Hz 물리 4스텝) 진행 + 브리지 업데이트 + 선택적 영상 프레임 캡처."""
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
                    0.7 * float(pos[0]) + 0.3 * suspect_xyz[0],
                    0.7 * float(pos[1]) + 0.3 * suspect_xyz[1],
                    float(pos[2]) - 0.15,
                ])
                desired_eye = np.array([float(pos[0]) - 1.35, float(pos[1]) - 2.05, float(pos[2]) + 1.05])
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
                writer.append_data(_annotate_frame(rgb, f"t={sim_t:5.2f}s | {banner}"))
                frame_count += 1

    try:
        # ── Phase 0: 직립 안정화 (1.6s) ──
        for i in range(80):
            _step_20ms(0.0, 0.0, 0.0, "PHASE 0: STANDING (best5 RL)", do_render=(i % 2 == 0))
        rx, ry, yaw = bridge._robot_pose_xy_yaw()
        clods_before = [_get_prim_world_xy(stage, p) for p in clod_paths]
        print(f"[Phase 0: 직립 완료] pos=({rx:.2f}, {ry:.2f}), yaw={math.degrees(yaw):.1f}°", flush=True)

        # ── Phase 1: APPROACH (compute_approach_pose + AvoidPlanner + step_fine_align) ──
        approach_pose = compute_approach_pose((rx, ry), suspect_xyz, standoff_m=0.80)
        gx, gy, gyaw = approach_pose
        planner_cfg = PlannerConfig(v_max=0.45, goal_tolerance=0.30, k_yaw=1.2)
        planner = AvoidPlanner(planner_cfg)
        planner.set_goal(gx, gy)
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
        open_hist = np.full(planner_cfg.num_bins, 15.0, dtype=np.float64)

        in_fine = False
        fine_elapsed = 0.0
        approach_ok = False
        approach_t0 = sim_t
        for i in range(900):  # 최대 18s
            rx, ry, yaw = bridge._robot_pose_xy_yaw()
            dist_to_goal = math.hypot(gx - rx, gy - ry)
            if not in_fine and can_direct_dock(rx, ry, yaw, gx, gy, open_hist, planner.grid, planner.extent, fine_cfg):
                in_fine = True
                fine_elapsed = 0.0
                print(f"[Phase 1: FINE-ALIGN 진입] t={sim_t:.2f}s dist={dist_to_goal:.2f}m", flush=True)

            if not in_fine:
                pout = planner.step(open_hist, rx, ry, yaw, sim_t)
                if pout.state == ARRIVED:
                    in_fine = True
                    fine_elapsed = 0.0
                    vx, vy, wz = 0.0, 0.0, 0.0
                else:
                    vx, vy, wz = pout.vx, pout.vy, pout.wz
                banner = f"PHASE 1: APPROACH (AvoidPlanner) d={dist_to_goal:.2f}m"
            else:
                fout = step_fine_align(rx, ry, yaw, gx, gy, gyaw, open_hist, planner.grid, planner.extent, fine_cfg, fine_elapsed)
                fine_elapsed += 0.02
                vx, vy, wz = fout.vx, fout.vy, fout.wz
                banner = f"PHASE 1: FINE-ALIGN d={fout.dist_err:.2f}m yaw={math.degrees(fout.yaw_err):+.1f}deg"
                if int(round(fine_elapsed / 0.02)) % 50 == 0:
                    print(
                        f"  [fine t={fine_elapsed:.1f}s] dist={fout.dist_err:.2f}m yaw={math.degrees(fout.yaw_err):+.1f}° "
                        f"cmd=({vx:+.2f},{vy:+.2f},{wz:+.2f})",
                        flush=True,
                    )
                if fout.done:
                    approach_ok = fout.success
                    print(
                        f"[Phase 1: APPROACH 완료] ok={approach_ok} ({fout.reason}) "
                        f"dt={sim_t - approach_t0:.2f}s pos=({rx:.2f},{ry:.2f}) target_dist={math.hypot(suspect_xy[0]-rx, suspect_xy[1]-ry):.2f}m",
                        flush=True,
                    )
                    break
            _step_20ms(vx, vy, wz, banner, do_render=(i % 2 == 0))
        assert approach_ok, "APPROACH 정밀 도킹 실패"

        # ── Phase 2: EXCAVATE (ExcavationFSM + SpotArmExcavateBridge + best5 RL) ──
        fsm = ExcavationFSM(ExcavationConfig(drag_speed_mps=0.15, expose_trigger_dist_m=0.25, retract_stop_hold_sec=0.25))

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

        start_err = fsm.start(suspect_xyz, dig_depth_m=0.05, drag_distance_m=0.50, timeout_sec=18.0, snap=_make_snap())
        assert start_err is None, f"ExcavationFSM start 거부: {start_err}"

        last_arm_cmd = None
        excavate_out = None
        exposed_triggered = False
        for i in range(900):  # 최대 18s
            snap = _make_snap()
            out = fsm.step(0.02, snap)
            if out.arm_cmd and out.arm_cmd != last_arm_cmd:
                payload: dict = {"cmd": out.arm_cmd}
                if out.arm_cmd == "POSITION":
                    bx, by, bz = map_point_to_base_link(suspect_xyz, snap.x, snap.y, snap.z, snap.yaw_rad)
                    payload["target_base_xyz"] = [bx, by, bz]
                    payload["dig_depth_m"] = 0.05
                bridge._on_arm_cmd(types.SimpleNamespace(data=json.dumps(payload)))
                last_arm_cmd = out.arm_cmd
            if out.trigger_expose:
                exposed_triggered = True
                bridge._on_arm_cmd(types.SimpleNamespace(
                    data=json.dumps({"cmd": "EXPOSE", "target_map_xyz": list(suspect_xyz)})
                ))

            banner = f"PHASE 2: EXCAVATE [{out.phase}] drag={out.dragged_distance_m:.2f}m Fz={bridge.last_fz:.1f}N"
            _step_20ms(out.cmd_vel_x, 0.0, out.cmd_vel_wz, banner, do_render=(i % 2 == 0))
            if out.done:
                excavate_out = out
                break

        clods_after = [_get_prim_world_xy(stage, p) for p in clod_paths]
        clod_disps = [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(clods_after, clods_before)]
        print(
            f"[Phase 2: EXCAVATE 완료] success={excavate_out.success if excavate_out else False} "
            f"drag={excavate_out.dragged_distance_m:.3f}m exposed={exposed_triggered} "
            f"clod_disp(max={max(clod_disps):.3f}m, mean={float(np.mean(clod_disps)):.3f}m) err='{excavate_out.error_code}'",
            flush=True,
        )
        assert excavate_out is not None and excavate_out.success, f"EXCAVATE 실패: {excavate_out}"
        assert exposed_triggered, "EXPOSE 트리거 미발생"

        # ── Phase 3: VERIFY (compute_view_pose + step_fine_align 관측 후진) ──
        vx_g, vy_g, vyaw_g = compute_view_pose(approach_pose, suspect_xyz, view_standoff_m=1.50)
        view_cfg = FineAlignConfig(pos_tolerance=0.12, yaw_tolerance=math.radians(8.0), max_vx=0.22, max_vy=0.18, max_wz=0.45, timeout_sec=10.0)
        view_ok = False
        view_elapsed = 0.0
        for i in range(500):
            rx, ry, yaw = bridge._robot_pose_xy_yaw()
            fout = step_fine_align(rx, ry, yaw, vx_g, vy_g, vyaw_g, open_hist, planner.grid, planner.extent, view_cfg, view_elapsed)
            view_elapsed += 0.02
            banner = f"PHASE 3: VERIFY-VIEW d={fout.dist_err:.2f}m target_d={math.hypot(suspect_xy[0]-rx, suspect_xy[1]-ry):.2f}m"
            _step_20ms(fout.vx, fout.vy, fout.wz, banner, do_render=(i % 2 == 0))
            if fout.done:
                view_ok = fout.success
                print(
                    f"[Phase 3: VERIFY 관측 위치 완료] ok={view_ok} target_dist={math.hypot(suspect_xy[0]-rx, suspect_xy[1]-ry):.2f}m",
                    flush=True,
                )
                break
        # 마지막 정지 화면 0.8s 유지 (잔불 노출 결과 확인용)
        for i in range(40):
            _step_20ms(0.0, 0.0, 0.0, "COMPLETE: APPROACH + EXCAVATE + VERIFY PASS", do_render=(i % 2 == 0))
        assert view_ok, "VERIFY 관측 포즈 후진 정렬 실패"
    finally:
        writer.close()

    assert VIDEO_OUT.is_file() and VIDEO_OUT.stat().st_size > 0, "MP4 영상 저장 실패"
    print(
        f"\n[PASS] 접근+굴착+관측 통합 실물리 테스트 및 MP4 녹화 완료! "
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
