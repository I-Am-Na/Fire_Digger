"""Isaac Sim 5.1 헤드리스 실물리 굴착 모션 단위 테스트 (curriculum_phase5_best.pt + postfire_world_refined).
역할: 실제 PhysX 200Hz 시뮬레이션과 postfire_world_refined/collision_mesh.usd 위에서
      SpotRLLocomotion(curriculum_phase5_best.pt) + Spot Arm 7축·4발 갈퀴 굴착 브리지를 구동해
      직립 안정화 → POSITION(접지) → HOLD+후진 견인(물리 낙엽 긁기) → RETRACT(복귀) → 추가 후진을 검증한다.
연동: isaac_sim/spot_arm_excavate_bridge.py, isaac_sim/spot_rl_policy.py, isaac_sim/rl/checkpoints/curriculum_phase5_best.pt.
실행: /home/rokey/isaacsim/python.sh isaac_sim/test_excavate_isaac_sim.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import types
from pathlib import Path

from isaacsim import SimulationApp

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--mode", choices=("default", "uphill", "downhill"), default="default")
_args, _ = _parser.parse_known_args()

simulation_app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

ISAAC_SIM_DIR = Path(__file__).resolve().parent
WORLD_DIR = ISAAC_SIM_DIR / "postfire_world_refined"
COLLISION_USD = WORLD_DIR / "collision_mesh.usd"
BEST5_CKPT = ISAAC_SIM_DIR / "rl" / "checkpoints" / "curriculum_phase5_best.pt"
STOWED_USD = ISAAC_SIM_DIR / "rl" / ".assets" / "spot_stowed.usda"

if str(ISAAC_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(ISAAC_SIM_DIR))

import spot_arm_excavate_bridge as bridge_mod  # noqa: E402
import spot_rl_policy as rl_mod  # noqa: E402


class _FakePublisher:
    def __init__(self) -> None:
        self.messages: list[dict] = []

    def publish(self, msg) -> None:
        self.messages.append(json.loads(msg.data))


def _quat_wxyz_to_rpy_deg(q) -> tuple[float, float, float]:
    w, x, y, z = (float(v) for v in q)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def _spawn_test_soil_clods(stage, center_xy: tuple[float, float], ground_z: float) -> list[str]:
    """갈퀴 전방 목표 지점에 물리 낙엽/흙 덩어리(RigidBody) 6개를 배치해 실제 긁힘을 측정."""
    root = "/World/SoilCovers"
    if stage.GetPrimAtPath(root).IsValid():
        stage.RemovePrim(root)
    UsdGeom.Xform.Define(stage, root)

    cx, cy = center_xy
    offsets = [
        (0.00, 0.00, 0.04),
        (0.06, -0.06, 0.04),
        (0.06, 0.06, 0.04),
        (-0.05, -0.05, 0.04),
        (-0.05, 0.05, 0.04),
        (0.00, 0.00, 0.09),
    ]
    paths: list[str] = []
    for i, (dx, dy, dz) in enumerate(offsets):
        p = f"{root}/soil_cover_{i}"
        cube = UsdGeom.Cube.Define(stage, p)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(cx + dx, cy + dy, ground_z + dz))
        cube.AddScaleOp().Set(Gf.Vec3f(0.07, 0.07, 0.04))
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


def _install_rclpy_stub() -> None:
    """ROS 2 데몬 없이 _on_update가 동작하도록 최소 rclpy/std_msgs/nav_msgs 스텁 주입."""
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


def run_test() -> int:
    _install_rclpy_stub()
    assert BEST5_CKPT.is_file(), f"best5 체크포인트 없음: {BEST5_CKPT}"
    assert COLLISION_USD.is_file(), f"충돌 메시 없음: {COLLISION_USD}"

    stage = omni.usd.get_context().get_stage()
    UsdLux.DomeLight.Define(stage, "/World/DefaultDomeLight").CreateIntensityAttr(1000.0)

    # 1) 실제 postfire_world_refined 충돌 지형 로드
    terrain_prim = stage.DefinePrim("/World/CollisionMesh", "Xform")
    terrain_prim.GetReferences().AddReference(str(COLLISION_USD))

    # 2) World 200 Hz (curriculum_phase5_best.pt 학습 dt=0.005)
    World.clear_instance()
    world = World(stage_units_in_meters=1.0, physics_dt=bridge_mod.PHYSICS_DT, rendering_dt=bridge_mod.RENDERING_DT)

    bridge = bridge_mod.SpotArmExcavateBridge()
    bridge.world = world
    if _args.mode == "uphill":
        sx, sy, init_yaw_deg = -3.0, 1.0, 76.0      # 15° 오르막 정면 (전방 높음, 후진=내리막)
    elif _args.mode == "downhill":
        sx, sy, init_yaw_deg = -3.0, 1.0, -104.0    # 15° 내리막 정면 (전방 낮음, 후진=오르막)
    else:
        sx, sy, _ = bridge.terrain.spawn_xyz()
        init_yaw_deg = 0.0
    gz_spawn = bridge.terrain.heightmap(sx, sy)
    assert gz_spawn is not None, "스폰 위치 지면 높이 조회 실패"
    # create_postfire_world.py 권장 스폰 높이: 지면 위 +0.80m (일자로 펴진 초기 다리가 지면과 겹치지 않음)
    spawn_xyz = (sx, sy, gz_spawn + 0.80)
    init_yaw = math.radians(init_yaw_deg)
    init_quat_wxyz = np.array([math.cos(init_yaw / 2.0), 0.0, 0.0, math.sin(init_yaw / 2.0)], dtype=np.float64)
    print(
        f"[isaac_test] mode={_args.mode} 스폰 위치: {spawn_xyz} yaw={init_yaw_deg:.1f}° "
        f"(ground_z={gz_spawn:.3f}m, best5={BEST5_CKPT.name})",
        flush=True,
    )

    # 3) 실제 SpotRLLocomotion(curriculum_phase5_best.pt) + Spot Arm 7축 & 4발 갈퀴 부착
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

    bridge.node = object()
    bridge.arm_status_pub = _FakePublisher()
    world.add_physics_callback("spot_arm_excavate", callback_fn=bridge._on_physics_step)

    # 물리 시뮬레이션 시작
    world.reset()
    if abs(init_yaw_deg) > 1e-3:
        bridge.spot.robot.set_world_pose(position=np.array(spawn_xyz, dtype=np.float64), orientation=init_quat_wxyz)
    omni.timeline.get_timeline_interface().play()

    def _step_sim(duration_s: float, cmd_xyz: tuple[float, float, float] | None = None) -> dict:
        """지정 시간(sim) 동안 200Hz 물리 스텝(world.step(render=False))과 50Hz 브리지 업데이트 실행."""
        n_phys = max(1, int(round(duration_s / bridge_mod.PHYSICS_DT)))
        max_roll, max_pitch = 0.0, 0.0
        min_z = 1e9
        for p_idx in range(n_phys):
            if cmd_xyz is not None:
                twist = types.SimpleNamespace(
                    linear=types.SimpleNamespace(x=cmd_xyz[0], y=cmd_xyz[1], z=0.0),
                    angular=types.SimpleNamespace(x=0.0, y=0.0, z=cmd_xyz[2]),
                )
                bridge._on_cmd_vel(twist)
            world.step(render=False)
            if (p_idx + 1) % rl_mod.DECIMATION == 0:
                bridge.last_update_t = 0.0  # 고정 dt=0.02s (50Hz)
                bridge._on_update(None)
                pos, quat = bridge.spot.robot.get_world_pose()
                r_deg, p_deg, _ = _quat_wxyz_to_rpy_deg(quat)
                if p_idx < 20 and duration_s == 2.0:
                    print(
                        f"  [t={(p_idx+1)*bridge_mod.PHYSICS_DT:.2f}s] pos=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}) "
                        f"rpy=({r_deg:+.1f},{p_deg:+.1f}) act_max={float(np.max(np.abs(bridge.spot.action))):.2f}",
                        flush=True,
                    )
                max_roll = max(max_roll, abs(r_deg))
                max_pitch = max(max_pitch, abs(p_deg))
                min_z = min(min_z, float(pos[2]))
        pos, quat = bridge.spot.robot.get_world_pose()
        r_deg, p_deg, y_deg = _quat_wxyz_to_rpy_deg(quat)
        return {
            "pos": tuple(round(float(v), 3) for v in pos),
            "rpy_deg": (round(r_deg, 1), round(p_deg, 1), round(y_deg, 1)),
            "max_roll_deg": round(max_roll, 1),
            "max_pitch_deg": round(max_pitch, 1),
            "min_z": round(min_z, 3),
            "arm_state": bridge.arm_state,
            "fz": round(bridge.last_fz, 2),
            "fx": round(bridge.last_fx, 2),
        }

    # ── Phase 1: 직립 안정화 (2.0s) ──
    m_stand = _step_sim(2.0, cmd_xyz=(0.0, 0.0, 0.0))
    print(f"[Phase 1: 직립 안정화] {m_stand}", flush=True)
    assert bridge.ready is True, "Spot RL 정책 초기화 실패"
    assert m_stand["max_roll_deg"] < 35.0 and m_stand["max_pitch_deg"] < 35.0, f"직립 중 과도한 기울기: {m_stand}"

    # 현재 로봇 전방 0.76m 지점에 물리 낙엽 덩어리 배치
    rx, ry, yaw = bridge._robot_pose_xy_yaw()
    body_z, _ = bridge._robot_body_z_and_pitch()
    target_wx = rx + 0.76 * math.cos(yaw)
    target_wy = ry + 0.76 * math.sin(yaw)
    target_gz = bridge._ground_z_at(target_wx, target_wy, gz_spawn)
    robot_gz = bridge._ground_z_at(rx, ry, gz_spawn)
    slope_front_deg = math.degrees(math.atan2(target_gz - robot_gz, 0.76))
    print(
        f"[지형 경사] mode={_args.mode} robot_gz={robot_gz:.3f}m → target_gz={target_gz:.3f}m "
        f"(dz={target_gz - robot_gz:+.3f}m, 전방 경사={slope_front_deg:+.1f}°)",
        flush=True,
    )
    clod_paths = _spawn_test_soil_clods(stage, (target_wx, target_wy), target_gz)
    _step_sim(0.5, cmd_xyz=(0.0, 0.0, 0.0))  # 낙엽 안착
    clods_before = [_get_prim_world_xy(stage, p) for p in clod_paths]

    # ── Phase 2: POSITION (1차 얕은 쓸기 접지) ──
    target_base_xyz = [0.76, 0.0, float(target_gz - body_z)]
    bridge._on_arm_cmd(types.SimpleNamespace(
        data=json.dumps({"cmd": "POSITION", "target_base_xyz": target_base_xyz, "dig_depth_m": 0.05})
    ))
    planted_t = None
    t0 = 0.0
    for step_i in range(180):  # 최대 3.6s
        m_pos = _step_sim(0.02, cmd_xyz=(0.0, 0.0, 0.0))
        t0 += 0.02
        if bridge.arm_state == "PLANTED":
            planted_t = round(t0, 2)
            break
    print(f"[Phase 2: POSITION→PLANTED] t={planted_t}s, {m_pos}", flush=True)
    assert bridge.arm_state == "PLANTED", f"PLANTED 미도달: state={bridge.arm_state}"

    # ── Phase 3: HOLD + 후진 견인 (vx = -0.15 m/s, 4.0s) ──
    start_dig_pos, _ = bridge.spot.robot.get_world_pose()
    bridge._on_arm_cmd(types.SimpleNamespace(data=json.dumps({"cmd": "HOLD"})))
    m_dig = _step_sim(4.0, cmd_xyz=(-0.15, 0.0, 0.0))
    end_dig_pos, _ = bridge.spot.robot.get_world_pose()
    drag_dist_m = math.hypot(float(end_dig_pos[0] - start_dig_pos[0]), float(end_dig_pos[1] - start_dig_pos[1]))
    # 후진 방향 투영 거리 (로봇 전방 반대 방향)
    back_proj_m = -(
        (float(end_dig_pos[0] - start_dig_pos[0])) * math.cos(yaw)
        + (float(end_dig_pos[1] - start_dig_pos[1])) * math.sin(yaw)
    )
    clods_after = [_get_prim_world_xy(stage, p) for p in clod_paths]
    clod_disps = [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(clods_after, clods_before)]
    max_clod_disp = max(clod_disps) if clod_disps else 0.0
    mean_clod_disp = float(np.mean(clod_disps)) if clod_disps else 0.0
    print(
        f"[Phase 3: HOLD+후진 견인 4.0s] drag_dist={drag_dist_m:.3f}m (back_proj={back_proj_m:.3f}m), "
        f"clod_disp(max={max_clod_disp:.3f}m, mean={mean_clod_disp:.3f}m), {m_dig}",
        flush=True,
    )
    assert m_dig["max_roll_deg"] < 35.0 and m_dig["max_pitch_deg"] < 35.0, f"후진 견인 중 전복 위험: {m_dig}"
    assert back_proj_m > 0.20, f"후진 견인 이동 거리 부족: {back_proj_m:.3f}m"

    # ── Phase 4: RETRACT → STOWED 복귀 ──
    bridge._on_arm_cmd(types.SimpleNamespace(data=json.dumps({"cmd": "RETRACT"})))
    retract_t = None
    t1 = 0.0
    for _ in range(150):  # 최대 3.0s
        m_ret = _step_sim(0.02, cmd_xyz=(0.0, 0.0, 0.0))
        t1 += 0.02
        if bridge.arm_state == "STOWED":
            retract_t = round(t1, 2)
            break
    print(f"[Phase 4: RETRACT→STOWED] t={retract_t}s, {m_ret}", flush=True)
    assert bridge.arm_state == "STOWED", f"STOWED 미복귀: state={bridge.arm_state}"

    # ── Phase 5: 굴착 후 추가 후진 (vx = -0.15 m/s, 1.5s) ──
    pos_pre_extra, _ = bridge.spot.robot.get_world_pose()
    m_extra = _step_sim(1.5, cmd_xyz=(-0.15, 0.0, 0.0))
    pos_post_extra, _ = bridge.spot.robot.get_world_pose()
    extra_back_m = -(
        (float(pos_post_extra[0] - pos_pre_extra[0])) * math.cos(yaw)
        + (float(pos_post_extra[1] - pos_pre_extra[1])) * math.sin(yaw)
    )
    print(f"[Phase 5: 굴착 후 추가 후진 1.5s] extra_back={extra_back_m:.3f}m, {m_extra}", flush=True)
    assert m_extra["max_roll_deg"] < 35.0 and m_extra["max_pitch_deg"] < 35.0, f"추가 후진 중 기울기 초과: {m_extra}"
    assert extra_back_m > 0.05, f"추가 후진 이동 부족: {extra_back_m:.3f}m"

    print(
        f"\n[PASS] Isaac Sim 실물리 굴착 테스트 통과! "
        f"(best5 추론 스텝={bridge.spot._counter // rl_mod.DECIMATION}회, "
        f"arm_status 발행={len(bridge.arm_status_pub.messages)}회)",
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
