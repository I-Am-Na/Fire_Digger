"""curriculum_phase5_best.pt 모델 적용 굴착 모션 단위 테스트 (Isaac Sim GUI/ROS 2 데몬 불필요).
역할: 실제 best5 체크포인트(curriculum_phase5_best.pt)와 postfire 지형 높이맵을 로드해
      spot_arm_excavate_bridge의 보행 RL 추론, 1·2차 접지/폴백, 순응(어드미턴스) 제어, 장애물 감지,
      RETRACT 복귀 및 ExcavationFSM 폐루프 연동을 검증한다.
연동: isaac_sim/spot_arm_excavate_bridge.py, isaac_sim/spot_rl_policy.py, ember_mission/excavation_core.py.
실행: cd isaac_sim && python3 -m pytest -v test_spot_arm_excavate_bridge.py
"""

from __future__ import annotations

import importlib
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ISAAC_SIM_DIR = Path(__file__).resolve().parent
REPO_ROOT = ISAAC_SIM_DIR.parent
MISSION_SRC_DIR = REPO_ROOT / "ros2_ws" / "src" / "ember_mission"
BEST5_CKPT = ISAAC_SIM_DIR / "rl" / "checkpoints" / "curriculum_phase5_best.pt"

SPOT_DOF_NAMES = [
    "fl_hx", "fr_hx", "hl_hx", "hr_hx",
    "fl_hy", "fr_hy", "hl_hy", "hr_hy",
    "fl_kn", "fr_kn", "hl_kn", "hr_kn",
]


def _install_isaac_mocks(monkeypatch):
    """Isaac Sim(omni/pxr/isaacsim) 및 rclpy가 없는 환경에서도 브리지 모듈을 import·테스트하도록 스텁 주입."""

    class _DummyTimeline:
        def is_playing(self) -> bool:
            return True

    omni_mod = types.ModuleType("omni")
    omni_kit = types.ModuleType("omni.kit")
    omni_kit_app = types.ModuleType("omni.kit.app")
    omni_timeline = types.ModuleType("omni.timeline")
    omni_timeline.get_timeline_interface = lambda: _DummyTimeline()
    omni_mod.kit = omni_kit
    omni_kit.app = omni_kit_app
    omni_mod.timeline = omni_timeline

    class _InvalidPrim:
        def IsValid(self) -> bool:
            return False

    class _DummyStage:
        def GetPrimAtPath(self, _path: str):
            return _InvalidPrim()

    class _DummyUsdCtx:
        def get_stage(self):
            return _DummyStage()

    omni_usd = types.ModuleType("omni.usd")
    omni_usd.get_context = lambda: _DummyUsdCtx()
    omni_mod.usd = omni_usd

    pxr_mod = types.ModuleType("pxr")
    pxr_mod.Gf = types.SimpleNamespace(Vec3d=lambda *a: a, Vec3f=lambda *a: a, Quatf=lambda *a: a)
    pxr_mod.Usd = types.SimpleNamespace(TimeCode=types.SimpleNamespace(Default=lambda: 0))
    pxr_mod.UsdGeom = types.SimpleNamespace()
    pxr_mod.UsdPhysics = types.SimpleNamespace()

    # isaacsim.core.utils.types.ArticulationAction 스텁 (SpotRLLocomotion.forward 용)
    isaacsim_mod = types.ModuleType("isaacsim")
    isaacsim_core = types.ModuleType("isaacsim.core")
    isaacsim_core_utils = types.ModuleType("isaacsim.core.utils")
    isaacsim_core_utils_types = types.ModuleType("isaacsim.core.utils.types")

    class _ArticulationAction:
        def __init__(self, joint_positions=None):
            self.joint_positions = np.asarray(joint_positions, dtype=np.float32)

    isaacsim_core_utils_types.ArticulationAction = _ArticulationAction

    # rclpy / std_msgs / nav_msgs 스텁 (_on_update 용)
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

    for name, mod in [
        ("omni", omni_mod),
        ("omni.kit", omni_kit),
        ("omni.kit.app", omni_kit_app),
        ("omni.timeline", omni_timeline),
        ("omni.usd", omni_usd),
        ("pxr", pxr_mod),
        ("isaacsim", isaacsim_mod),
        ("isaacsim.core", isaacsim_core),
        ("isaacsim.core.utils", isaacsim_core_utils),
        ("isaacsim.core.utils.types", isaacsim_core_utils_types),
        ("rclpy", rclpy_mod),
        ("std_msgs", std_msgs_mod),
        ("std_msgs.msg", std_msgs_msg),
        ("nav_msgs", nav_msgs_mod),
        ("nav_msgs.msg", nav_msgs_msg),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)


class _FakeRotOp:
    def __init__(self):
        self.value = 0.0

    def GetAttr(self):
        return types.SimpleNamespace(GetPrim=lambda: types.SimpleNamespace(IsValid=lambda: True))

    def Set(self, deg: float) -> None:
        self.value = float(deg)


class _FakePublisher:
    def __init__(self):
        self.messages: list[dict] = []

    def publish(self, msg) -> None:
        self.messages.append(json.loads(msg.data))


class _FakeRobot:
    """SpotRLLocomotion.forward()와 SpotArmExcavateBridge가 읽는 최소 Spot 로봇 모델."""

    def __init__(self, pos=(0.0, 0.0, 0.55), quat=(1.0, 0.0, 0.0, 0.0)):
        self.dof_names = list(SPOT_DOF_NAMES)
        self.pos = np.array(pos, dtype=np.float64)
        self.quat = np.array(quat, dtype=np.float64)
        self.lin_vel = np.zeros(3, dtype=np.float64)
        self.ang_vel = np.zeros(3, dtype=np.float64)
        self.joint_pos = np.array(
            [0.1, -0.1, 0.1, -0.1, 0.9, 0.9, 1.1, 1.1, -1.5, -1.5, -1.5, -1.5],
            dtype=np.float32,
        )
        self.joint_vel = np.zeros(12, dtype=np.float32)
        self.applied_actions: list[np.ndarray] = []

    def get_world_pose(self):
        return self.pos.copy(), self.quat.copy()

    def get_linear_velocity(self):
        return self.lin_vel.copy()

    def get_angular_velocity(self):
        return self.ang_vel.copy()

    def get_joint_positions(self):
        return self.joint_pos.copy()

    def get_joint_velocities(self):
        return self.joint_vel.copy()

    def set_joints_default_state(self, default_pos):
        self.joint_pos = np.asarray(default_pos, dtype=np.float32).copy()

    def apply_action(self, action) -> None:
        target = np.asarray(action.joint_positions, dtype=np.float32)
        self.applied_actions.append(target.copy())
        # 간단한 1차 지연 추종으로 다음 관측이 자연스럽게 갱신되도록 모사
        self.joint_vel = (target - self.joint_pos) * 5.0
        self.joint_pos = self.joint_pos + 0.1 * (target - self.joint_pos)


def _make_best5_locomotion(rl_mod, terrain, spawn_xyz):
    """실제 curriculum_phase5_best.pt actor를 탑재한 SpotRLLocomotion 인스턴스 생성."""
    loco = object.__new__(rl_mod.SpotRLLocomotion)
    loco.robot = _FakeRobot(pos=spawn_xyz)
    loco.prim_path = "/World/Spot"
    loco.actor, meta = rl_mod.load_actor(BEST5_CKPT)
    loco.ground_z_many = rl_mod.make_ground_z_many(lambda x, y: None, terrain.heightmap)
    loco.stowed_usd = None
    loco.default_pos = rl_mod.default_joint_pos(SPOT_DOF_NAMES)
    loco.action = np.zeros(rl_mod.ACT_DIM, dtype=np.float32)
    loco.last_action = np.zeros(rl_mod.ACT_DIM, dtype=np.float32)
    loco._counter = 0

    def _init():
        loco.default_pos = rl_mod.default_joint_pos(loco.robot.dof_names)

    def _post_reset():
        loco.action[:] = 0.0
        loco.last_action[:] = 0.0
        loco._counter = 0

    loco.initialize = _init
    loco.post_reset = _post_reset
    return loco, meta


def _import_bridge(monkeypatch):
    _install_isaac_mocks(monkeypatch)
    if str(ISAAC_SIM_DIR) not in sys.path:
        sys.path.insert(0, str(ISAAC_SIM_DIR))
    sys.modules.pop("spot_arm_excavate_bridge", None)
    import spot_rl_policy as rl_mod
    import spot_arm_excavate_bridge as bridge_mod
    return bridge_mod, rl_mod


def _make_bridge_with_best5(bridge_mod, rl_mod):
    bridge = bridge_mod.SpotArmExcavateBridge()
    sx, sy, _ = bridge.terrain.spawn_xyz()
    gz = bridge.terrain.heightmap(sx, sy) or 0.0
    standing_xyz = (sx, sy, gz + 0.52)  # Spot 정상 직립 몸체 높이 (지면 + 0.52 m)
    loco, meta = _make_best5_locomotion(rl_mod, bridge.terrain, standing_xyz)
    bridge.spot = loco
    bridge.joint_ops = {k: (_FakeRotOp(), "Y") for k in bridge_mod.ARM_KEYS}
    bridge.node = object()
    bridge.arm_status_pub = _FakePublisher()
    # 첫 물리 스텝으로 초기화 완료
    bridge._on_physics_step(bridge_mod.PHYSICS_DT)
    assert bridge.ready is True
    return bridge, loco, meta


def _step_bridge_updates(bridge, n_steps: int, dt: float = 0.02, force_fn=None):
    """브리지의 _on_update 루프를 결정적 dt로 n_steps 회 실행."""
    if force_fn is not None:
        bridge._read_rake_forces = force_fn
    for _ in range(n_steps):
        bridge.last_update_t = 0.0  # _on_update 내부에서 dt=0.02 고정 사용
        bridge.last_status_t = 0.0  # 매 스텝 arm_status 발행 허용
        bridge._on_update(None)


# ───────────────────────── 테스트 케이스 ─────────────────────────
def test_best5_checkpoint_selected_and_valid(monkeypatch):
    """실제 curriculum_phase5_best.pt 선택·로드, 가중치 유한성, 지형 높이맵 로드를 검증."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)

    assert bridge_mod.LOCOMOTION == "rl"
    assert bridge_mod.PHYSICS_DT == pytest.approx(0.005)
    assert BEST5_CKPT.is_file(), f"best5 체크포인트 없음: {BEST5_CKPT}"

    found = rl_mod.find_file(bridge_mod.RL_CHECKPOINT_CANDIDATES)
    assert found is not None and found.name == "curriculum_phase5_best.pt"

    actor, meta = rl_mod.load_actor(found)
    assert meta.get("phase") == 5
    assert meta.get("iter", 0) > 0
    for name, param in actor.named_parameters():
        assert torch.isfinite(param).all(), f"가중치 비정상(NaN/Inf): {name}"

    terrain = bridge_mod.TerrainHeight()
    assert terrain.H is not None, "postfire_world_refined/terrain_height.npy 로드 실패"
    sx, sy, sz = terrain.spawn_xyz()
    gz = terrain.heightmap(sx, sy)
    assert gz is not None and math.isfinite(gz)
    assert sz > gz


def test_best5_rl_locomotion_excavation_commands(monkeypatch):
    """best5 RL 정책이 정지·전진·굴착 후진 견인·요 보정·타임아웃 정지에서 정상 12축 관절 목표를 출력."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, loco, meta = _make_bridge_with_best5(bridge_mod, rl_mod)
    assert meta.get("phase") == 5

    scenarios = [
        ("stop_for_positioning", 0.0, 0.0, 0.0),
        ("approach_forward", 0.40, 0.0, 0.0),
        ("dig_backward_drag", -0.15, 0.0, 0.0),
        ("dig_backward_yaw_hold", -0.15, 0.0, 0.12),
        ("extra_backup_after_dig", -0.20, 0.0, 0.0),
    ]

    for label, vx, vy, wz in scenarios:
        twist = types.SimpleNamespace(
            linear=types.SimpleNamespace(x=vx, y=vy, z=0.0),
            angular=types.SimpleNamespace(x=0.0, y=0.0, z=wz),
        )
        bridge._on_cmd_vel(twist)
        loco.robot.applied_actions.clear()
        # 200 Hz 물리 12스텝 = 50 Hz 정책 3회 추론
        for _ in range(12):
            bridge._on_physics_step(bridge_mod.PHYSICS_DT)

        assert len(loco.robot.applied_actions) == 12, f"{label}: 물리 스텝 수 불일치"
        actions = np.stack(loco.robot.applied_actions)
        assert np.isfinite(actions).all(), f"{label}: 관절 목표에 NaN/Inf 포함"
        # 관절 목표는 물리적으로 과도하게 발산하지 않아야 함 (rad)
        assert np.max(np.abs(actions)) < 5.0, f"{label}: 관절 목표 발산 {np.max(np.abs(actions))}"
        # decimation=4 동안 동일 정책 출력이 유지되는지 확인
        np.testing.assert_allclose(actions[0], actions[3], atol=1e-6)
        np.testing.assert_allclose(actions[4], actions[7], atol=1e-6)

    # /cmd_vel 타임아웃(CMD_TIMEOUT_S 초과) 시 자동 정지 명령(0,0,0)으로 안전 전환
    bridge.last_cmd_t = 0.0
    loco.robot.applied_actions.clear()
    for _ in range(4):
        bridge._on_physics_step(bridge_mod.PHYSICS_DT)
    assert np.isfinite(loco.robot.applied_actions[-1]).all()


def test_excavation_motion_shallow_and_deep_contact_flow(monkeypatch):
    """1차(얕은 쓸기)와 2차(강한 파기) 굴착 모션의 POSITION→PLANTED→HOLD→RETRACT→STOWED 전이 검증."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)

    fallback_by_mode = {}
    for dig_depth, contact_fz in [(0.05, 10.0), (0.12, 24.0)]:
        bridge, _loco, _meta = _make_bridge_with_best5(bridge_mod, rl_mod)
        assert bridge.arm_state == "STOWED"

        # 1) POSITION 명령 수신
        pos_msg = types.SimpleNamespace(
            data=json.dumps({"cmd": "POSITION", "target_base_xyz": [0.76, 0.0, -0.50], "dig_depth_m": dig_depth})
        )
        bridge._on_arm_cmd(pos_msg)
        assert bridge.arm_state == "POSITIONING"
        assert bridge.force_descend_active is True
        fallback_by_mode[dig_depth] = bridge.fallback_plant_z

        # 2) 호버 웨이포인트 이동 동안에는 아직 비접촉
        _step_bridge_updates(bridge, 60, force_fn=lambda: (False, 0.0, 0.0))
        assert len(bridge.phase_waypoints) == 0

        # 3) 하강 중 지면 접촉력 임계치 도달 → PLANTED
        _step_bridge_updates(bridge, 10, force_fn=lambda: (True, contact_fz, 3.0))
        assert bridge.arm_state == "PLANTED"
        assert bridge.force_descend_active is False

        # 마지막 arm_status JSON 규격 확인
        last_status = bridge.arm_status_pub.messages[-1]
        assert last_status["state"] == "PLANTED"
        assert last_status["contact"] is True
        for key in ("state", "max_joint_error_rad", "contact", "force_z_n", "force_x_n", "terrain_z_m", "rake_tip_z_m"):
            assert key in last_status

        # 4) HOLD 수신 → 순응 제어 활성
        bridge._on_arm_cmd(types.SimpleNamespace(data=json.dumps({"cmd": "HOLD"})))
        assert bridge.force_hold_active is True

        # 5) EXPOSE 수신 (예외 없이 처리)
        bridge._on_arm_cmd(types.SimpleNamespace(data=json.dumps({"cmd": "EXPOSE", "target_map_xyz": [1.0, 0.0, 0.0]})))

        # 6) RETRACT 수신 → 수직 상승 후 STOWED 복귀
        bridge._on_arm_cmd(types.SimpleNamespace(data=json.dumps({"cmd": "RETRACT"})))
        assert bridge.arm_state == "RETRACTING"
        assert bridge.force_hold_active is False
        _step_bridge_updates(bridge, 120, force_fn=lambda: (False, 0.0, 0.0))
        assert bridge.arm_state == "STOWED"
        np.testing.assert_allclose(
            bridge.arm_cur,
            [bridge_mod.STOW_RAD[k] for k in bridge_mod.ARM_KEYS],
            atol=0.02,
        )

    # 2차 강한 파기가 1차 얕은 쓸기보다 더 낮은(깊은) 폴백 높이를 가져야 함
    assert fallback_by_mode[0.12] < fallback_by_mode[0.05]


def test_position_fallback_plant_without_contact_sensor(monkeypatch):
    """접촉 반력이 0N이어도 안전 폴백 높이/타임아웃으로 PLANTED에 도달하는지 검증."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, _loco, _meta = _make_bridge_with_best5(bridge_mod, rl_mod)

    bridge._on_arm_cmd(types.SimpleNamespace(
        data=json.dumps({"cmd": "POSITION", "target_base_xyz": [0.76, 0.0, -0.50], "dig_depth_m": 0.05})
    ))
    _step_bridge_updates(bridge, 180, force_fn=lambda: (False, 0.0, 0.0))
    assert bridge.arm_state == "PLANTED"
    assert bridge.force_descend_active is False


def test_digging_compliance_admittance_and_obstruction(monkeypatch):
    """DIGGING 순응 제어(과압 상승, 내리막 빠른 재접촉 하강, 장애물 OBSTRUCTED)를 검증."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, _loco, _meta = _make_bridge_with_best5(bridge_mod, rl_mod)

    bridge._on_arm_cmd(types.SimpleNamespace(
        data=json.dumps({"cmd": "POSITION", "target_base_xyz": [0.76, 0.0, -0.50], "dig_depth_m": 0.05})
    ))
    _step_bridge_updates(bridge, 80, force_fn=lambda: (True, 12.0, 3.0))
    assert bridge.arm_state == "PLANTED"

    bridge._on_arm_cmd(types.SimpleNamespace(data=json.dumps({"cmd": "HOLD"})))

    # 1) 과압(Fz=45N >> 12N) → 갈퀴 z 상승
    z_before = bridge.cur_target_base_xyz[2]
    _step_bridge_updates(bridge, 15, force_fn=lambda: (True, 45.0, 10.0))
    assert bridge.cur_target_base_xyz[2] > z_before

    # 2) 내리막 공중 부양(in_contact=False, Fz=0N) → 빠른 재접촉 하강
    z_air = bridge.cur_target_base_xyz[2]
    _step_bridge_updates(bridge, 20, force_fn=lambda: (False, 0.0, 0.0))
    assert bridge.cur_target_base_xyz[2] < z_air

    # 3) 고정 장애물 수평 저항 초과(Fx=180N > 115N) → OBSTRUCTED
    _step_bridge_updates(bridge, 15, force_fn=lambda: (True, 20.0, 180.0))
    assert bridge.arm_state == "OBSTRUCTED"
    assert bridge.force_hold_active is False


def test_bridge_ik_matches_excavation_core(monkeypatch):
    """브리지 2-Link IK가 ember_mission.excavation_core IK와 수치적으로 일치하는지 검증."""
    bridge_mod, _rl_mod = _import_bridge(monkeypatch)
    if str(MISSION_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(MISSION_SRC_DIR))
    from ember_mission.excavation_core import solve_spot_arm_2link_ik

    for target in [(0.80, 0.0, -0.52), (0.85, 0.15, -0.45), (0.72, -0.10, -0.35)]:
        for pitch in (0.0, math.radians(12.0), math.radians(-10.0)):
            j_bridge = bridge_mod._solve_2link_ik(target, robot_pitch_rad=pitch)
            j_core = solve_spot_arm_2link_ik(target, robot_pitch_rad=pitch)
            for k in bridge_mod.ARM_KEYS:
                assert j_bridge[k] == pytest.approx(j_core[k], abs=1e-6)


def test_closed_loop_fsm_bridge_with_best5_model(monkeypatch):
    """ExcavationFSM ↔ SpotArmExcavateBridge + best5 RL 모델 폐루프 전체 굴착 시나리오 검증."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    if str(MISSION_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(MISSION_SRC_DIR))
    from ember_mission.excavation_core import ExcavationConfig, ExcavationFSM, RobotSnapshot

    bridge, loco, _meta = _make_bridge_with_best5(bridge_mod, rl_mod)
    sx, sy, sz = loco.robot.pos
    gz = bridge.terrain.heightmap(sx, sy) or 0.0
    target_map = (float(sx + 0.78), float(sy), float(gz))

    cfg = ExcavationConfig(drag_speed_mps=0.15, expose_trigger_dist_m=0.25, retract_stop_hold_sec=0.20)
    fsm = ExcavationFSM(cfg)

    def _make_snap():
        pos, _q = loco.robot.get_world_pose()
        return RobotSnapshot(
            x=float(pos[0]), y=float(pos[1]), z=float(pos[2]),
            roll_deg=0.0, pitch_deg=0.0, yaw_rad=0.0,
            lin_vel_x=float(loco.robot.lin_vel[0]),
            back_clear_dist_m=2.0,
            arm_state=bridge.arm_state,
            arm_max_error_rad=0.01,
        )

    assert fsm.start(target_map, dig_depth_m=0.05, drag_distance_m=0.50, timeout_sec=15.0, snap=_make_snap()) is None

    last_arm_cmd = None
    exposed_count = 0
    done_out = None
    dt = 0.02

    for _step in range(500):
        out = fsm.step(dt, _make_snap())

        # 1) FSM -> Bridge 팔 명령 전달
        if out.arm_cmd and out.arm_cmd != last_arm_cmd:
            payload = {"cmd": out.arm_cmd}
            if out.arm_cmd == "POSITION":
                payload["target_base_xyz"] = [0.78, 0.0, float(gz - sz)]
                payload["dig_depth_m"] = 0.05
            bridge._on_arm_cmd(types.SimpleNamespace(data=json.dumps(payload)))
            last_arm_cmd = out.arm_cmd

        if out.trigger_expose:
            exposed_count += 1
            bridge._on_arm_cmd(types.SimpleNamespace(
                data=json.dumps({"cmd": "EXPOSE", "target_map_xyz": list(target_map)})
            ))

        # 2) FSM -> Bridge /cmd_vel 전달 + 200Hz 물리 4스텝(best5 RL 정책 추론 포함)
        twist = types.SimpleNamespace(
            linear=types.SimpleNamespace(x=out.cmd_vel_x, y=0.0, z=0.0),
            angular=types.SimpleNamespace(x=0.0, y=0.0, z=out.cmd_vel_wz),
        )
        bridge._on_cmd_vel(twist)
        for _ in range(4):
            bridge._on_physics_step(bridge_mod.PHYSICS_DT)

        # 명령 속도에 따른 로봇 후진 위치 적분
        loco.robot.lin_vel[0] = out.cmd_vel_x
        loco.robot.pos[0] += out.cmd_vel_x * dt

        # 3) 브리지 업데이트 (호버 완료 후 하강 중 지면 접촉 시뮬레이션)
        if bridge.arm_state == "POSITIONING" and not bridge.phase_waypoints:
            force_fn = lambda: (True, 12.0, 4.0)
        elif bridge.force_hold_active:
            force_fn = lambda: (True, 12.0, 6.0)
        else:
            force_fn = lambda: (False, 0.0, 0.0)
        _step_bridge_updates(bridge, 1, dt=dt, force_fn=force_fn)

        if out.done:
            done_out = out
            break

    assert done_out is not None, "굴착 FSM이 제한 스텝 내에 완료되지 못함"
    assert done_out.success is True, f"굴착 실패: {done_out.error_code} - {done_out.message}"
    assert done_out.error_code == ""
    assert done_out.dragged_distance_m >= 0.50
    assert exposed_count == 1
    assert bridge.arm_state == "STOWED"
    assert len(loco.robot.applied_actions) > 100
    assert np.isfinite(np.stack(loco.robot.applied_actions)).all()
