"""Isaac Sim GUI와 ROS 2 데몬 없이 Spot 보행과 굴착 브리지를 시험한다.
실제 curriculum_phase5_best.pt와 postfire 높이맵으로 spot_rl_policy와 ExcavationFSM 연동을 검증한다.
ROS 명령 처리 상한, 경사면 수직 하강, 접촉력 방향, 접지·폴백, 시간 초과 시 후진 차단, 순응 제어, 장애물 감지, 회수, Stop 초기화와 Pause 복귀를 확인한다.
실행: python3 -m pytest -v isaac_sim/test_spot_arm_excavate_bridge.py
"""

from __future__ import annotations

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


def test_auto_connect_litter_rake(monkeypatch, tmp_path):
    """직접 연 낙엽 장면만 연결하며 통합 실행기의 기존 객체를 덮어쓰지 않는다."""
    mod, _ = _import_bridge(monkeypatch)
    bridge = object.__new__(mod.SpotArmExcavateBridge)
    bridge.litter_rake = None
    bridge.surface = lambda x, y: 0.
    layers = []
    litter = types.SimpleNamespace(GetPrimStack=lambda: layers)
    stage = types.SimpleNamespace(GetPrimAtPath=lambda path: litter)
    monkeypatch.setattr(mod, "ISAAC_SIM_DIR_CANDIDATES", [ISAAC_SIM_DIR])
    calls = []

    def connect(stage, folder, ground):
        calls.append((stage, folder, ground))
        return types.SimpleNamespace(piles=[1, 2])

    monkeypatch.setattr(mod.runpy, "run_path", lambda path: {"LitterRake": connect})
    for name in ("effects_capture", "effects_litter"):
        layer = types.SimpleNamespace(realPath=str(tmp_path / name / "Smooth_Embers.usda"))
        layers.insert(0, types.SimpleNamespace(layer=layer))
        bridge._connect_litter_rake(stage)
    first = bridge.litter_rake
    bridge._connect_litter_rake(stage)
    assert calls == [(stage, tmp_path / "effects_litter", bridge.surface)]
    assert first is not None and bridge.litter_rake is first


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
@pytest.mark.parametrize("state", ["POSITIONING", "PLANTED", "OBSTRUCTED", "RETRACTING"])
def test_stop_resets_excavation_and_allows_new_position(monkeypatch, state):
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, _, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    bridge.arm_state = bridge.target_final_state = state
    bridge.arm_cur.fill(0.4)
    bridge._apply_arm_angles()
    bridge.phase_waypoints = [bridge.arm_cur.copy()]
    bridge.cmd_vel[0] = -0.2
    bridge.force_hold_active = state == "PLANTED"
    bridge.force_descend_active = state == "POSITIONING"
    bridge.cur_target_base_xyz = [1., .2, -.1]
    bridge.cur_dig_depth = .15
    bridge.fallback_plant_z = -.1
    bridge.last_cmd_t = bridge.last_update_t = bridge.last_status_t = 10.
    bridge.force_descend_elapsed = bridge.cur_pitch_rad = bridge.pitch_filt = .5
    bridge.fz_filt = bridge.fx_filt = bridge.last_fz = bridge.last_fx = 40.
    bridge.last_terrain_z = bridge.last_tip_z = bridge.cur_ground_z = 1.
    paths = ["previous"]
    resets = []
    bridge.litter_rake = types.SimpleNamespace(reset_path=paths.clear, reset=lambda: resets.append(True))

    bridge._on_stop(None)
    assert resets == [True]
    assert not bridge.ready and not paths
    assert bridge.arm_state == bridge.target_final_state == "STOWED"
    assert not bridge.phase_waypoints and not bridge.cmd_vel.any()
    assert not bridge.force_hold_active and not bridge.force_descend_active
    assert bridge.last_cmd_t == bridge.last_update_t == bridge.last_status_t == 0.
    assert bridge.force_descend_elapsed == bridge.cur_pitch_rad == bridge.pitch_filt == 0.
    assert bridge.fz_filt == bridge.fx_filt == bridge.last_fz == bridge.last_fx == 0.
    assert bridge.last_terrain_z == bridge.last_tip_z == bridge.cur_ground_z == 0.
    assert bridge.cur_target_base_xyz == [.8, 0., -.45]
    assert bridge.cur_dig_depth == .05 and bridge.fallback_plant_z == -.45
    for i, key in enumerate(bridge_mod.ARM_KEYS):
        assert bridge.arm_cur[i] == pytest.approx(bridge_mod.STOW_RAD[key])
        assert bridge.joint_ops[key][0].value == pytest.approx(bridge_mod.STOW_DEG[key])

    bridge._on_physics_step(bridge.physics_dt)
    _step_bridge_updates(bridge, 1)
    status = bridge.arm_status_pub.messages[-1]
    assert status["state"] == "STOWED" and not status["contact"]
    assert status["force_z_n"] == status["force_x_n"] == 0.
    bridge._on_arm_cmd(types.SimpleNamespace(data='{"cmd":"POSITION","target_base_xyz":[0.76,0,-0.5]}'))
    _step_bridge_updates(bridge, 80, force_fn=lambda: (True, 12., 3.))
    assert bridge.arm_state == "PLANTED"


def test_pause_keeps_arm_and_resumes_descent(monkeypatch):
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, _, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    timeline = types.SimpleNamespace(is_playing=lambda: False)
    bridge.litter_rake = types.SimpleNamespace(reset=lambda: pytest.fail("Pause 중 낙엽 초기화"),
                                              reset_path=lambda: None)
    monkeypatch.setattr(bridge_mod.omni.timeline, "get_timeline_interface", lambda: timeline)
    bridge.arm_state = "POSITIONING"
    bridge.force_descend_active = True
    bridge.force_descend_elapsed = .3
    bridge.last_update_t = 1.
    before = bridge.arm_cur.copy()
    bridge._on_update(None)
    assert bridge.ready and bridge.arm_state == "POSITIONING"
    np.testing.assert_array_equal(bridge.arm_cur, before)
    assert bridge.force_descend_elapsed == .3
    timeline.is_playing = lambda: True
    bridge._on_update(None)
    assert bridge.force_descend_elapsed == pytest.approx(.32)


def test_command_batch_reaches_arm_and_stops_on_idle(monkeypatch):
    """주행 명령 뒤의 POSITION을 같은 프레임에 처리하고 빈 큐는 한 번만 조회한다."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, _, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    bridge.surface = lambda x, y: 0.
    reverse = types.SimpleNamespace(
        linear=types.SimpleNamespace(x=-.2, y=0.), angular=types.SimpleNamespace(z=0.)
    )
    position = types.SimpleNamespace(data='{"cmd":"POSITION","target_base_xyz":[0.76,0,-0.5]}')
    pending = [(bridge._on_cmd_vel, reverse)] * 3 + [
        (bridge._on_arm_cmd, position), (bridge._on_cmd_vel, reverse)
    ]
    calls = []

    def spin_once(node, timeout_sec):
        assert node is bridge.node and timeout_sec == 0.
        calls.append(None)
        if pending:
            callback, msg = pending.pop(0)
            callback(msg)

    monkeypatch.setattr(sys.modules["rclpy"], "spin_once", spin_once)
    monkeypatch.setattr(bridge_mod, "time", types.SimpleNamespace(monotonic=lambda: 1., perf_counter=lambda: 1.))
    bridge._on_update(None)
    assert bridge.arm_state == "POSITIONING" and not bridge.cmd_vel.any()
    assert not pending and len(calls) == 6
    bridge._on_update(None)
    assert len(calls) == 7


@pytest.mark.parametrize("fps", [5, 10, 20])
def test_command_batch_with_20hz_velocity(monkeypatch, fps):
    """20 Hz 주행 중 한 번 들어온 팔 명령을 해당 업데이트에서 처리한다."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, _, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    bridge.surface = lambda x, y: 0.
    velocity = types.SimpleNamespace(
        linear=types.SimpleNamespace(x=.2, y=0.), angular=types.SimpleNamespace(z=0.)
    )
    position = types.SimpleNamespace(data='{"cmd":"POSITION","target_base_xyz":[0.76,0,-0.5]}')
    pending = []
    now = 1.

    def spin_once(node, timeout_sec):
        nonlocal now
        now += .0002
        if pending:
            callback, msg = pending.pop(0)
            callback(msg)

    monkeypatch.setattr(sys.modules["rclpy"], "spin_once", spin_once)
    monkeypatch.setattr(bridge_mod, "time", types.SimpleNamespace(monotonic=lambda: now, perf_counter=lambda: now))
    for frame in range(fps):
        now = 1. + frame / fps
        pending.extend([(bridge._on_cmd_vel, velocity)] * (20 // fps))
        if frame == fps - 1:
            pending.append((bridge._on_arm_cmd, position))
        bridge._on_update(None)
        assert not pending
    assert bridge.arm_state == "POSITIONING" and not bridge.cmd_vel.any()


@pytest.mark.parametrize("cost, expected", [(0., 8), (.00075, 3), (.003, 1)])
def test_command_batch_bounds_and_resume(monkeypatch, cost, expected):
    """지속 유입에도 횟수 또는 시간 한도에서 중단하고 다음 프레임에 처리를 재개한다."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, _, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    calls = []

    def clock():
        return 1. + len(calls) * cost

    monkeypatch.setattr(bridge_mod, "time", types.SimpleNamespace(monotonic=clock, perf_counter=clock))

    def spin_once(node, timeout_sec):
        assert timeout_sec == 0.
        calls.append(None)
        bridge._on_arm_cmd(types.SimpleNamespace(data='{"cmd":"HOLD"}'))

    monkeypatch.setattr(sys.modules["rclpy"], "spin_once", spin_once)
    for frame in (1, 2):
        bridge._on_update(None)
        assert len(calls) == frame * expected
        assert bridge.arm_state == "STOWED"


def test_stop_discards_pending_ros_commands(monkeypatch):
    """Stop 전 대기 명령은 폐기하고 기립 후 새 구독에서만 명령을 받는다."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, _, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    monkeypatch.setitem(sys.modules, "geometry_msgs.msg", types.SimpleNamespace(Twist=object))
    queues = {}

    def subscribe(msg_type, topic, callback, qos):
        assert topic not in queues
        queues[topic] = (callback, [])
        return topic

    def spin_once(node, timeout_sec):
        for callback, pending in queues.values():
            if pending:
                callback(pending.pop(0))
                break

    monkeypatch.setattr(sys.modules["rclpy"], "spin_once", spin_once)
    bridge.node = types.SimpleNamespace(create_subscription=subscribe, destroy_subscription=queues.pop)
    bridge._command_qos = object()
    position = types.SimpleNamespace(data='{"cmd":"POSITION","target_base_xyz":[0.76,0,-0.5]}')
    reverse = types.SimpleNamespace(
        linear=types.SimpleNamespace(x=-.2, y=0.), angular=types.SimpleNamespace(z=0.)
    )
    bridge._on_update(None)
    for _ in range(2):
        queues["/excavate/arm_command"][1].append(position)
        queues["/cmd_vel"][1].append(reverse)
        bridge._on_stop(None)
        bridge._on_update(None)
        assert not queues
        bridge._on_physics_step(bridge.physics_dt)
        _step_bridge_updates(bridge, 3)
        assert bridge.arm_state == "STOWED" and not bridge.cmd_vel.any()
        assert set(queues) == {"/excavate/arm_command", "/cmd_vel"}

    queues["/cmd_vel"][1].append(reverse)
    _step_bridge_updates(bridge, 1)
    assert bridge.cmd_vel[0] == pytest.approx(-.2)
    queues["/excavate/arm_command"][1].append(position)
    queues["/cmd_vel"][1].append(reverse)
    _step_bridge_updates(bridge, 2)
    assert bridge.arm_state == "POSITIONING" and not bridge.cmd_vel.any()


@pytest.mark.parametrize("heading", [math.radians(-72), math.radians(175)])
def test_local_demo_approaches_drags_and_stows(monkeypatch, heading):
    """두 출발 방향에서 이상적인 속도 추종과 모의 접촉을 사용해 Play 한 회를 확인한다."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    from runtime.litter_demo import LitterDemo

    bridge, loco, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    bridge._command_qos = object()
    target = {"id": "Ember_00", "x": 2.65 * math.cos(heading), "y": 2.65 * math.sin(heading), "z": 0.}
    bridge.local_demo = LitterDemo(target)
    pile = types.SimpleNamespace(ember=types.SimpleNamespace(GetName=lambda: target["id"]), exposed=False)
    bridge.litter_rake = types.SimpleNamespace(piles=[pile], reset_path=lambda: None, reset=lambda: None)
    bridge._read_rake_forces = lambda: (True, 12., 0.)
    robot = loco.robot
    robot.pos[:] = [0., 0., .55]
    yaw = heading + .12
    dt = .02
    phases = []
    for _ in range(1500):
        yaw += bridge.cmd_vel[2] * dt
        robot.quat[:] = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
        robot.lin_vel[:2] = bridge.cmd_vel[0] * np.array([math.cos(yaw), math.sin(yaw)])
        robot.pos += robot.lin_vel * dt
        bridge._on_physics_step(dt)
        bridge._on_update(None)
        phase = bridge.local_demo.phase
        if not phases or phase != phases[-1]:
            phases.append(phase)
        if phase == "DONE":
            break
    assert phases == ["READY", "APPROACH", "POSITIONING", "DIGGING", "RETRACTING", "DONE"]
    assert bridge.local_demo.fsm.dragged_distance_m >= .50
    assert bridge.arm_state == "STOWED" and not bridge.cmd_vel.any()
    assert bridge._arm_sub is None and bridge._vel_sub is None
    bridge._on_stop(None)
    assert bridge.local_demo.phase == "READY" and bridge.demo_dt == 0.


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


def test_smooth_best5_spawn_scan_and_forward(monkeypatch):
    """Smooth의 시작 방향과 높이맵으로 실제 Phase 5 가중치의 12축 출력을 확인한다."""
    mod, rl = _import_bridge(monkeypatch)
    folder = ISAAC_SIM_DIR / "postfire_world_refined_smooth_v2_low"
    bridge = mod.SpotArmExcavateBridge(folder, (-.0719, -4.9341), spawn_yaw=.8)
    monkeypatch.setattr(mod.Usd, "PrimRange", lambda root: [], raising=False)
    robots = types.ModuleType("isaacsim.robot.policy.examples.robots")

    def spawn(**kwargs):
        robot = _FakeRobot(kwargs["position"], kwargs["orientation"])
        return types.SimpleNamespace(robot=robot, post_reset=lambda: None)

    robots.SpotFlatTerrainPolicy = spawn
    monkeypatch.setitem(sys.modules, robots.__name__, robots)
    loco = bridge._create_locomotion(bridge.spawn)
    assert isinstance(loco, rl.SpotRLLocomotion)
    assert bridge.physics_dt * rl.DECIMATION == pytest.approx(.02)
    np.testing.assert_allclose(loco.robot.quat, bridge.spawn_q)
    xy = rl.scan_world_xy(bridge.spawn[:2], bridge.spawn_yaw)
    np.testing.assert_allclose(loco.ground_z_many(xy), [bridge.surface(*p) for p in xy])
    loco.default_pos = rl.default_joint_pos(loco.robot.dof_names)
    for _ in range(rl.DECIMATION):
        loco.forward(bridge.physics_dt, np.array([.3, 0., .1]))
    targets = np.asarray(loco.robot.applied_actions)
    assert targets.shape == (4, 12) and np.isfinite(targets).all()
    np.testing.assert_array_equal(targets[0], targets[-1])
    loco.post_reset()
    assert loco._counter == 0 and not loco.last_action.any()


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


def test_rake_sensor_frame_and_force_directions(monkeypatch):
    """Isaac Sim 5.1의 실수 힘과 월드 충격량을 실제 브리지 입력으로 전달한다."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, loco, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    frame = {"in_contact": True, "force": 40.0}

    class Sensor:
        def __init__(self, **kwargs):
            self.initialized = False

        def initialize(self):
            self.initialized = True

        def add_raw_contact_data_to_frame(self):
            assert self.initialized
            frame["contacts"] = []

        def get_current_frame(self):
            return frame

    monkeypatch.setitem(sys.modules, "isaacsim.sensors.physics", types.SimpleNamespace(ContactSensor=Sensor))
    bridge._init_contact_sensor()
    assert bridge.contact_sensor_available and "contacts" in frame
    frame["contacts"] = [{"impulse": [0., 0., .2]}]
    assert bridge._read_rake_forces() == pytest.approx((True, 40., 0.))
    # 차체가 월드 Y축을 향할 때 월드 X축 충격량은 횡방향이다.
    loco.robot.quat[:] = [math.sqrt(.5), 0., 0., math.sqrt(.5)]
    frame["contacts"] = [{"impulse": [.2, 0., 0.]}]
    assert bridge._read_rake_forces() == pytest.approx((True, 0., 0.))
    frame["contacts"] = [{"impulse": [0., -.12, .16]}]
    assert bridge._read_rake_forces() == pytest.approx((True, 32., 24.))
    frame["contacts"] = [
        {"body0": "/World/RakePhysicsCollider", "impulse": [0., .06, .08]},
        {"body1": "/World/RakePhysicsCollider", "impulse": [0., -.06, -.08]},
    ]
    assert bridge._read_rake_forces() == pytest.approx((True, 32., 24.))
    frame["in_contact"] = False
    assert bridge._read_rake_forces() == (False, 0., 0.)


def test_rake_scalar_without_direction_and_sensor_recovery(monkeypatch, capsys):
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, _, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    frame = {"in_contact": True, "force": 40.}
    bridge.contact_sensor_available = True
    bridge.rake_contact_sensor = types.SimpleNamespace(get_current_frame=lambda: frame)
    bridge.arm_state = "POSITIONING"
    bridge.force_descend_active = True
    _step_bridge_updates(bridge, 2)
    assert bridge.arm_state == "POSITIONING"
    assert bridge.last_sensor_force_n == 40.
    assert capsys.readouterr().out.count("40.0 N") == 1
    frame["contacts"] = [{"impulse": [0., 0., float("nan")]}]
    assert bridge._read_rake_forces()[1:] == (0., 0.)
    frame["contacts"] = [{"impulse": [0., 0., .2]}]
    _step_bridge_updates(bridge, 1)
    assert bridge.arm_state == "PLANTED"
    assert bridge.arm_status_pub.messages[-1]["force_z_n"] > 0.
    bridge._on_stop(None)
    assert bridge.last_sensor_force_n == 0.


def test_horizontal_sensor_load_does_not_plant_and_stops_drag(monkeypatch):
    """견인축 저항만 있는 경우 접지 임계값과 장애물 임계값을 구분한다."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, _, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    frame = {"in_contact": True, "force": 180., "contacts": [{"impulse": [-.9, 0., 0.]}]}
    bridge.contact_sensor_available = True
    bridge.rake_contact_sensor = types.SimpleNamespace(get_current_frame=lambda: frame)
    bridge.arm_state = "POSITIONING"
    bridge.force_descend_active = True
    _step_bridge_updates(bridge, 5)
    assert bridge.arm_state == "POSITIONING"
    assert bridge.last_fz == 0. and bridge.last_fx > bridge_mod.FORCE_OBSTRUCT_X_N
    frame.update(force=12., contacts=[{"impulse": [0., 0., .06]}])
    _step_bridge_updates(bridge, 1)
    assert bridge.arm_state == "PLANTED"
    bridge._on_arm_cmd(types.SimpleNamespace(data='{"cmd":"HOLD"}'))
    frame.update(force=180., contacts=[{"impulse": [-.9, 0., 0.]}])
    _step_bridge_updates(bridge, 5)
    assert bridge.arm_state == "OBSTRUCTED" and not bridge.force_hold_active


def test_tip_gap_pairs_each_tooth_with_its_ground(monkeypatch):
    """다른 이빨의 지면 높이를 섞거나 이전 프레임 간격을 재사용하지 않는다."""
    bridge_mod, _ = _import_bridge(monkeypatch)
    bridge = bridge_mod.SpotArmExcavateBridge()
    bridge.rake_root_path = "/TestRake"
    prim = types.SimpleNamespace(IsValid=lambda: True)
    stage = types.SimpleNamespace(GetPrimAtPath=lambda path: prim)
    context = types.SimpleNamespace(get_stage=lambda: stage)
    monkeypatch.setattr(bridge_mod.omni.usd, "get_context", lambda: context)
    transform = types.SimpleNamespace(Transform=lambda point: (point[0], point[1], 1. + point[1]))
    xform = types.SimpleNamespace(ComputeLocalToWorldTransform=lambda time: transform)
    monkeypatch.setattr(bridge_mod.UsdGeom, "Xformable", lambda prim: xform, raising=False)
    bridge.surface = lambda x, y: 1. + y - (.015 if y > .1 else .05)
    assert bridge._read_rake_forces() == (False, 0., 0.)
    assert bridge.tip_clearance == pytest.approx(.015)
    assert bridge.last_tip_z - bridge.last_terrain_z == pytest.approx(.015)
    bridge.surface = lambda x, y: None
    assert bridge._read_rake_forces() == (False, 0., 0.)
    assert bridge.tip_clearance is None


def _finish_hover(bridge):
    for _ in range(100):
        _step_bridge_updates(bridge, 1)
        if not bridge.phase_waypoints:
            return
    pytest.fail("호버 목표 도달 실패")


@pytest.mark.parametrize("roll,pitch", [(0, 0), (0, -10), (0, -20), (0, 10), (0, 20), (-15, 0), (15, 0), (12, -17)])
def test_slope_vertical_descent(monkeypatch, roll, pitch):
    """PC B 입력으로 경사면 접지점을 복원하고 차체 이동 후에도 월드 수직 경로를 유지한다."""
    monkeypatch.syspath_prepend(str(MISSION_SRC_DIR))
    from ember_mission.excavation_core import map_point_to_base_link

    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, loco, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    r, p, yaw = np.radians([roll, pitch, 63])
    cr, cp, cy = np.cos([r, p, yaw])
    sr, sp, sy = np.sin([r, p, yaw])
    heading = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    rotation = (heading @ [[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]
                @ [[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    a, b, c = np.cos(np.array([r, p, yaw]) / 2)
    d, e, f = np.sin(np.array([r, p, yaw]) / 2)
    robot = loco.robot
    robot.quat = np.array([a*b*c + d*e*f, d*b*c - a*e*f, a*e*c + d*b*f, a*b*f - d*e*c])
    robot.pos = np.array([3., -2., 1.72])
    normal = rotation[:, 2]
    origin = robot.pos.copy()
    bridge.surface = lambda x, y: 1.2 - normal[:2] @ ([x, y] - origin[:2]) / normal[2]
    ember = origin + heading @ [.78, .13, 0]
    ember[2] = bridge.surface(*ember[:2])
    raw = map_point_to_base_link(ember, *origin, yaw)
    expected = ember + heading @ [.14, 0, 0]
    expected[2] = bridge.surface(*expected[:2]) + .08
    bridge._on_arm_cmd(types.SimpleNamespace(data=json.dumps({"cmd": "POSITION", "target_base_xyz": raw})))

    def check_target(height):
        world = robot.pos + rotation @ bridge.cur_target_base_xyz
        np.testing.assert_allclose(world, expected + [0, 0, height], atol=1e-9)

    check_target(.44)
    _finish_hover(bridge)
    robot.pos += [.01, -.015, .025]
    for step in range(1, 94):
        bridge._step_descent(.02, False, 0.)
        check_target(max(0., .44 - step * .02 * .24))
    assert bridge.arm_state == "POSITIONING"
    bridge.tip_clearance = .09
    for _ in range(20):
        bridge._step_descent(.02, False, 0.)
    check_target(-.08)
    assert bridge.arm_state == "POSITIONING"

    # 차체가 수평으로 복귀해도 지면 아래로 추가 하강하지 않는다.
    rotation = heading
    original_quat = robot.quat
    robot.quat = np.array([c, 0., 0., f])
    bridge._step_descent(.02, False, 0.)
    check_target(-.08)
    robot.quat = original_quat
    bridge._step_descent(.02, False, 0.)
    targets = []
    solve = bridge_mod._solve_2link_ik

    def record_lift(xyz, pitch_rad):
        targets.append(xyz)
        return solve(xyz, pitch_rad)

    monkeypatch.setattr(bridge_mod, "_solve_2link_ik", record_lift)
    bridge._on_arm_cmd(types.SimpleNamespace(data='{"cmd":"RETRACT"}'))
    world_up = np.array([-sp, cp * sr, cp * cr])
    assert robot.pos[2] + world_up @ targets[0] == pytest.approx(expected[2] - .08 + .30)


@pytest.mark.parametrize("depth", [.05, .15])
def test_position_fallback_plant_without_contact_sensor(monkeypatch, depth):
    """센서가 없어도 목표·관절·실제 끝단 거리 조건을 모두 충족한 뒤에만 접지한다."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, _loco, _meta = _make_bridge_with_best5(bridge_mod, rl_mod)
    bridge.surface = lambda x, y: 0.
    bridge._on_arm_cmd(types.SimpleNamespace(
        data=json.dumps({"cmd": "POSITION", "target_base_xyz": [0.76, 0.0, -0.50], "dig_depth_m": depth})
    ))
    body_z, _ = bridge._robot_body_z_and_pitch()

    def no_force():
        bridge.tip_clearance = bridge.cur_target_base_xyz[2] + body_z
        return False, 0., 0.

    _finish_hover(bridge)
    _step_bridge_updates(bridge, 75, force_fn=no_force)
    assert bridge.force_descend_elapsed == pytest.approx(1.5)
    assert bridge.arm_state == "POSITIONING"
    assert bridge.cur_target_base_xyz[2] - bridge.fallback_plant_z == pytest.approx(.08)
    _step_bridge_updates(bridge, 17)
    assert bridge.arm_state == "POSITIONING"
    _step_bridge_updates(bridge, 30)
    assert bridge.arm_state == "PLANTED" and not bridge.force_descend_active
    assert 0 <= bridge.tip_clearance <= .02


def test_late_frame_cannot_report_success_after_deadline(monkeypatch):
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    bridge, _, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    bridge.arm_state = "POSITIONING"
    bridge.force_descend_active = True
    bridge.force_descend_elapsed = 2.6
    bridge.last_update_t = bridge_mod.time.monotonic() - .5
    bridge._read_rake_forces = lambda: (True, 40., 0.)
    bridge._on_update(None)
    assert bridge.arm_state == "OBSTRUCTED"
    assert not bridge.arm_status_pub.messages[-1]["contact"]


@pytest.mark.parametrize("gap", [None, .021, float("nan"), .01])
def test_failed_plant_stops_and_retracts(monkeypatch, gap):
    """지면 미확인, 거리 초과 또는 관절 추종 실패 시 PC B가 견인 없이 회수한다."""
    bridge_mod, rl_mod = _import_bridge(monkeypatch)
    monkeypatch.syspath_prepend(str(MISSION_SRC_DIR))
    from ember_mission.excavation_core import ExcavationConfig, ExcavationFSM, RobotSnapshot

    bridge, _, _ = _make_bridge_with_best5(bridge_mod, rl_mod)
    fsm = ExcavationFSM(ExcavationConfig())
    snap = RobotSnapshot(0., 0., .52, 0., 0., 0., 0., 2., "STOWED")
    assert fsm.start((.76, 0., 0.), .05, .50, 15., snap) is None
    bridge._on_arm_cmd(types.SimpleNamespace(data='{"cmd":"POSITION","target_base_xyz":[0.76,0,-0.52]}'))
    _finish_hover(bridge)
    if gap == .01:
        monkeypatch.setattr(bridge_mod, "ARM_SLEW_RATE_RAD_S", 0.)
    bridge.tip_clearance = gap
    _step_bridge_updates(bridge, 149, force_fn=lambda: (False, 0., 0.))
    assert bridge.arm_state == "POSITIONING"
    _step_bridge_updates(bridge, 1)
    assert bridge.arm_state == "OBSTRUCTED" and not bridge.force_descend_active
    assert not any(msg["contact"] for msg in bridge.arm_status_pub.messages)
    bridge._on_arm_cmd(types.SimpleNamespace(data='{"cmd":"HOLD"}'))
    assert not bridge.force_hold_active
    bridge._on_cmd_vel(types.SimpleNamespace(
        linear=types.SimpleNamespace(x=-.15, y=0.), angular=types.SimpleNamespace(z=0.)))
    assert bridge.cmd_vel[0] == 0.
    monkeypatch.setattr(bridge_mod, "ARM_SLEW_RATE_RAD_S", 2.5)
    sent = False
    for _ in range(200):
        snap.arm_state = bridge.arm_status_pub.messages[-1]["state"]
        out = fsm.step(.02, snap)
        assert out.cmd_vel_x == 0. and out.arm_cmd != "HOLD"
        if out.arm_cmd == "RETRACT" and not sent:
            bridge._on_arm_cmd(types.SimpleNamespace(data='{"cmd":"RETRACT"}'))
            sent = True
        if out.done:
            break
        _step_bridge_updates(bridge, 1)
    assert sent and out.done and not out.success and out.error_code == "OBSTRUCTION"
    assert bridge.arm_state == "STOWED"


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
