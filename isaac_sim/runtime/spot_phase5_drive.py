"""Isaac Sim 5.1에서 접힌 팔 Spot을 배치하고 PC B의 /cmd_vel로 5단계 정책을 실행한다.
curriculum/env_cfg.py의 235차원 관측과 12축 위치 목표를 물리 200 Hz, 정책 50 Hz로 연결한다.
충돌 지형만 열린 Stop 상태에서 Script Editor로 실행하고 setup_sensor_graph.py 실행 후 Play한다.
기본 보행·굴착 브리지와 동시에 실행하지 않는다. 접힌 팔은 고정 형상이다.
"""
import asyncio
import builtins
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

# Script Editor에서는 __file__이 임시 파일을 가리킬 수 있다.
RL = Path.home() / "rokey3_ws/Fire_Digger/isaac_sim/rl"
MODEL = RL / ".assets/spot_stowed.usda"
POLICY = RL / "checkpoints/curriculum_phase5_actor_235.pt"
ROOT = "/World/Spot"
SPAWN_XY = (0., 0.)
DT = 1 / 200
RENDER_STEPS = globals().get("PHASE5_RENDER_STEPS", 4)
TIMEOUT = 0.5
GRID = np.stack(np.meshgrid(np.arange(-8, 9), np.arange(-5, 6), indexing="xy"), -1).reshape(-1, 2) * .1
REST = dict(zip((f"{leg}_{axis}" for axis in ("hx", "hy", "kn") for leg in ("fl", "fr", "hl", "hr")),
                [.1, -.1, .1, -.1, .9, .9, 1.1, 1.1, -1.5, -1.5, -1.5, -1.5]))


def rotation(q):
    """몸체에서 월드로의 회전. Isaac Sim 쿼터니언은 wxyz 순서다."""
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def ground(query, x, y, top):
    # 가장 가까운 충돌만 쓰면 몸통과 접힌 팔이 지면으로 보인다.
    highest = -math.inf

    def collect(hit):
        nonlocal highest
        path = str(hit.collision)
        if path != ROOT and not path.startswith(ROOT + "/"):
            highest = max(highest, float(hit.position[2]))
        return True

    query.raycast_all((float(x), float(y), float(top)), (0., 0., -1.), 50., collect)
    return highest


def scan(query, pos, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    points = GRID @ np.array([[c, s], [-s, c]]) + pos[:2]
    heights = np.array([ground(query, x, y, pos[2] + 20.) for x, y in points])
    if not np.isfinite(heights[93]):
        raise RuntimeError("몸체 아래 충돌 지형 없음")
    # Isaac Lab 미교차 광선은 +inf 높이이므로 관측 하한으로 처리한다.
    return np.where(np.isfinite(heights), np.clip(pos[2] - heights - .5, -1., 1.), -1.)


class Phase5Drive:
    def __init__(self, spawn_xy=SPAWN_XY):
        self.spawn_xy = spawn_xy
        self.ready = False
        self.subscription = None
        self.spot = self.node = self.world = self.events = None
        self.cmd = np.zeros(3)
        self.last_rx = -math.inf
        self.action = np.zeros(12, dtype=np.float32)
        self.tick = 0
        self.failed = False
        self.sample_time = None

    def receive(self, msg):
        values = [msg.linear.x, msg.linear.y, msg.angular.z]
        if np.isfinite(values).all():
            self.cmd[:] = np.clip(values, [-.5, -.3, -.8], [.8, .3, .8])
        else:
            self.cmd.fill(0)
        self.last_rx = time.monotonic()

    async def setup(self):
        import omni.physx
        import omni.timeline
        import omni.usd
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.core.utils.types import ArticulationAction

        timeline = omni.timeline.get_timeline_interface()
        stage = omni.usd.get_context().get_stage()
        if not timeline.is_stopped() or stage.GetPrimAtPath(ROOT):
            raise RuntimeError("Stop 후 기존 Spot이 없는 지형 장면을 여세요.")
        if not MODEL.is_file():
            raise FileNotFoundError(MODEL)
        self.actor = torch.jit.load(str(POLICY), map_location="cpu").eval()
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("fire_digger_phase5_drive")
        if self.node.context.get_domain_id() != 116:
            raise RuntimeError("ROS_DOMAIN_ID=116 환경에서 Isaac Sim을 시작하세요.")
        self.spin = rclpy.spin_once
        self.twist = Twist
        self.qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.control = ArticulationAction
        self.flush = omni.physx.get_physx_simulation_interface().flush_changes
        self.query = omni.physx.get_physx_scene_query_interface()
        World.clear_instance()
        self.world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=RENDER_STEPS*DT)
        await self.world.initialize_simulation_context_async()
        add_reference_to_stage(str(MODEL), ROOT)
        robot = SingleArticulation(prim_path=ROOT, name="Spot", position=np.array([*self.spawn_xy, 5.]))
        self.spot = SimpleNamespace(robot=robot)
        self.events = timeline.get_timeline_event_stream().create_subscription_to_pop(self.timeline_event)
        self.world.add_physics_callback("phase5_drive", callback_fn=self.step)
        print("[Phase5] Spot 배치 완료. setup_sensor_graph.py 실행 후 Play")

    def timeline_event(self, event):
        import omni.timeline
        if event.type in (int(omni.timeline.TimelineEventType.STOP), int(omni.timeline.TimelineEventType.PAUSE)):
            if self.subscription is not None:
                self.node.destroy_subscription(self.subscription)
                self.subscription = None
            self.sample_time = None
            self.last_rx = -math.inf
            if event.type == int(omni.timeline.TimelineEventType.STOP):
                self.ready = self.failed = False

    def initialize(self):
        robot = self.spot.robot
        robot.initialize()
        names = robot.dof_names
        if len(names) != 12 or set(names) != REST.keys():
            raise RuntimeError(f"Spot 관절 불일치 {names}")
        # 학습도 동일 USD의 PhysX 순서 전체를 사용한다. 기준각만 이름별로 대응한다.
        self.rest = np.array([REST[name] for name in names], dtype=np.float32)
        z = ground(self.query, *self.spawn_xy, 20.)
        if not math.isfinite(z):
            raise RuntimeError("시작 위치에 충돌 지형 없음")
        robot.set_world_pose(np.array([*self.spawn_xy, z + .55]), np.array([1., 0., 0., 0.]))
        robot.set_linear_velocity(np.zeros(3))
        robot.set_angular_velocity(np.zeros(3))
        robot.set_joint_positions(self.rest)
        robot.set_joint_velocities(np.zeros(12))
        controller = robot.get_articulation_controller()
        controller.set_effort_modes("force")
        self.flush()
        controller.switch_control_mode("position")
        controller.set_gains(np.full(12, 95., np.float32), np.full(12, 2.5, np.float32))
        limits = controller.get_max_efforts().copy()
        limits[[not n.endswith("_kn") for n in names]] = 80.
        controller.set_max_efforts(limits)
        self.action.fill(0)
        self.tick = 0
        self.ready = True
        print("[Phase5] 관절 순서", names)

    @torch.inference_mode()
    def infer(self):
        robot = self.spot.robot
        pos, q = robot.get_world_pose()
        rot = rotation(q)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        now = time.monotonic()
        cmd = self.cmd if now - self.last_rx <= TIMEOUT else np.zeros(3)
        velocity = rot.T @ robot.get_linear_velocity()
        if self.sample_time is None:
            self.sample_time, self.sample_tick = now, self.tick
        elif now - self.sample_time >= 3.:
            rtf = (self.tick - self.sample_tick) * DT / (now - self.sample_time)
            print(f"[Phase5] RTF={rtf:.2f} · 전진 목표={cmd[0]:.2f} 실측={velocity[0]:.2f} m/s")
            self.sample_time, self.sample_tick = now, self.tick
        obs = np.concatenate((cmd, velocity, rot.T @ robot.get_angular_velocity(),
                              -rot[2], robot.get_joint_positions() - self.rest, robot.get_joint_velocities(),
                              self.action, scan(self.query, pos, yaw))).astype(np.float32)
        if obs.shape != (235,) or not np.isfinite(obs).all():
            raise ValueError("235차원 관측 오류")
        result = self.actor(torch.from_numpy(obs[None])).numpy()
        if result.shape != (1, 12) or not np.isfinite(result).all():
            raise ValueError("Actor 출력 오류")
        self.action[:] = result[0]
        self.target = self.rest + .2 * self.action

    def step(self, dt):
        if self.failed:
            return
        try:
            if not math.isclose(dt, DT, rel_tol=1e-5):
                raise RuntimeError(f"물리 간격 {dt}초, 0.005초 필요")
            if not self.ready:
                self.initialize()
            if self.subscription is None:
                self.subscription = self.node.create_subscription(self.twist, "/cmd_vel", self.receive, self.qos)
            if self.tick % 4 == 0:
                # 깊이 1인 /cmd_vel을 정책 입력 직전에만 읽는다.
                self.spin(self.node, timeout_sec=0.)
                self.infer()
            self.spot.robot.apply_action(self.control(joint_positions=self.target))
            self.tick += 1
        except Exception:
            self.failed = True
            self.ready = False
            import omni.timeline
            omni.timeline.get_timeline_interface().pause()
            raise

    def cleanup(self):
        self.ready = False
        self.spot = None
        if self.world and self.world.physics_callback_exists("phase5_drive"):
            self.world.remove_physics_callback("phase5_drive")
        if self.events is not None:
            self.events.unsubscribe()
            self.events = None
        if self.node is not None:
            self.node.destroy_node()
            self.node = None


async def start(spawn_xy=SPAWN_XY):
    import omni.usd
    if omni.usd.get_context().get_stage().GetPrimAtPath(ROOT):
        raise RuntimeError("기존 Spot을 교체하지 않습니다. 지형만 있는 장면에서 실행하세요.")
    previous = getattr(builtins, "_fire_digger_phase5_drive", None)
    if previous:
        previous.cleanup()
    drive = Phase5Drive(spawn_xy)
    builtins._fire_digger_phase5_drive = drive
    try:
        await drive.setup()
        return drive
    except Exception:
        drive.cleanup()
        raise


if __name__ == "__main__":
    asyncio.ensure_future(start())
