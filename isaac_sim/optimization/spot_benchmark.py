"""V1.1 실행기. Optimization_V1 맵에서 물리 준비 후 접힌 팔·갈퀴 Spot을 제어한다.
spot_phase5_drive의 관절 초기화·추론과 spot_rl_policy의 공식 Phase 5 가중치를 사용한다.
ROS 노드·센서·외부 명령 없이 물리 200 Hz, 정책 50 Hz로 달리고 구간별 CSV를 남긴다.
Isaac Sim Script Editor에서 Stop 상태로 실행한 뒤 사용자가 Play한다.
"""
import asyncio
import builtins
import csv
from datetime import datetime
import math
from pathlib import Path
import runpy
import time
import traceback
from types import SimpleNamespace

import numpy as np

OUTPUT = Path.home() / "Documents/Fire_Digger_공유/성능분석/Spot"
SIM = OUTPUT / "Optimization_V1"
MAP = SIM / "Optimization_V1.usda"
VIEW = "/World/SpotView"
MODEL = SIM / "rl/.assets/spot_stowed_rake_lower.usda"
CHECKPOINT = SIM / "rl/checkpoints/curriculum_phase5_best.pt"
SPAWN = (-8.0, 4.5)
DT = 0.005
COLUMNS = ("segment", "sim_s", "wall_s", "kit_fps", "rtf", "target_mps", "dx_m", "dy_m", "x_m", "y_m")


def phase(tick):
    # 각 구간은 물리 시간 기준이다. 전진 명령 직후 1초는 가속 구간으로 분리한다.
    if tick < 400:
        return "warmup", 0.0
    if tick < 2000:
        return "stand", 0.0
    if tick < 2200:
        return "accelerate", 0.25
    if tick < 3800:
        return "walk", 0.25
    if tick < 4200:
        return "settle", 0.0
    return "done", 0.0


def check_pose(pos, quat):
    if not np.isfinite(pos).all() or not np.isfinite(quat).all():
        raise ValueError("유효하지 않은 로봇 자세")
    dx, dy = pos[0] - SPAWN[0], pos[1] - SPAWN[1]
    if not (-0.5 <= dx <= 2.8 and abs(dy) <= 0.65):
        raise ValueError("시험 경로 이탈")
    if 1 - 2 * (quat[1]**2 + quat[2]**2) < 0.6:
        raise ValueError("차체 기울기 과다")


def interval(name, speed, start, end):
    t0, frame0, tick0, x0, y0 = start
    t1, frame1, tick1, x1, y1 = end
    wall = t1 - t0
    sim = (tick1 - tick0) * DT
    if wall <= 0 or sim <= 0 or frame1 <= frame0:
        raise ValueError("프레임 또는 시간 진행을 확인할 수 없습니다.")
    return dict(segment=name, sim_s=sim, wall_s=wall, kit_fps=(frame1-frame0)/wall,
                rtf=sim/wall, target_mps=speed, dx_m=x1-x0, dy_m=y1-y0, x_m=x1, y_m=y1)


class Trial:
    def __init__(self, drive, app, timeline, manager, same_stage):
        self.drive = drive
        self.app = app
        self.timeline = timeline
        self.manager = manager
        self.same_stage = same_stage
        self.callback_id = None
        self.finished = False
        self.current = None
        self.rows = []
        self.events = None

    def sample(self):
        d = self.drive
        pos, quat = d.spot.robot.get_world_pose()
        check_pose(pos, quat)
        point = (time.monotonic(), self.app.get_update_number(), d.tick, float(pos[0]), float(pos[1]))
        name, speed = phase(d.tick)
        if name != self.current:
            if self.current:
                stats = interval(self.current, self.speed, self.begin, point)
                self.rows.append(stats)
                print(f"[Spot 시험] {self.current} · {stats['kit_fps']:.2f} FPS · "
                      f"RTF {stats['rtf']:.3f} · Δx {stats['dx_m']:.2f} m", flush=True)
            self.current, self.speed, self.begin = name, speed, point
            if name != "done":
                print(f"[Spot 시험] {name} 시작 · 목표 {speed:.2f} m/s", flush=True)
        return name, speed

    def step(self, dt):
        if self.finished:
            return
        d = self.drive
        try:
            if not d.ready:
                if not self.same_stage():
                    self.finish("장면 변경", pause=False)
                    return
                if self.manager.get_physics_sim_view() is None:
                    return
            if not math.isclose(dt, DT, rel_tol=1e-5):
                raise RuntimeError(f"물리 간격 오류 {dt}초")
            if not d.ready:
                d.initialize()
            if d.tick % 4 == 0:
                if d.tick % 40 == 0:
                    name, speed = self.sample()
                    if name == "done":
                        self.finish("완료")
                        return
                    d.cmd[:] = (speed, 0, 0)
                d.last_rx = time.monotonic()
                d.infer()
            d.spot.robot.apply_action(d.control(joint_positions=d.target))
            d.tick += 1
        except Exception as exc:
            print(traceback.format_exc(), flush=True)
            self.finish(f"중단 · {exc}")

    def interrupted(self, event):
        if not self.finished:
            self.finish("사용자 중단", pause=False)

    def finish(self, reason, pause=True):
        if self.finished:
            return
        self.finished = True
        self.drive.cmd.fill(0)
        # PhysX 콜백 안에서 재생 상태를 바꾸거나 예외를 네이티브 호출자에 전달하지 않는다.
        asyncio.ensure_future(self.detach(pause))
        print(f"[Spot 시험] {reason}. 장면을 저장하지 마세요. 재시험은 새 Isaac Sim에서 진행하세요.", flush=True)
        if self.rows:
            suffix = "complete" if reason == "완료" else "partial"
            path = OUTPUT / (datetime.now().strftime("V1_1_%Y%m%d_%H%M%S_%f") + "_" + suffix + ".csv")
            try:
                with path.open("x", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=COLUMNS)
                    writer.writeheader()
                    writer.writerows(self.rows)
            except OSError as exc:
                print(f"[Spot 시험] CSV 기록 실패 · {exc}", flush=True)
                return
            print(f"[Spot 시험] {path}", flush=True)

    async def detach(self, pause):
        await self.app.next_update_async()
        if self.events:
            for event in self.events:
                event.unsubscribe()
            self.events = None
        if not self.same_stage():
            return
        if self.callback_id is not None:
            self.manager.deregister_callback(self.callback_id)
            self.callback_id = None
        if pause and self.timeline.is_playing():
            self.timeline.pause()


def validate_scene(stage, stopped):
    if not stopped or not stage or Path(stage.GetRootLayer().realPath).resolve() != MAP:
        raise RuntimeError(f"Stop 상태에서 V1 전용 맵을 여세요. {MAP}")
    if stage.GetRootLayer().customLayerData.get("fireDiggerVersion") != "Optimization_V1":
        raise RuntimeError("V1 버전 정보가 없습니다.")
    if not all(stage.GetPrimAtPath(p) for p in (VIEW, "/World/Spot/body/arm0_link_wr1/rake/tooth3")):
        raise RuntimeError("V1 카메라 또는 갈퀴 장착 Spot이 없습니다.")
    if any(stage.GetPrimAtPath(p) for p in ("/World/ROS_SensorGraph",
                                          "/World/ROS_AvoidDepthGraph", "/World/RakePhysicsCollider")):
        raise RuntimeError("기존 센서 또는 굴착기가 있습니다. 새 세션에서 V1만 실행하세요.")
    for prim in stage.Traverse():
        if prim.GetTypeName() in ("OmniGraph", "OmniGraphNode") or prim.GetName().startswith("ROS_"):
            raise RuntimeError(f"기존 그래프 발견 · {prim.GetPath()}")
    if any(getattr(builtins, key, None) is not None for key in (
            "_fire_digger_arm_bridge", "_fire_digger_phase5_drive")):
        raise RuntimeError("통합 드라이버가 있습니다. 별도 세션에서 실행하세요.")


async def prepare():
    import omni.kit.app
    import omni.physx
    import omni.timeline
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager
    from omni.kit.viewport.utility import get_active_viewport
    from isaacsim.core.utils.types import ArticulationAction
    from pxr import Usd

    context = omni.usd.get_context()
    stage = context.get_stage()
    timeline = omni.timeline.get_timeline_interface()
    validate_scene(stage, timeline.is_stopped())
    if World.instance() is not None:
        raise RuntimeError("기존 World는 유지합니다. 새 Isaac Sim 세션에서 V1만 열어 주세요.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    policy = runpy.run_path(str(SIM / "spot_rl_policy.py"))
    adapter = runpy.run_path(str(SIM / "runtime/spot_phase5_drive.py"))
    # setup, start, step에는 ROS 처리가 있으므로 호출하지 않는다.
    drive = adapter["Phase5Drive"](SPAWN)
    drive.actor, meta = policy["load_actor"](CHECKPOINT)
    if meta["phase"] != 5 or not MODEL.is_file():
        raise RuntimeError("공식 Phase 5 체크포인트와 팔 장착 USD가 필요합니다.")
    drive.control = ArticulationAction
    drive.flush = omni.physx.get_physx_simulation_interface().flush_changes
    drive.query = omni.physx.get_physx_scene_query_interface()
    stage_id = context.get_stage_id()
    drive.world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=4*DT)
    await drive.world.initialize_simulation_context_async()
    if stage_id != context.get_stage_id() or not timeline.is_stopped():
        raise RuntimeError("초기화 중 장면 또는 재생 상태 변경")
    validate_scene(stage, timeline.is_stopped())
    viewport = get_active_viewport()
    if viewport is not None:
        viewport.camera_path = VIEW
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        robot = SingleArticulation(prim_path=adapter["ROOT"], name="Spot")
    drive.spot = SimpleNamespace(robot=robot)
    trial = Trial(drive, omni.kit.app.get_app(), timeline, SimulationManager,
                  lambda: context.get_stage_id() == stage_id)
    events = timeline.get_timeline_event_stream()
    trial.events = [events.create_subscription_to_pop_by_type(int(kind), trial.interrupted)
                    for kind in (omni.timeline.TimelineEventType.STOP, omni.timeline.TimelineEventType.PAUSE)]
    # 5.1의 World 콜백은 물리 뷰가 생성되기 전 워밍업 단계에도 호출된다.
    trial.callback_id = SimulationManager.register_callback(trial.step, IsaacEvents.POST_PHYSICS_STEP)
    builtins._fire_digger_perf_trial = trial
    print("[Spot 시험] V1.1 준비 완료 · Play를 누르세요. 정지 8초, 전진 8초 후 감속하고 일시 정지합니다.", flush=True)


async def launch():
    try:
        await prepare()
    except Exception:
        print("[Spot 시험] 준비 실패 · Play를 누르지 마세요.\n" + traceback.format_exc(), flush=True)


if __name__ in ("<run_path>", "__main__"):
    task = getattr(builtins, "_fire_digger_perf_task", None)
    if task is None or task.done():
        builtins._fire_digger_perf_task = asyncio.ensure_future(launch())
    else:
        print("[Spot 시험] 이미 준비 중입니다.", flush=True)
