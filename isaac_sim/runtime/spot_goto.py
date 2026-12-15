"""Spot 좌표 이동: 지정한 map(= World) 좌표 (x, y[, yaw°])로 Spot을 차례대로 걸어가게 함. SpotFlatTerrainPolicy(RL 보행)에 [vx, vy, wz] 명령.
연동: spot_drive_test.py와 같은 정책·초기화 구조 (같은 /World/Spot 사용 → 실행 시 spot_drive_test 콜백을 정리). 속도는 INTERFACE_SPEC /cmd_vel 안전 범위 안.
사용: GOALS에 좌표를 적고 Script Editor 실행 → Play. 실행 중 추가: builtins._fire_digger_spot_goto.goto(x, y[, yaw_deg]) /
  .stop() (정지·목표 비움) / .status(). 넘어짐·맵 이탈·목표 시간 초과 감지, 목표마다 도착 오차·시간 로그.
클릭 이동: 뷰포트에서 Shift+왼쪽 클릭 → 카메라 광선과 바닥(z=CLICK_GROUND_Z) 교점을 목표로 (맵 ±(FLOOR_HALF_M-EDGE_STOP_M) 안만).
센서(카메라·/odom·/tf)는 setup_sensor_graph.py(ROBOT="spot")를 이 스크립트 다음에 실행해 붙인다.
"""
import asyncio
import builtins
import math

import carb
import numpy as np
import omni.timeline
import omni.usd
from pxr import Gf, UsdGeom
from isaacsim.core.api import World
from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy

# ---------------- 설정 ----------------
# 목표 좌표 (map 기준, m). (x, y) 또는 (x, y, yaw_deg) — yaw를 주면 도착 후 그 방향으로 돌아섬 (0°=+X, 90°=+Y)
GOALS = []                         # 예: [(3.0, 0.0), (3.0, 3.0, 90.0)]. 비우면 클릭·goto()로만 이동
CLICK_ENABLED = True               # 뷰포트 Shift+왼쪽 클릭 → 그 바닥 지점으로 이동
CLICK_REPLACE = True               # True: 새 클릭이 기존 목표를 대체 / False: 목표 뒤에 추가
CLICK_GROUND_Z = 0.0               # 바닥 높이 (m, BurntForestFloor.usd ForestFloor z=0)
SPOT_PATH = "/World/Spot"
SPAWN_XYZ = (0.0, 0.0, 0.8)        # 명세: odom 원점 = world 원점, yaw 0 에서 시작
PHYSICS_DT = 1.0 / 500.0           # 정책 학습 조건 (Isaac 예제와 동일)
RENDERING_DT = 10.0 / 500.0
FLOOR_HALF_M = 10.0                # 현재 지도 BurntForestFloor.usd ForestFloor: x·y −10~10m (20×20)
EDGE_STOP_M = 0.5                  # 맵 가장자리 0.5m 안쪽 목표만 허용, 넘으면 정지
FALL_HEIGHT_M = 0.25
FALL_TILT_DEG = 45.0
INIT_MAX_TRIES = 50

# 제어 (INTERFACE_SPEC /cmd_vel 1차 안전 범위: vx ≤ 0.8 m/s, |wz| ≤ 0.8 rad/s)
MAX_VX = 0.8                       # m/s
MAX_WZ = 0.8                       # rad/s
K_HEADING = 1.5                    # 방향 오차 → 회전속도 비례 이득
TURN_IN_PLACE_RAD = math.radians(35)   # 방향 오차가 이보다 크면 제자리 회전 먼저
SLOW_DOWN_M = 1.0                  # 목표 이 거리 안에서 감속
MIN_VX = 0.15                      # 감속 중 최저 전진 속도 (너무 작으면 정책이 제자리걸음)
ARRIVE_M = 0.3                     # 위치 도착 판정
ARRIVE_YAW_DEG = 5.0               # 최종 방향 도착 판정
GOAL_TIMEOUT_S = 60.0              # 목표 하나당 시간 제한 (sim 시간) → 넘으면 건너뜀
LOG_PERIOD_S = 1.0


def _yaw_from_wxyz(q):
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _tilt_deg_from_wxyz(q):
    w, x, y, z = q
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clip(v, lim):
    return max(-lim, min(lim, v))


def _ndc_to_ground(viewport_api, mouse_ndc, ground_z_m):
    """SceneView 마우스 NDC → 뷰포트 카메라 광선과 z=ground_z_m 평면의 교점 (map m). 바닥 못 맞히면 None."""
    uv, inside = viewport_api.map_ndc_to_texture(mouse_ndc)
    if inside is None:
        return None
    x, y = uv[0] * 2.0 - 1.0, uv[1] * 2.0 - 1.0              # 뷰포트 NDC [-1, 1]
    ndc_to_world = viewport_api.ndc_to_world
    a = ndc_to_world.Transform(Gf.Vec3d(x, y, -0.5))
    b = ndc_to_world.Transform(Gf.Vec3d(x, y, 0.5))
    d = b - a
    fwd = viewport_api.view.GetInverse().TransformDir(Gf.Vec3d(0, 0, -1))   # 카메라 전방 (world)
    if Gf.Dot(d, fwd) < 0:
        d = -d
    mpu = UsdGeom.GetStageMetersPerUnit(omni.usd.get_context().get_stage())
    gz = ground_z_m / mpu
    if abs(d[2]) < 1e-9:
        return None
    t = (gz - a[2]) / d[2]
    if t < 0:                                               # 바닥이 카메라 뒤 (하늘 클릭)
        return None
    p = a + d * t
    return p[0] * mpu, p[1] * mpu


class SpotGoto:
    def __init__(self):
        self.world = None
        self.spot = None
        self.ready = False
        self.halted = False            # 넘어짐·맵 이탈·초기화 실패 → 더 이상 움직이지 않음
        self.goals = []                # [(x, y, yaw_rad|None)]
        self.phase = "idle"            # idle | move | turn
        self.goal_t0 = 0.0
        self.t = 0.0
        self.next_log = 0.0
        self.pose = (0.0, 0.0, 0.0)
        self.cmd = np.zeros(3)
        self.results = []
        self.init_fail = 0
        self._tl_sub = None
        self._click_api = None
        self._click_view = None
        self._click_frame = None
        self._click_gesture = None
        for g in GOALS:
            self.goto(*g)

    # ---------- 사용자 명령 ----------
    def goto(self, x, y, yaw_deg=None):
        """목표 추가 (map 좌표 m, yaw는 도 단위·선택). 실행 중에도 호출 가능."""
        lim = FLOOR_HALF_M - EDGE_STOP_M
        if max(abs(x), abs(y)) > lim:
            print(f"[spot_goto] 거부: ({x}, {y})는 맵 범위 ±{lim}m 밖")
            return False
        self.goals.append((float(x), float(y), None if yaw_deg is None else math.radians(yaw_deg)))
        print(f"[spot_goto] 목표 추가 #{len(self.results) + len(self.goals)}: ({x:.2f}, {y:.2f})"
              + ("" if yaw_deg is None else f" yaw {yaw_deg:.0f}°") + f"  (대기 {len(self.goals)}개)")
        return True

    def stop(self):
        """정지하고 남은 목표를 모두 비움."""
        self.goals.clear()
        self.phase = "idle"
        print("[spot_goto] 정지 · 목표 비움")

    def status(self):
        x, y, yaw = self.pose
        print(f"[spot_goto] t={self.t:.1f}s pos=({x:.2f}, {y:.2f}) yaw={math.degrees(yaw):.1f}° "
              f"phase={self.phase} 남은 목표={[(g[0], g[1]) for g in self.goals]} halted={self.halted}")

    # ---------- 구성 ----------
    async def setup(self):
        stage = omni.usd.get_context().get_stage()
        if stage.GetPrimAtPath(SPOT_PATH):
            stage.RemovePrim(SPOT_PATH)
        World.clear_instance()
        self.world = World(stage_units_in_meters=1.0, physics_dt=PHYSICS_DT, rendering_dt=RENDERING_DT)
        await self.world.initialize_simulation_context_async()
        self.spot = SpotFlatTerrainPolicy(prim_path=SPOT_PATH, name="Spot", position=np.array(SPAWN_XYZ))
        self.world.add_physics_callback("spot_goto", callback_fn=self.on_physics_step)
        tl = omni.timeline.get_timeline_interface()
        self._tl_sub = tl.get_timeline_event_stream().create_subscription_to_pop_by_type(
            int(omni.timeline.TimelineEventType.PLAY), self._on_play)
        self._setup_click()
        print(f"[spot_goto] Spot 배치 완료 ({SPOT_PATH}). Play(▶)를 누르세요. "
              f"이동: 뷰포트 Shift+왼쪽 클릭 또는 builtins._fire_digger_spot_goto.goto(x, y[, yaw_deg])")

    def _setup_click(self):
        if not CLICK_ENABLED:
            return
        try:
            from omni.kit.viewport.utility import get_active_viewport_window
            from omni.ui import scene as sc
        except ImportError as e:
            print(f"[spot_goto] 클릭 이동 비활성: {e}")
            return
        vw = get_active_viewport_window()
        if vw is None:
            print("[spot_goto] 클릭 이동 비활성: 활성 뷰포트 없음")
            return
        api = vw.viewport_api

        class _NoPrevent(sc.GestureManager):           # 카메라 조작·선택 제스처와 같이 동작
            def can_be_prevented(self, gesture):
                return False

        def on_click(sender):
            p = _ndc_to_ground(api, sender.gesture_payload.mouse, CLICK_GROUND_Z)
            if p is None:
                print("[spot_goto] 클릭: 바닥을 찾지 못함 (하늘·뷰포트 밖)")
                return
            print(f"[spot_goto] 클릭 → ({p[0]:.2f}, {p[1]:.2f})")
            if CLICK_REPLACE and self.goals:
                self.stop()
            self.goto(p[0], p[1])

        self._click_gesture = sc.ClickGesture(on_ended_fn=on_click, mouse_button=0,
                                              modifiers=carb.input.KEYBOARD_MODIFIER_FLAG_SHIFT,
                                              manager=_NoPrevent())
        self._click_frame = vw.get_frame("fire_digger_spot_goto_click")
        self._click_frame.clear()
        with self._click_frame:
            self._click_view = sc.SceneView()
            with self._click_view.scene:
                sc.Screen(gesture=[self._click_gesture])
        api.add_scene_view(self._click_view)
        self._click_api = api
        print(f"[spot_goto] 클릭 이동 켜짐: 뷰포트 Shift+왼쪽 클릭 (범위 ±{FLOOR_HALF_M - EDGE_STOP_M}m, "
              f"{'새 클릭이 목표 대체' if CLICK_REPLACE else '목표 뒤에 추가'})")

    def cleanup(self):
        if self.world is not None and self.world.physics_callback_exists("spot_goto"):
            self.world.remove_physics_callback("spot_goto")
        self._tl_sub = None
        if self._click_api is not None and self._click_view is not None:
            self._click_api.remove_scene_view(self._click_view)
        if self._click_frame is not None:
            self._click_frame.clear()
        self._click_api = self._click_view = self._click_frame = self._click_gesture = None

    def _on_play(self, _event):
        self.ready = False
        self.init_fail = 0

    # ---------- 제어 ----------
    def _finish_goal(self, ok, reason=""):
        gx, gy, gyaw = self.goals.pop(0)
        x, y, yaw = self.pose
        res = {"goal": (gx, gy), "ok": ok, "pos_err_m": round(math.hypot(gx - x, gy - y), 3),
               "yaw_err_deg": None if gyaw is None else round(math.degrees(abs(_wrap(gyaw - yaw))), 1),
               "time_s": round(self.t - self.goal_t0, 1), "reason": reason}
        self.results.append(res)
        print(f"[spot_goto] {'도착' if ok else '실패'} #{len(self.results)} ({gx:.2f}, {gy:.2f}) "
              f"위치오차 {res['pos_err_m']}m"
              + ("" if res["yaw_err_deg"] is None else f" 방향오차 {res['yaw_err_deg']}°")
              + f" {res['time_s']}s {reason}")
        self.phase = "idle"
        if not self.goals:
            self._summary()

    def _goal_cmd(self):
        if not self.goals:
            return np.zeros(3)
        x, y, yaw = self.pose
        gx, gy, gyaw = self.goals[0]
        if self.phase == "idle":
            self.phase = "move"
            self.goal_t0 = self.t
            print(f"[spot_goto] 출발 → ({gx:.2f}, {gy:.2f}) 거리 {math.hypot(gx - x, gy - y):.2f}m")
        if self.t - self.goal_t0 > GOAL_TIMEOUT_S:
            self._finish_goal(False, f"시간 초과 {GOAL_TIMEOUT_S:.0f}s")
            return np.zeros(3)

        dist = math.hypot(gx - x, gy - y)
        if self.phase == "move":
            if dist < ARRIVE_M:
                if gyaw is None:
                    self._finish_goal(True)
                    return np.zeros(3)
                self.phase = "turn"
            else:
                err = _wrap(math.atan2(gy - y, gx - x) - yaw)
                wz = _clip(K_HEADING * err, MAX_WZ)
                if abs(err) > TURN_IN_PLACE_RAD:
                    return np.array([0.0, 0.0, wz])          # 방향부터 맞춤
                vx = MAX_VX * min(1.0, dist / SLOW_DOWN_M) * math.cos(err)
                return np.array([max(MIN_VX, vx), 0.0, wz])
        # turn: 최종 방향 맞추기
        err = _wrap(gyaw - yaw)
        if abs(err) < math.radians(ARRIVE_YAW_DEG):
            self._finish_goal(True)
            return np.zeros(3)
        wz = _clip(K_HEADING * err, MAX_WZ)
        if abs(wz) < 0.2:
            wz = math.copysign(0.2, wz)                       # 너무 느리면 정책이 회전 못 함
        return np.array([0.0, 0.0, wz])

    def on_physics_step(self, step_size):
        if not self.ready:
            if self.halted:
                return
            try:  # Play 직후 첫 스텝은 physics view가 아직 없을 수 있음 → 다음 스텝에 재시도
                self.spot.initialize()
                self.spot.post_reset()
                self.spot.robot.set_joints_default_state(self.spot.default_pos)
                self.ready = True
            except (AttributeError, TypeError) as e:
                self.init_fail += 1
                if self.init_fail == INIT_MAX_TRIES:
                    print(f"[spot_goto] Spot 초기화 {INIT_MAX_TRIES}회 실패 → 중단: {type(e).__name__}: {e}\n"
                          "[spot_goto] → Stop(■) 후 이 스크립트를 다시 실행하고 Play 하세요.")
                    self.halted = True
            return
        self.t += step_size
        pos, q = self.spot.robot.get_world_pose()
        x, y, h = float(pos[0]), float(pos[1]), float(pos[2])
        yaw, tilt = _yaw_from_wxyz(q), _tilt_deg_from_wxyz(q)
        self.pose = (x, y, yaw)

        if not self.halted:
            fell = h < FALL_HEIGHT_M or tilt > FALL_TILT_DEG
            out = max(abs(x), abs(y)) > FLOOR_HALF_M - EDGE_STOP_M
            if fell or out:
                self.halted = True
                print(f"[spot_goto] 정지: {'넘어짐' if fell else '맵 가장자리 도달'} "
                      f"pos=({x:.2f},{y:.2f}) h={h:.2f} tilt={tilt:.1f}° t={self.t:.1f}s")
                self.goals.clear()

        self.cmd = np.zeros(3) if self.halted else self._goal_cmd()
        self.spot.forward(step_size, self.cmd)

        if self.t >= self.next_log:
            self.next_log += LOG_PERIOD_S
            if self.goals:
                gx, gy, _ = self.goals[0]
                print(f"[spot_goto] t={self.t:5.1f}s pos=({x:6.2f},{y:6.2f}) yaw={math.degrees(yaw):6.1f}° "
                      f"→ ({gx:.2f},{gy:.2f}) 남은 {math.hypot(gx - x, gy - y):5.2f}m "
                      f"cmd vx={self.cmd[0]:.2f} wz={self.cmd[2]:.2f} [{self.phase}]")

    def _summary(self):
        ok = sum(r["ok"] for r in self.results)
        print(f"[spot_goto] ===== 모든 목표 처리: 성공 {ok}/{len(self.results)} (t={self.t:.1f}s) =====")
        for i, r in enumerate(self.results, 1):
            yaw_txt = "" if r["yaw_err_deg"] is None else f" 방향오차 {r['yaw_err_deg']}°"
            print(f"[spot_goto]   #{i} {r['goal']} {'O' if r['ok'] else 'X'} 위치오차 {r['pos_err_m']}m"
                  f"{yaw_txt} {r['time_s']}s {r['reason']}")


# 재실행 시 이전 인스턴스 정리 (spot_drive_test도 같은 /World/Spot을 쓰므로 같이 정리)
for _name in ("_fire_digger_spot_goto", "_fire_digger_spot_test"):
    _prev = getattr(builtins, _name, None)
    if _prev is not None:
        _prev.cleanup()
        setattr(builtins, _name, None)
_goto = SpotGoto()
builtins._fire_digger_spot_goto = _goto
asyncio.ensure_future(_goto.setup())
