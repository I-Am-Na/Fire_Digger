"""Spot 주행 테스트: 현재 열린 맵(BurntForestFloor.usd)에 Spot + 내장 RL 보행 정책(SpotFlatTerrainPolicy)을 올려 주행 확인.
연동: isaacsim.robot.policy.examples (spot.usd / spot_policy.pt — NVIDIA 에셋 서버, 인터넷 필요). ROS 토픽 없음(/cmd_vel 연동은 다음 단계).
MODE="keyboard"(방향키·N/M) 또는 "waypoints"(embers_gt.json 잔불 앞 2m 지점, 없으면 사각 경로 자동 주행).
1초마다 위치·자세·명령 대비 속도 로그, 넘어짐(몸통 높이·기울기)·맵 이탈 감지 후 정지, 종료 시 요약 출력. Script Editor 실행 후 Play.
"""
import asyncio
import builtins
import json
import math
import os

import carb
import numpy as np
import omni.appwindow
import omni.timeline
import omni.usd
from isaacsim.core.api import World
from isaacsim.robot.policy.examples.robots import SpotFlatTerrainPolicy

# ---------------- 설정 ----------------
MODE = "waypoints"                 # "keyboard" | "waypoints"
SPOT_PATH = "/World/Spot"
SPAWN_XYZ = (0.0, 0.0, 0.8)        # 명세: odom 원점 = world 원점, yaw 0 에서 시작
PHYSICS_DT = 1.0 / 500.0           # 정책 학습 조건 (Isaac 예제와 동일)
RENDERING_DT = 10.0 / 500.0
FLOOR_HALF_M = 10.0
EDGE_STOP_M = 0.5                  # 맵 가장자리 0.5m 안쪽에서 정지
FALL_HEIGHT_M = 0.25               # 몸통 높이가 이보다 낮으면 넘어짐
FALL_TILT_DEG = 45.0               # 몸통 기울기가 이보다 크면 넘어짐
LOG_PERIOD_S = 1.0

# waypoints 모드
MAX_VX = 1.0                       # m/s
MAX_WZ = 1.0                       # rad/s
ARRIVE_M = 0.4
APPROACH_GAP_M = 2.0               # 잔불 앞 몇 m 지점을 목표로 할지
SQUARE_ROUTE = [(5.0, 0.0), (5.0, 5.0), (-5.0, 5.0), (-5.0, -5.0), (5.0, -5.0), (0.0, 0.0)]

# keyboard 모드 (Isaac 예제와 같은 키, 속도만 1.0)
KEY_MAP = {
    "UP": [1.0, 0.0, 0.0], "NUMPAD_8": [1.0, 0.0, 0.0],
    "DOWN": [-1.0, 0.0, 0.0], "NUMPAD_2": [-1.0, 0.0, 0.0],
    "LEFT": [0.0, 0.5, 0.0], "NUMPAD_4": [0.0, 0.5, 0.0],
    "RIGHT": [0.0, -0.5, 0.0], "NUMPAD_6": [0.0, -0.5, 0.0],
    "N": [0.0, 0.0, 1.0], "NUMPAD_7": [0.0, 0.0, 1.0],
    "M": [0.0, 0.0, -1.0], "NUMPAD_9": [0.0, 0.0, -1.0],
}
GT_PATH = os.path.expanduser("~/rokey3_ws/Fire_Digger/isaac_sim/embers_gt.json")


def _yaw_from_wxyz(q):
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _tilt_deg_from_wxyz(q):
    w, x, y, z = q
    up_z = 1.0 - 2.0 * (x * x + y * y)          # 몸통 z축의 world z 성분
    return math.degrees(math.acos(max(-1.0, min(1.0, up_z))))


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _build_waypoints():
    if os.path.exists(GT_PATH):
        with open(GT_PATH) as f:
            embers = json.load(f).get("embers", [])
        pts = []
        for e in embers:
            x, y = e["x"], e["y"]
            d = math.hypot(x, y)
            if d > APPROACH_GAP_M:
                s = (d - APPROACH_GAP_M) / d
                pts.append((x * s, y * s))
        if pts:
            pts.sort(key=lambda p: math.atan2(p[1], p[0]))
            pts.append((0.0, 0.0))
            print(f"[spot_test] 경로: embers_gt.json 잔불 {len(pts) - 1}곳 앞 {APPROACH_GAP_M}m + 원점 복귀")
            return pts
    print("[spot_test] embers_gt.json 없음 → 사각 경로 사용")
    return list(SQUARE_ROUTE)


class SpotDriveTest:
    def __init__(self):
        self.world = None
        self.spot = None
        self.ready = False
        self.done = False
        self.cmd = np.zeros(3)
        self.key_cmd = np.zeros(3)
        self.waypoints = _build_waypoints() if MODE == "waypoints" else []
        self.wp_idx = 0
        self.t = 0.0
        self.next_log = 0.0
        self.last_pos = None
        self.dist = 0.0
        self.err_sum = 0.0
        self.err_n = 0
        self.min_h = 9.9
        self.max_tilt = 0.0
        self._kb_sub = None
        self._tl_sub = None

    # ---------- 구성 ----------
    async def setup(self):
        stage = omni.usd.get_context().get_stage()
        if stage.GetPrimAtPath(SPOT_PATH):
            stage.RemovePrim(SPOT_PATH)
        World.clear_instance()
        self.world = World(stage_units_in_meters=1.0, physics_dt=PHYSICS_DT, rendering_dt=RENDERING_DT)
        await self.world.initialize_simulation_context_async()
        self.spot = SpotFlatTerrainPolicy(prim_path=SPOT_PATH, name="Spot", position=np.array(SPAWN_XYZ))
        self.world.add_physics_callback("spot_drive_test", callback_fn=self.on_physics_step)
        tl = omni.timeline.get_timeline_interface()
        self._tl_sub = tl.get_timeline_event_stream().create_subscription_to_pop_by_type(
            int(omni.timeline.TimelineEventType.PLAY), self._on_play)
        if MODE == "keyboard":
            appwin = omni.appwindow.get_default_app_window()
            self._input = carb.input.acquire_input_interface()
            self._kb_sub = self._input.subscribe_to_keyboard_events(appwin.get_keyboard(), self._on_key)
        print(f"[spot_test] Spot 배치 완료 ({SPOT_PATH}, MODE={MODE}). Play(▶)를 누르세요.")

    def cleanup(self):
        if self.world is not None and self.world.physics_callback_exists("spot_drive_test"):
            self.world.remove_physics_callback("spot_drive_test")
        if self._kb_sub is not None:
            self._input.unsubscribe_to_keyboard_events(omni.appwindow.get_default_app_window().get_keyboard(), self._kb_sub)
        self._kb_sub = None
        self._tl_sub = None

    # ---------- 이벤트 ----------
    def _on_play(self, _event):
        self.ready = False

    def _on_key(self, event, *args, **kwargs):
        name = event.input.name
        if name in KEY_MAP:
            if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                self.key_cmd += np.array(KEY_MAP[name])
            elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
                self.key_cmd -= np.array(KEY_MAP[name])
        return True

    # ---------- 제어 ----------
    def _waypoint_cmd(self, x, y, yaw):
        if self.wp_idx >= len(self.waypoints):
            if not self.done:
                self.done = True
                print("[spot_test] 경로 완료")
                self._summary()
            return np.zeros(3)
        gx, gy = self.waypoints[self.wp_idx]
        dx, dy = gx - x, gy - y
        if math.hypot(dx, dy) < ARRIVE_M:
            print(f"[spot_test] 도착 wp{self.wp_idx} ({gx:.2f}, {gy:.2f}) t={self.t:.1f}s")
            self.wp_idx += 1
            return np.zeros(3)
        err = _wrap(math.atan2(dy, dx) - yaw)
        wz = max(-MAX_WZ, min(MAX_WZ, 2.0 * err))
        vx = MAX_VX * max(0.0, math.cos(err)) if abs(err) < 0.6 else 0.0
        return np.array([vx, 0.0, wz])

    def on_physics_step(self, step_size):
        if not self.ready:
            try:  # Play 직후 첫 스텝은 physics view가 아직 없을 수 있음 → 다음 스텝에 재시도
                self.spot.initialize()
                self.spot.post_reset()
                self.spot.robot.set_joints_default_state(self.spot.default_pos)
                self.ready = True
            except AttributeError:
                pass
            return
        self.t += step_size
        pos, q = self.spot.robot.get_world_pose()
        x, y, h = float(pos[0]), float(pos[1]), float(pos[2])
        yaw, tilt = _yaw_from_wxyz(q), _tilt_deg_from_wxyz(q)

        if not self.done:
            fell = h < FALL_HEIGHT_M or tilt > FALL_TILT_DEG
            out = max(abs(x), abs(y)) > FLOOR_HALF_M - EDGE_STOP_M
            if fell or out:
                self.done = True
                print(f"[spot_test] 정지: {'넘어짐' if fell else '맵 가장자리 도달'} "
                      f"pos=({x:.2f},{y:.2f}) h={h:.2f} tilt={tilt:.1f}° t={self.t:.1f}s")
                self._summary()

        if self.done:
            self.cmd = np.zeros(3)
        elif MODE == "keyboard":
            self.cmd = self.key_cmd.copy()
        else:
            self.cmd = self._waypoint_cmd(x, y, yaw)
        self.spot.forward(step_size, self.cmd)

        # 통계
        if self.last_pos is not None:
            self.dist += math.hypot(x - self.last_pos[0], y - self.last_pos[1])
        self.last_pos = (x, y)
        self.min_h = min(self.min_h, h)
        self.max_tilt = max(self.max_tilt, tilt)
        v = self.spot.robot.get_linear_velocity()
        vx_body = math.cos(yaw) * v[0] + math.sin(yaw) * v[1]
        if abs(self.cmd[0]) > 0.05:
            self.err_sum += abs(vx_body - self.cmd[0])
            self.err_n += 1

        if self.t >= self.next_log:
            self.next_log += LOG_PERIOD_S
            print(f"[spot_test] t={self.t:5.1f}s pos=({x:6.2f},{y:6.2f}) yaw={math.degrees(yaw):6.1f}° "
                  f"h={h:.2f} tilt={tilt:4.1f}° cmd_vx={self.cmd[0]:.2f} vx={vx_body:.2f} wz_cmd={self.cmd[2]:.2f}")

    def _summary(self):
        mean_err = self.err_sum / self.err_n if self.err_n else float("nan")
        print("[spot_test] ===== 요약 =====")
        print(f"[spot_test] 시간 {self.t:.1f}s, 이동거리 {self.dist:.2f}m, 최저 몸통높이 {self.min_h:.2f}m, "
              f"최대 기울기 {self.max_tilt:.1f}°, 전진속도 평균오차 {mean_err:.2f}m/s")
        if MODE == "waypoints":
            print(f"[spot_test] 도착 웨이포인트 {self.wp_idx}/{len(self.waypoints)}")


# 재실행 시 이전 테스트 정리
_prev = getattr(builtins, "_fire_digger_spot_test", None)
if _prev is not None:
    _prev.cleanup()
_test = SpotDriveTest()
builtins._fire_digger_spot_test = _test
asyncio.ensure_future(_test.setup())
