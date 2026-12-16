"""Spot 을 /cmd_vel 로 구동 + 뷰포트 Shift+클릭을 /goal_pose 로 발행 (PC B depth_avoid_nav_node 회피 경로 → /cmd_vel → Spot). Script Editor 실행.
연동: spot_goto.py 가 만든 Spot·보행 정책·물리 콜백을 그대로 쓰고 명령만 바꿔 넣음(인스턴스의 _goal_cmd 교체, 파일 수정 없음). 넘어짐·맵 이탈 정지는 spot_goto 그대로.
  구독 /cmd_vel(geometry_msgs/Twist, RELIABLE, INTERFACE_SPEC 1.1) → [vx, vy, wz] (명세 안전 범위로 자름, CMD_TIMEOUT_S 무수신 시 정지).
  발행 /goal_pose(geometry_msgs/PoseStamped, frame_id map, RELIABLE) ← Shift+클릭 (CLICK_MODE="goal_pose"). "direct"면 예전처럼 spot_goto.goto 로 직접 이동.
순서: launch_isaac.sh 로 띄운 Isaac 에서 spot_goto.py → (setup_sensor_graph.py · spot_avoid_sensors.py) → 이 스크립트 → Play. 끄기: builtins._fire_digger_cmd_vel_drive.cleanup()
"""
import builtins
from datetime import datetime
import math
import time
import types

_builtin_print = builtins.print


def print(*args, **kwargs):  # noqa: A001
    """PC B/C ROS 로그와 시간축 대조를 위해 모듈 내 모든 출력에 타임스탬프를 붙인다."""
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    kwargs.setdefault("flush", True)
    _builtin_print(f"[{ts}]", *args, **kwargs)

import carb
import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, UsdGeom

# ---------------- 설정 ----------------
CLICK_MODE = "goal_pose"               # "goal_pose": 클릭 → /goal_pose (회피 노드 목표) | "direct": 클릭 → spot_goto.goto 직접 이동
CMD_VEL_TOPIC = "/cmd_vel"
GOAL_TOPIC = "/goal_pose"
GOAL_FRAME = "map"
CMD_LIMITS = {"vx": (-0.5, 0.8), "vy": (-0.3, 0.3), "wz": (-0.8, 0.8)}   # INTERFACE_SPEC 1차 평지 안전 범위
CMD_TIMEOUT_S = 0.5                    # 이 시간(실제 시간) 동안 /cmd_vel 이 없으면 정지
CLICK_GROUND_Z = 0.0                   # 바닥 높이 (m)
FLOOR_HALF_M, EDGE_STOP_M = 10.0, 0.5  # 현재 지도 ±10m, 가장자리 0.5m 안쪽만 목표 허용
LOG_PERIOD_S = 1.0


def _ndc_to_ground(viewport_api, mouse_ndc, ground_z_m):
    """마우스 NDC → 뷰포트 카메라 광선과 z=ground_z_m 평면 교점 (map m). spot_goto.py 와 같은 계산."""
    uv, inside = viewport_api.map_ndc_to_texture(mouse_ndc)
    if inside is None:
        return None
    x, y = uv[0] * 2.0 - 1.0, uv[1] * 2.0 - 1.0
    n2w = viewport_api.ndc_to_world
    a, b = n2w.Transform(Gf.Vec3d(x, y, -0.5)), n2w.Transform(Gf.Vec3d(x, y, 0.5))
    d = b - a
    if Gf.Dot(d, viewport_api.view.GetInverse().TransformDir(Gf.Vec3d(0, 0, -1))) < 0:
        d = -d
    mpu = UsdGeom.GetStageMetersPerUnit(omni.usd.get_context().get_stage())
    if abs(d[2]) < 1e-9:
        return None
    t = (ground_z_m / mpu - a[2]) / d[2]
    if t < 0:
        return None
    p = a + d * t
    return p[0] * mpu, p[1] * mpu


def _clip(v, lim):
    return max(lim[0], min(lim[1], float(v)))


class CmdVelDrive:
    def __init__(self):
        self.goto = None               # spot_goto 인스턴스
        self.node = None
        self.goal_pub = None
        self.cmd = np.zeros(3)
        self.last_rx = 0.0
        self.rx_n = 0
        self.active = False
        self.next_log = 0.0
        self._sub = None
        self._click_api = self._click_view = self._click_frame = self._click_gesture = None

    # ---------- 구성 ----------
    def setup(self):
        g = getattr(builtins, "_fire_digger_spot_goto", None)
        if g is None or g.spot is None:
            print("[cmd_vel_drive] 중단: spot_goto.py 를 먼저 실행하세요 (\"Spot 배치 완료\" 확인).")
            return False
        try:
            import rclpy
            from geometry_msgs.msg import PoseStamped, Twist
            from rclpy.qos import QoSProfile, ReliabilityPolicy
        except ImportError as e:
            print(f"[cmd_vel_drive] 중단: rclpy import 실패 ({e}) → isaac_sim/launch_isaac.sh 로 Isaac 을 다시 실행하세요.")
            return False
        self.goto = g
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("fire_digger_spot_cmd_vel")
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.node.create_subscription(Twist, CMD_VEL_TOPIC, self._on_cmd_vel, qos)
        self.goal_pub = self.node.create_publisher(PoseStamped, GOAL_TOPIC, qos)
        self._PoseStamped = PoseStamped

        # spot_goto 의 명령 함수를 교체 (원본은 한 번만 보관 → 재실행해도 겹치지 않음)
        if not hasattr(g, "_fd_orig_goal_cmd"):
            g._fd_orig_goal_cmd = g._goal_cmd
        g._goal_cmd = types.MethodType(lambda _self: self._command(), g)
        if CLICK_MODE == "goal_pose":
            g.stop()                   # 남은 직접 이동 목표 비움

        self._take_over_click(g)
        self._sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(self._on_update)
        print(f"[cmd_vel_drive] 시작: {CMD_VEL_TOPIC} 구독(RELIABLE, 제한 {CMD_LIMITS}, 타임아웃 {CMD_TIMEOUT_S}s), "
              f"CLICK_MODE={CLICK_MODE} (Shift+클릭 → {GOAL_TOPIC if CLICK_MODE == 'goal_pose' else 'spot_goto.goto'}). "
              "끄기: builtins._fire_digger_cmd_vel_drive.cleanup()")
        return True

    def _take_over_click(self, g):
        """spot_goto 의 클릭 제스처를 내리고 이 스크립트의 클릭 제스처를 올린다."""
        if g._click_api is not None and g._click_view is not None:
            g._click_api.remove_scene_view(g._click_view)
        if g._click_frame is not None:
            g._click_frame.clear()
        g._click_api = g._click_view = g._click_frame = g._click_gesture = None
        try:
            from omni.kit.viewport.utility import get_active_viewport_window
            from omni.ui import scene as sc
        except ImportError as e:
            print(f"[cmd_vel_drive] 클릭 비활성: {e}")
            return
        vw = get_active_viewport_window()
        if vw is None:
            print("[cmd_vel_drive] 클릭 비활성: 활성 뷰포트 없음")
            return
        api = vw.viewport_api

        class _NoPrevent(sc.GestureManager):
            def can_be_prevented(self, gesture):
                return False

        def on_click(sender):
            p = _ndc_to_ground(api, sender.gesture_payload.mouse, CLICK_GROUND_Z)
            if p is None:
                print("[cmd_vel_drive] 클릭: 바닥을 찾지 못함")
                return
            lim = FLOOR_HALF_M - EDGE_STOP_M
            if max(abs(p[0]), abs(p[1])) > lim:
                print(f"[cmd_vel_drive] 클릭 거부: ({p[0]:.2f}, {p[1]:.2f}) 는 맵 범위 ±{lim}m 밖")
                return
            if CLICK_MODE == "goal_pose":
                self._publish_goal(*p)
            else:
                if self.goto.goals:
                    self.goto.stop()
                self.goto.goto(p[0], p[1])

        self._click_gesture = sc.ClickGesture(on_ended_fn=on_click, mouse_button=0,
                                              modifiers=carb.input.KEYBOARD_MODIFIER_FLAG_SHIFT,
                                              manager=_NoPrevent())
        self._click_frame = vw.get_frame("fire_digger_cmd_vel_click")
        self._click_frame.clear()
        with self._click_frame:
            self._click_view = sc.SceneView()
            with self._click_view.scene:
                sc.Screen(gesture=[self._click_gesture])
        api.add_scene_view(self._click_view)
        self._click_api = api

    def cleanup(self):
        """원래 spot_goto 동작(직접 이동)으로 되돌림. 클릭은 spot_goto.py 를 다시 실행해야 돌아옴."""
        if self._sub is not None:
            self._sub.unsubscribe()
            self._sub = None
        if self._click_api is not None and self._click_view is not None:
            self._click_api.remove_scene_view(self._click_view)
        if self._click_frame is not None:
            self._click_frame.clear()
        self._click_api = self._click_view = self._click_frame = self._click_gesture = None
        g = self.goto
        if g is not None and hasattr(g, "_fd_orig_goal_cmd"):
            g._goal_cmd = g._fd_orig_goal_cmd
        if self.node is not None:
            self.node.destroy_node()
            self.node = None

    # ---------- ROS ----------
    def _on_cmd_vel(self, msg):
        self.cmd = np.array([_clip(msg.linear.x, CMD_LIMITS["vx"]), _clip(msg.linear.y, CMD_LIMITS["vy"]),
                             _clip(msg.angular.z, CMD_LIMITS["wz"])])
        self.last_rx = time.monotonic()
        self.rx_n += 1

    def _publish_goal(self, x, y):
        msg = self._PoseStamped()
        msg.header.frame_id = GOAL_FRAME
        t = omni.timeline.get_timeline_interface().get_current_time()     # sim 시간 (PC B use_sim_time)
        msg.header.stamp.sec = int(t)
        msg.header.stamp.nanosec = int((t - int(t)) * 1e9)
        msg.pose.position.x, msg.pose.position.y = float(x), float(y)
        msg.pose.orientation.w = 1.0
        self.goal_pub.publish(msg)
        print(f"[cmd_vel_drive] {GOAL_TOPIC} 발행 → ({x:.2f}, {y:.2f}) (구독자 {self.goal_pub.get_subscription_count()})")

    def _on_update(self, _e):
        import rclpy
        if self.node is None:
            return
        for _ in range(5):                                  # 쌓인 콜백 처리 (블로킹 없음)
            rclpy.spin_once(self.node, timeout_sec=0.0)
        active = time.monotonic() - self.last_rx <= CMD_TIMEOUT_S
        if active != self.active:
            self.active = active
            print(f"[cmd_vel_drive] {CMD_VEL_TOPIC} {'수신 시작' if active else '끊김 → 정지'} (누적 {self.rx_n}개)")
        now = time.monotonic()
        if active and omni.timeline.get_timeline_interface().is_playing() and now >= self.next_log:
            self.next_log = now + LOG_PERIOD_S
            x, y, yaw = self.goto.pose
            print(f"[cmd_vel_drive] pos=({x:6.2f},{y:6.2f}) yaw={math.degrees(yaw):6.1f}° "
                  f"cmd vx={self.cmd[0]:.2f} vy={self.cmd[1]:.2f} wz={self.cmd[2]:.2f}")

    # ---------- spot_goto 물리 콜백이 매 스텝 호출 ----------
    def _command(self):
        if time.monotonic() - self.last_rx <= CMD_TIMEOUT_S:
            return self.cmd.copy()
        if CLICK_MODE == "direct":
            return self.goto._fd_orig_goal_cmd()
        return np.zeros(3)


# 재실행 시 이전 인스턴스 정리
_prev = getattr(builtins, "_fire_digger_cmd_vel_drive", None)
if _prev is not None:
    _prev.cleanup()
_drive = CmdVelDrive()
builtins._fire_digger_cmd_vel_drive = _drive if _drive.setup() else None
