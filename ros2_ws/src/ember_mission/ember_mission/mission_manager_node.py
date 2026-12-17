"""2차 미션 매니저 ROS 2 노드 (/mission/command → 순찰 → 지중 잔불 반복 굴착·촬영 → /mission/state).
역할: /mission/command를 받아 /follow_waypoints 순찰을 수행하고, /ember/detected(stage='suspect', 지중 잔불) 수신 시
      [접근(0.65 m) → 굴착 → 관측 포즈(1.5 m)로 후퇴 → 굴착 후 촬영·재검증]을 노출 확인 또는 최대 횟수까지 반복한다.
      노출이 확인되면 그 자리에서 분사 → 재촬영으로 진압을 확인하고, 2회 실패하면 사람 확인 필요로 보고한다.
      지상 노출 잔불(stage='confirmed')은 탐지 시점 스냅샷으로 비전이 바로 보고하므로 여기서 처리하지 않는다.
연동: /mission/command, /mission/state, /ember/detected, /odom, /follow_waypoints,
      /navigate_to_pose, /excavate_ember, /vision/capture_verify, /spray/command, /spray/status, /ember/suppression.
대기 타임아웃은 sim time 기준이며, /clock 이 실제 시간 clock_stall_sec 동안 멈추면 타임아웃으로 처리한다.
STOP·타임아웃 시 굴착 취소 결과(팔 Stow 완료)를 받은 뒤에 IDLE 을 발행하고, 미션 활성 여부는 _mission_active 로 원자적으로 관리한다.
"""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Any, Optional

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Point, PoseStamped
from nav2_msgs.action import FollowWaypoints, NavigateToPose
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String

from ember_interfaces.action import ExcavateEmber
from ember_interfaces.srv import CaptureVerify

from .sim_clock import ClockStallMonitor
from .mission_core import (
    MissionConfig,
    build_mission_state_payload,
    build_suppression_payload,
    pick_relocated_target,
    parse_spray_status,
    classify_verify_error,
    compute_approach_pose,
    compute_view_pose,
    decide_after_excavation,
    dig_depth_for_attempt,
    is_critical_excavation_failure,
    parse_ember_detected,
    parse_mission_command,
)


def _yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
    half = yaw * 0.5
    return (0.0, 0.0, math.sin(half), math.cos(half))


class MissionManagerNode(Node):
    """Fire_Digger 통합 미션 FSM 노드."""

    def __init__(self) -> None:
        super().__init__("mission_manager")
        self._cb_group = ReentrantCallbackGroup()
        self._lock = threading.Lock()

        dp = self.declare_parameter
        self.cfg = MissionConfig(
            approach_standoff_m=float(dp("approach_standoff_m", 0.65).value),
            view_standoff_m=float(dp("view_standoff_m", 1.50).value),
            shallow_dig_depth_m=float(dp("shallow_dig_depth_m", 0.05).value),
            deep_dig_depth_m=float(dp("deep_dig_depth_m", 0.15).value),
            max_excavation_attempts=max(1, int(dp("max_excavation_attempts", 3).value)),
            excavate_timeout_sec=float(dp("excavate_timeout_sec", 15.0).value),
            verify_timeout_sec=float(dp("verify_timeout_sec", 5.0).value),
            verify_retry_wait_sec=float(dp("verify_retry_wait_sec", 0.6).value),
            verify_max_retries=max(0, int(dp("verify_max_retries", 2).value)),
            excavate_cancel_wait_sec=float(dp("excavate_cancel_wait_sec", 10.0).value),
            clock_stall_sec=float(dp("clock_stall_sec", 3.0).value),
            use_navigate_to_pose=bool(dp("use_navigate_to_pose", True).value),
            enable_suppression=bool(dp("enable_suppression", True).value),
            max_spray_attempts=max(1, int(dp("max_spray_attempts", 2).value)),
            spray_duration_sec=float(dp("spray_duration_sec", 6.0).value),
            spray_accept_timeout_sec=float(dp("spray_accept_timeout_sec", 5.0).value),
            spray_timeout_sec=float(dp("spray_timeout_sec", 40.0).value),
            relocate_window_sec=float(dp("relocate_window_sec", 2.0).value),
            relocate_radius_m=float(dp("relocate_radius_m", 0.5).value),
            relocate_min_temp_c=float(dp("relocate_min_temp_c", 100.0).value),
            relocate_min_frames=max(1, int(dp("relocate_min_frames", 3).value)),
        )

        self._mission_id: Optional[str] = None
        self._state: str = "IDLE"
        self._waypoints: list[dict[str, Any]] = []
        self._wp_index: int = 0
        self._stop_requested = False
        self._worker_thread: Optional[threading.Thread] = None
        self._mission_active = False   # START 수락 ~ IDLE 발행까지 True (lock 보호). _state 는 워커가 늦게 바꾸므로 판정에 쓰지 않음
        self._pending_suspect: Optional[dict[str, Any]] = None
        self._excavate_critical_failure: bool = False
        self._follow_goal_handle = None
        self._approach_send_future = None
        self._approach_goal_handle = None
        self._robot_xy: tuple[float, float] = (0.0, 0.0)
        self._spray_request_id = ""
        self._spray_status: Optional[dict[str, Any]] = None

        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        state_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self._state_pub = self.create_publisher(String, "/mission/state", state_qos)
        self.create_subscription(String, "/mission/command", self._on_command, reliable_qos, callback_group=self._cb_group)
        self.create_subscription(String, "/ember/detected", self._on_detected, reliable_qos, callback_group=self._cb_group)
        self.create_subscription(Odometry, "/odom", self._on_odom, qos_profile_sensor_data, callback_group=self._cb_group)

        self._spray_pub = self.create_publisher(String, "/spray/command", reliable_qos)
        self._suppression_pub = self.create_publisher(String, "/ember/suppression", reliable_qos)
        self.create_subscription(String, "/spray/status", self._on_spray_status, reliable_qos, callback_group=self._cb_group)
        self._reloc_frames: Optional[list] = None      # 재분사 전 위치를 다시 잴 때만 모은다
        self._reloc_since = 0.0
        self.create_subscription(String, "/hotspot/detections", self._on_hotspot_detections, 10,
                                 callback_group=self._cb_group)

        self._follow_client = ActionClient(self, FollowWaypoints, "/follow_waypoints", callback_group=self._cb_group)
        self._nav_pose_client = ActionClient(self, NavigateToPose, "/navigate_to_pose", callback_group=self._cb_group)
        self._excavate_client = ActionClient(self, ExcavateEmber, "/excavate_ember", callback_group=self._cb_group)
        self._verify_client = self.create_client(CaptureVerify, "/vision/capture_verify", callback_group=self._cb_group)

        self._publish_state(mission_id=None, state="IDLE", reason=None, wp_idx=0, total_wps=0)
        self.get_logger().info("[mission_manager] Ready (IDLE)")

    def _publish_state(
        self,
        mission_id: Optional[str],
        state: str,
        reason: Optional[str],
        wp_idx: int,
        total_wps: int,
    ) -> None:
        self._state = state
        payload = build_mission_state_payload(
            mission_id=mission_id,
            state=state,
            reason=reason,
            current_waypoint_index=wp_idx,
            total_waypoints=total_wps,
        )
        msg = String()
        msg.data = json.dumps(payload)
        self._state_pub.publish(msg)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        with self._lock:
            self._robot_xy = (float(p.x), float(p.y))

    def _on_command(self, msg: String) -> None:
        cmd = parse_mission_command(msg.data)
        if cmd is None:
            self.get_logger().warn(f"[mission_manager] Invalid /mission/command: {msg.data[:120]}")
            return

        if cmd["command"] == "STOP":
            self.get_logger().info("[mission_manager] STOP command received")
            with self._lock:
                self._stop_requested = True
                gh = self._follow_goal_handle
                agh = self._approach_goal_handle
            if gh is not None:
                gh.cancel_goal_async()
            if agh is not None:
                agh.cancel_goal_async()
            return

        # START
        with self._lock:
            if self._mission_active:
                self.get_logger().warn(
                    f"[mission_manager] Ignoring START: mission {self._mission_id} still active (state={self._state})")
                return
            if not cmd["waypoints"]:
                self.get_logger().warn("[mission_manager] Ignoring START with empty waypoints")
                return
            self._mission_id = cmd["mission_id"] or f"m_{int(time.time())}"
            self._waypoints = list(cmd["waypoints"])
            self._wp_index = 0
            self._stop_requested = False
            self._pending_suspect = None
            self._mission_active = True
            self._worker_thread = threading.Thread(target=self._run_mission_loop, daemon=True)
            self._worker_thread.start()

    def _on_detected(self, msg: String) -> None:
        det = parse_ember_detected(msg.data)
        if det is None or det.get("stage") != "suspect":
            return
        with self._lock:
            if self._state != "PATROL" or self._pending_suspect is not None:
                return
            if det.get("mission_id") and self._mission_id and det["mission_id"] != self._mission_id:
                return
            self._pending_suspect = det
            gh = self._follow_goal_handle
        self.get_logger().info(
            f"[mission_manager] Suspect detected at ({det['x']:.2f}, {det['y']:.2f}) → interrupting PATROL"
        )
        if gh is not None:
            gh.cancel_goal_async()

    def _on_spray_status(self, msg: String) -> None:
        status = parse_spray_status(msg.data, self._spray_request_id)
        if status is not None:
            self._spray_status = status

    def _wait_spray(self, accept_timeout_sec: float, timeout_sec: float, interruptible: bool) -> Optional[dict[str, Any]]:
        """분사가 DONE/FAILED 가 될 때까지 sim time 으로 대기. 응답 없음·시간 초과·STOP 이면 None."""
        start = self._sim_now()
        stall = ClockStallMonitor(self.cfg.clock_stall_sec)
        stall.reset(start)
        while rclpy.ok() and not (interruptible and self._stop_requested):
            status = self._spray_status
            if status is not None and status["state"] in ("DONE", "FAILED"):
                return status
            now = self._sim_now()
            if now - start >= (timeout_sec if status is not None else accept_timeout_sec) or stall.update(now):
                return None
            time.sleep(0.02)
        return None

    def _call_spray(self, suspect_pt: Point) -> tuple[Optional[dict[str, Any]], bool]:
        """분사 1회. (최종 상태 | None, 팔이 접혔는지 확인하지 못한 치명적 실패)."""
        self._spray_status = None
        self._spray_request_id = f"{self._mission_id}-{int(time.time() * 1000)}"
        command = {
            "cmd": "START",
            "request_id": self._spray_request_id,
            "target_map_xyz": [suspect_pt.x, suspect_pt.y, suspect_pt.z],
            "duration_s": self.cfg.spray_duration_sec,
        }
        self._spray_pub.publish(String(data=json.dumps(command)))
        status = self._wait_spray(self.cfg.spray_accept_timeout_sec, self.cfg.spray_timeout_sec, True)
        if status is not None:
            return status, False
        accepted = self._spray_status is not None
        self._spray_pub.publish(String(data=json.dumps({"cmd": "STOP", "request_id": self._spray_request_id})))
        if not accepted:
            return None, False
        status = self._wait_spray(3.0, self.cfg.excavate_cancel_wait_sec, False)
        return None, status is None

    def _on_hotspot_detections(self, msg: String) -> None:
        frames = self._reloc_frames
        if frames is None:
            return
        try:
            data = json.loads(msg.data)
            if float(data["stamp"]) >= self._reloc_since:
                frames.append(list(data["detections"]))
        except (ValueError, KeyError, TypeError):
            pass

    def _relocate_target(self, old: Point) -> Optional[Point]:
        """카메라에 지금 보이는 열원 위치를 다시 잰다. 못 찾으면 None."""
        self._reloc_since = self._sim_now()
        frames: list = []
        self._reloc_frames = frames
        self._sleep_interruptible(self.cfg.relocate_window_sec)
        self._reloc_frames = None
        found = pick_relocated_target(
            frames, (old.x, old.y, old.z), self.cfg.relocate_radius_m,
            self.cfg.relocate_min_temp_c, self.cfg.relocate_min_frames)
        if found is None:
            return None
        return Point(x=found[0], y=found[1], z=found[2])

    def _run_suppression(
        self,
        suspect: dict[str, Any],
        suspect_pt: Point,
        view_pose: tuple[float, float, float],
        total_wps: int,
    ) -> bool:
        """노출 확인 지점에 분사 → 재촬영 확인. 실패하면 한 번 더, 그래도 안 되면 MANUAL_REQUIRED.

        Returns: False 면 팔 미복귀로 미션을 중단해야 한다.
        """
        max_attempts = self.cfg.max_spray_attempts
        suppressed, after, reason = False, None, ""
        target, missed, attempts = suspect_pt, False, 0
        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                self._publish_state(self._mission_id, "APPROACH", None, self._wp_index, total_wps)
                if self._run_approach(suspect, target_pose=view_pose) is None:
                    self.get_logger().warn("[mission_manager] Re-align before spray failed; spraying from here")
            if self._stop_requested:
                return True
            if attempt > 1:
                # 안 꺼졌으면 같은 곳에 다시 쏘지 않고 열원 위치를 새로 잰다
                found = self._relocate_target(target)
                if self._stop_requested:
                    return True
                if found is not None:
                    self.get_logger().info(
                        f"[mission_manager] Re-measured ember ({target.x:.3f}, {target.y:.3f}) → "
                        f"({found.x:.3f}, {found.y:.3f})")
                    target = found
                elif missed:
                    reason = f"{reason} / RELOCATE_FAILED: 열원 위치를 다시 찾지 못했습니다"
                    break
            attempts = attempt
            self._publish_state(self._mission_id, "SPRAY", None, self._wp_index, total_wps)
            status, arm_lost = self._call_spray(target)
            if self._stop_requested:
                return True
            if arm_lost:
                self.get_logger().error("[mission_manager] Spray arm did not return → aborting mission as FAILED")
                return False
            if status is None or status["state"] != "DONE":
                reason = str(status.get("message", "")) if status else "NO_RESPONSE: /spray/status 응답 없음"
                missed = reason.startswith("MISSED")
                self.get_logger().warn(f"[mission_manager] Spray #{attempt}/{max_attempts} failed: {reason}")
                continue
            self._publish_state(self._mission_id, "VERIFY", None, self._wp_index, total_wps)
            if not self._sleep_interruptible(1.0):     # 분사 뒤의 새 열화상 프레임을 기다린다
                return True
            after = self._capture_verify_with_retry(suspect, target, view_pose, attempt, "AFTER_SUPPRESS")
            if self._stop_requested:
                return True
            suppressed = after is not None and after.success and bool(after.verified)
            reason = getattr(after, "message", "VERIFY_TIMEOUT")
            self.get_logger().info(f"[mission_manager] Spray #{attempt}/{max_attempts} verify: {reason}")
            if suppressed:
                break
            missed = True      # 분사는 끝났는데 아직 뜨겁다

        measured = after is not None and after.success
        payload = build_suppression_payload(
            self._mission_id, suppressed, (suspect_pt.x, suspect_pt.y, suspect_pt.z), attempts,
            max_temp_c=after.max_temp_c if measured else None,
            rgb_path=after.rgb_path if measured else "",
            thermal_path=after.thermal_path if measured else "",
            message=reason,
        )
        self._suppression_pub.publish(String(data=json.dumps(payload)))
        if not suppressed:
            self.get_logger().error(
                f"[mission_manager] Suppression failed at ({suspect_pt.x:.2f}, {suspect_pt.y:.2f}) → MANUAL_REQUIRED")
        return True

    def _sim_now(self) -> float:
        """노드 시계(use_sim_time=true 이면 /clock) 현재 시각 [s]."""
        return self.get_clock().now().nanoseconds * 1e-9

    def _wait_future_impl(self, future, timeout_sec: float, interruptible: bool):
        """future 완료를 sim time 기준 timeout_sec 까지 대기. 시간 초과·/clock 정지·(interruptible 시) STOP 이면 None."""
        start = self._sim_now()
        stall = ClockStallMonitor(self.cfg.clock_stall_sec)
        stall.reset(start)
        while rclpy.ok() and not future.done():
            if interruptible and self._stop_requested:
                return None
            now = self._sim_now()
            if now - start >= timeout_sec:
                return None
            if stall.update(now):
                self.get_logger().error(
                    f"[mission_manager] /clock not advancing for {stall.stalled_for_sec():.1f}s "
                    f"(simulator paused/stopped?) — treating wait as timeout"
                )
                return None
            time.sleep(0.02)
        return future.result() if future.done() else None

    def _wait_future(self, future, timeout_sec: float):
        return self._wait_future_impl(future, timeout_sec, interruptible=True)

    def _wait_future_uninterruptible(self, future, timeout_sec: float):
        """STOP 상태에서도 취소 완료 응답 등을 끝까지(타임아웃 내) 대기."""
        return self._wait_future_impl(future, timeout_sec, interruptible=False)

    def _cancel_pending_approach(self, timeout_sec: float = 3.0) -> None:
        """진행 중이거나 수락 응답 대기 중인 /navigate_to_pose 목표를 취소 완료까지 동기화."""
        with self._lock:
            gh = self._approach_goal_handle
            send_fut = self._approach_send_future
            self._approach_goal_handle = None
            self._approach_send_future = None

        if gh is None and send_fut is not None:
            late_gh = self._wait_future_uninterruptible(send_fut, timeout_sec)
            if late_gh is not None:
                gh = late_gh
            else:
                def _cancel_late(fut):
                    try:
                        res_gh = fut.result()
                        if res_gh is not None and res_gh.accepted:
                            res_gh.cancel_goal_async()
                    except Exception:
                        pass
                send_fut.add_done_callback(_cancel_late)

        if gh is not None and getattr(gh, "accepted", False):
            cancel_fut = gh.cancel_goal_async()
            self._wait_future_uninterruptible(cancel_fut, timeout_sec)

    def _make_pose_stamped(self, x: float, y: float, yaw: float) -> PoseStamped:
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = float(x)
        ps.pose.position.y = float(y)
        qx, qy, qz, qw = _yaw_to_quat(yaw)
        ps.pose.orientation.x = qx
        ps.pose.orientation.y = qy
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw
        return ps

    def _run_follow_waypoints(self, remaining_wps: list[dict[str, Any]], start_idx: int, total_wps: int) -> str:
        """남은 웨이포인트 순찰. 반환값: 'COMPLETED' | 'SUSPECT' | 'STOPPED' | 'FAILED'."""
        if not self._follow_client.wait_for_server(timeout_sec=3.0):
            self.get_logger().error("[mission_manager] /follow_waypoints action server unavailable")
            return "FAILED"

        goal_msg = FollowWaypoints.Goal()
        for wp in remaining_wps:
            yaw = float(wp["yaw"]) if wp.get("yaw") is not None else 0.0
            goal_msg.poses.append(self._make_pose_stamped(float(wp["x"]), float(wp["y"]), yaw))

        def _fb_cb(fb_msg):
            idx = start_idx + int(fb_msg.feedback.current_waypoint)
            with self._lock:
                self._wp_index = idx
            if self._state == "PATROL":
                self._publish_state(self._mission_id, "PATROL", None, idx, total_wps)

        send_fut = self._follow_client.send_goal_async(goal_msg, feedback_callback=_fb_cb)
        gh = self._wait_future(send_fut, 5.0)
        if gh is None or not gh.accepted:
            return "STOPPED" if self._stop_requested else "FAILED"

        with self._lock:
            self._follow_goal_handle = gh
        res_fut = gh.get_result_async()
        while rclpy.ok() and not res_fut.done():
            if self._stop_requested:
                gh.cancel_goal_async()
                break
            time.sleep(0.05)

        with self._lock:
            self._follow_goal_handle = None
            has_suspect = self._pending_suspect is not None

        if self._stop_requested:
            return "STOPPED"
        if has_suspect:
            return "SUSPECT"
        res_wrap = res_fut.result() if res_fut.done() else None
        if res_wrap is not None and len(res_wrap.result.missed_waypoints) == 0:
            return "COMPLETED"
        return "FAILED"

    def _call_capture_verify(self, mode: str, suspect_pt: Point) -> Optional[CaptureVerify.Response]:
        if not self._verify_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().error("[mission_manager] /vision/capture_verify service unavailable")
            return None
        req = CaptureVerify.Request()
        req.mission_id = self._mission_id or ""
        req.mode = mode
        req.suspect_point = suspect_pt
        fut = self._verify_client.call_async(req)
        return self._wait_future(fut, self.cfg.verify_timeout_sec)

    def _call_excavate(self, suspect_pt: Point, dig_depth_m: float) -> Optional[ExcavateEmber.Result]:
        self._excavate_critical_failure = False
        if not self._excavate_client.wait_for_server(timeout_sec=3.0):
            self.get_logger().error("[mission_manager] /excavate_ember action server unavailable")
            return None
        goal = ExcavateEmber.Goal()
        goal.mission_id = self._mission_id or ""
        goal.target_point = suspect_pt
        goal.dig_depth_m = float(dig_depth_m)
        goal.drag_distance_m = 0.0  # 서버 기본값 사용
        goal.timeout_sec = float(self.cfg.excavate_timeout_sec)

        send_fut = self._excavate_client.send_goal_async(goal)
        gh = self._wait_future(send_fut, 3.0)
        if gh is None or not gh.accepted:
            return None
        res_fut = gh.get_result_async()
        res_wrap = self._wait_future(res_fut, self.cfg.excavate_timeout_sec + 5.0)
        if res_wrap is None:
            # STOP 또는 응답 타임아웃: 취소 후 서버가 RETRACTING(정지 + 팔 Stow)을 끝낼 때까지 기다린다.
            # 기다리지 않고 IDLE 을 내면 곧바로 시작된 새 순찰과 굴착 서버의 /cmd_vel 이 겹치고 팔이 펴진 채 걷는다.
            gh.cancel_goal_async()
            done = self._wait_future_uninterruptible(res_fut, self.cfg.excavate_cancel_wait_sec)
            if done is None:
                self._excavate_critical_failure = True
                self.get_logger().error(
                    f"[mission_manager] /excavate_ember did not finish RETRACTING within "
                    f"{self.cfg.excavate_cancel_wait_sec:.1f}s after cancel")
            else:
                if is_critical_excavation_failure(done.result.error_code, done.result.message):
                    self._excavate_critical_failure = True
                self.get_logger().info(
                    f"[mission_manager] Excavation canceled: {done.result.error_code} {done.result.message}")
            return None
        return res_wrap.result

    def _run_approach(
        self,
        suspect: dict[str, Any],
        target_pose: Optional[tuple[float, float, float]] = None,
    ) -> Optional[tuple[float, float, float]]:
        """의심 열원 정면 standoff 위치로 접근. 성공 시 목표 포즈 (gx, gy, gyaw), 실패 시 None 반환."""
        if target_pose is None:
            with self._lock:
                robot_xy = self._robot_xy
            pose = compute_approach_pose(
                robot_xy,
                (float(suspect["x"]), float(suspect["y"]), float(suspect["z"])),
                standoff_m=self.cfg.approach_standoff_m,
            )
        else:
            pose = target_pose

        if not self.cfg.use_navigate_to_pose:
            return pose
        if not self._nav_pose_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().warn("[mission_manager] /navigate_to_pose unavailable; assuming already in reach")
            return pose

        gx, gy, gyaw = pose
        goal = NavigateToPose.Goal()
        goal.pose = self._make_pose_stamped(gx, gy, gyaw)
        send_fut = self._nav_pose_client.send_goal_async(goal)
        with self._lock:
            self._approach_send_future = send_fut
        try:
            gh = self._wait_future(send_fut, 3.0)
            if gh is None:
                self._cancel_pending_approach(timeout_sec=3.0)
                return None
            if not gh.accepted:
                return None
            with self._lock:
                self._approach_goal_handle = gh
                self._approach_send_future = None
            if self._stop_requested:
                self._cancel_pending_approach(timeout_sec=3.0)
                return None
            res_fut = gh.get_result_async()
            res_wrap = self._wait_future(res_fut, 30.0)
            if res_wrap is None:
                self._cancel_pending_approach(timeout_sec=3.0)
                return None
            if res_wrap.status != GoalStatus.STATUS_SUCCEEDED:
                self.get_logger().warn(f"[mission_manager] /navigate_to_pose ended with status={res_wrap.status}")
                return None
            return pose
        finally:
            with self._lock:
                self._approach_goal_handle = None
                if self._approach_send_future is send_fut and send_fut.done():
                    self._approach_send_future = None

    def _sleep_interruptible(self, sec: float) -> bool:
        """실제 시간으로 sec초 대기. STOP 요청 시 즉시 False 반환."""
        deadline = time.monotonic() + max(0.0, sec)
        while rclpy.ok() and time.monotonic() < deadline:
            if self._stop_requested:
                return False
            time.sleep(0.05)
        return rclpy.ok() and not self._stop_requested

    def _capture_verify_with_retry(
        self,
        suspect: dict[str, Any],
        suspect_pt: Point,
        view_pose: tuple[float, float, float],
        attempt: int,
        mode: str = "AFTER_EXCAVATE",
    ) -> Optional[CaptureVerify.Response]:
        """/vision/capture_verify 호출 + 에러 코드(VERIFY_ERROR_CODES)별 재시도."""
        realigned = False
        max_retries = self.cfg.verify_max_retries
        after = self._call_capture_verify(mode, suspect_pt)
        for retry in range(1, max_retries + 1):
            if after is None or after.success or self._stop_requested:
                return after
            action = classify_verify_error(after.message)
            if action == "RETRY_WAIT":
                self.get_logger().info(
                    f"[mission_manager] Verify #{attempt} transient error ({after.message}) "
                    f"→ waiting {self.cfg.verify_retry_wait_sec:.1f}s (retry {retry}/{max_retries})"
                )
                if not self._sleep_interruptible(self.cfg.verify_retry_wait_sec):
                    return after
            elif action == "RETRY_REALIGN" and not realigned:
                realigned = True
                self.get_logger().info(
                    f"[mission_manager] Verify #{attempt} FOV error ({after.message}) "
                    f"→ re-aligning view pose (retry {retry}/{max_retries})"
                )
                if self._run_approach(suspect, target_pose=view_pose) is None or self._stop_requested:
                    return after
            else:
                return after
            after = self._call_capture_verify(mode, suspect_pt)
        return after

    def _run_excavate_and_verify(self, suspect: dict[str, Any], total_wps: int) -> bool:
        """지중 잔불: 접근 → [굴착 → 관측 포즈 후퇴 → 굴착 후 촬영·재검증] 반복 (노출 확인 또는 최대 횟수까지).

        굴착 전 촬영은 하지 않는다: 굴착 위치(0.65 m)에서는 목표가 수평 전방 카메라 시야 아래로 벗어난다.
        재검증 확정 시 /vision/capture_verify 서버가 굴착 후 스냅샷으로 /ember/detected(confirmed)를 발행한다.

        Returns:
            True: 정상 완료 또는 복구 가능한 실패(순찰 재개 가능).
            False: 팔 미복귀(RETRACT_TIMEOUT)·시뮬 정지(SIM_CLOCK_STALLED) 등 치명적 실패(미션 FAILED 중단).
        """
        suspect_xyz = (float(suspect["x"]), float(suspect["y"]), float(suspect["z"]))
        suspect_pt = Point(x=suspect_xyz[0], y=suspect_xyz[1], z=suspect_xyz[2])
        max_attempts = self.cfg.max_excavation_attempts

        # 1. APPROACH: 굴착 위치(갈퀴 리치)로 접근. 이 포즈를 재굴착 시 같은 굴착 라인 복귀에 재사용
        self._publish_state(self._mission_id, "APPROACH", None, self._wp_index, total_wps)
        dig_pose = self._run_approach(suspect)
        if dig_pose is None or self._stop_requested:
            self.get_logger().warn("[mission_manager] Approach to suspect failed; resuming patrol")
            return True
        view_pose = compute_view_pose(dig_pose, suspect_xyz, self.cfg.view_standoff_m)

        for attempt in range(1, max_attempts + 1):
            # 2. APPROACH (재굴착): 관측 포즈에서 굴착 포즈로 복귀
            if attempt > 1:
                self._publish_state(self._mission_id, "APPROACH", None, self._wp_index, total_wps)
                if self._run_approach(suspect, target_pose=dig_pose) is None or self._stop_requested:
                    self.get_logger().warn(f"[mission_manager] Re-approach for excavation #{attempt} failed")
                    return True

            # 3. EXCAVATE: 1회차 얕은 쓸기, 이후 깊은 긁기
            depth = dig_depth_for_attempt(attempt, self.cfg.shallow_dig_depth_m, self.cfg.deep_dig_depth_m)
            self._publish_state(self._mission_id, "EXCAVATE", None, self._wp_index, total_wps)
            res = self._call_excavate(suspect_pt, depth)
            if res is None or not res.success or self._stop_requested:
                err_code = getattr(res, "error_code", "")
                err_msg = getattr(res, "message", "timeout")
                critical = (
                    self._excavate_critical_failure
                    or (res is not None and is_critical_excavation_failure(err_code, err_msg))
                )
                if critical and not self._stop_requested:
                    self.get_logger().error(
                        f"[mission_manager] Critical excavation #{attempt} failure "
                        f"({err_code} {err_msg}) → aborting mission as FAILED"
                    )
                    return False
                self.get_logger().warn(
                    f"[mission_manager] Excavation #{attempt} failed: {err_code} {err_msg}"
                )
                return True

            # 4. VERIFY: 관측 포즈로 후퇴(견인으로 지나온 라인) → 굴착 후 촬영·재검증
            self._publish_state(self._mission_id, "VERIFY", None, self._wp_index, total_wps)
            if self._run_approach(suspect, target_pose=view_pose) is None or self._stop_requested:
                self.get_logger().warn(f"[mission_manager] Move to view pose after excavation #{attempt} failed")
                return True
            after = self._capture_verify_with_retry(suspect, suspect_pt, view_pose, attempt)
            if after is None or not after.success or self._stop_requested:
                self.get_logger().warn(
                    f"[mission_manager] Capture after excavation #{attempt} failed: "
                    f"{getattr(after, 'message', 'timeout')}"
                )
                return True

            decision, reason_msg = decide_after_excavation(bool(after.verified), attempt, max_attempts)
            self.get_logger().info(
                f"[mission_manager] Excavation #{attempt} (depth={depth:.2f}m, {after.max_temp_c:.1f}C) "
                f"→ {decision}: {reason_msg}"
            )
            if decision == "CONFIRMED" and self.cfg.enable_suppression:
                return self._run_suppression(suspect, suspect_pt, view_pose, total_wps)
            if decision != "RETRY":
                return True
        return True

    def _run_mission_loop(self) -> None:
        total_wps = len(self._waypoints)
        end_reason = "FAILED"
        try:
            while rclpy.ok() and not self._stop_requested:
                with self._lock:
                    idx = self._wp_index
                    remaining = self._waypoints[idx:]
                if not remaining:
                    end_reason = "COMPLETED"
                    break

                self._publish_state(self._mission_id, "PATROL", None, idx, total_wps)
                outcome = self._run_follow_waypoints(remaining, idx, total_wps)
                if outcome == "SUSPECT":
                    with self._lock:
                        suspect = self._pending_suspect
                        self._pending_suspect = None
                    if suspect is not None:
                        if not self._run_excavate_and_verify(suspect, total_wps) and not self._stop_requested:
                            end_reason = "FAILED"
                            break
                    continue
                if outcome == "COMPLETED":
                    end_reason = "COMPLETED"
                elif outcome == "STOPPED" or self._stop_requested:
                    end_reason = "STOPPED"
                else:
                    end_reason = "FAILED"
                break
        finally:
            self._cancel_pending_approach(timeout_sec=3.0)
            if self._stop_requested:
                end_reason = "STOPPED"
            final_idx = total_wps if end_reason == "COMPLETED" else self._wp_index
            # 정리 + IDLE 발행을 한 lock 안에서 처리: 그 사이 들어온 START 가 새 mission_id 를 덮어쓰이거나
            # 새 미션의 PATROL 뒤에 옛 IDLE 이 발행되는 경합을 막는다.
            with self._lock:
                ended_id = self._mission_id
                self._mission_id = None
                self._pending_suspect = None
                self._publish_state(ended_id, "IDLE", end_reason, final_idx, total_wps)
                self._mission_active = False


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionManagerNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
