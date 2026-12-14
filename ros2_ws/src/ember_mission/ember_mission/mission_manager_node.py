"""2차 미션 매니저 ROS 2 노드 (/mission/command → 순찰 → 접근 → 2단계 굴착/열화상 검증 → /mission/state).
역할: /mission/command를 받아 /follow_waypoints 순찰을 수행하고, /ember/detected(stage='suspect') 수신 시
      접근 후 [1차 얕은 쓸기 → 온도/노출 확인 → 온도 상승+미노출 시 2차 강한 파기 → 재확인]을 실행한다.
연동: /mission/command, /mission/state, /ember/detected, /odom, /follow_waypoints,
      /navigate_to_pose, /excavate_ember, /vision/capture_verify.
"""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Any, Optional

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

from .mission_core import (
    MissionConfig,
    build_mission_state_payload,
    compute_approach_pose,
    decide_after_first_excavation,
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
            approach_standoff_m=float(dp("approach_standoff_m", 0.80).value),
            shallow_dig_depth_m=float(dp("shallow_dig_depth_m", 0.05).value),
            deep_dig_depth_m=float(dp("deep_dig_depth_m", 0.15).value),
            temp_rise_threshold_c=float(dp("temp_rise_threshold_c", 5.0).value),
            excavate_timeout_sec=float(dp("excavate_timeout_sec", 15.0).value),
            verify_timeout_sec=float(dp("verify_timeout_sec", 5.0).value),
            use_navigate_to_pose=bool(dp("use_navigate_to_pose", True).value),
        )

        self._mission_id: Optional[str] = None
        self._state: str = "IDLE"
        self._waypoints: list[dict[str, Any]] = []
        self._wp_index: int = 0
        self._stop_requested = False
        self._worker_thread: Optional[threading.Thread] = None
        self._pending_suspect: Optional[dict[str, Any]] = None
        self._follow_goal_handle = None
        self._robot_xy: tuple[float, float] = (0.0, 0.0)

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
            if gh is not None:
                gh.cancel_goal_async()
            return

        # START
        with self._lock:
            if self._state != "IDLE":
                self.get_logger().warn(f"[mission_manager] Ignoring START while in state={self._state}")
                return
            if not cmd["waypoints"]:
                self.get_logger().warn("[mission_manager] Ignoring START with empty waypoints")
                return
            self._mission_id = cmd["mission_id"] or f"m_{int(time.time())}"
            self._waypoints = list(cmd["waypoints"])
            self._wp_index = 0
            self._stop_requested = False
            self._pending_suspect = None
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

    def _wait_future(self, future, timeout_sec: float):
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and not future.done():
            if time.monotonic() >= deadline or self._stop_requested:
                return None
            time.sleep(0.02)
        return future.result() if future.done() else None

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
            gh.cancel_goal_async()
            return None
        return res_wrap.result

    def _run_approach(self, suspect: dict[str, Any]) -> bool:
        if not self.cfg.use_navigate_to_pose:
            return True
        if not self._nav_pose_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().warn("[mission_manager] /navigate_to_pose unavailable; assuming already in reach")
            return True
        with self._lock:
            robot_xy = self._robot_xy
        gx, gy, gyaw = compute_approach_pose(
            robot_xy,
            (float(suspect["x"]), float(suspect["y"]), float(suspect["z"])),
            standoff_m=self.cfg.approach_standoff_m,
        )
        goal = NavigateToPose.Goal()
        goal.pose = self._make_pose_stamped(gx, gy, gyaw)
        send_fut = self._nav_pose_client.send_goal_async(goal)
        gh = self._wait_future(send_fut, 3.0)
        if gh is None or not gh.accepted:
            return False
        res_fut = gh.get_result_async()
        res_wrap = self._wait_future(res_fut, 30.0)
        return res_wrap is not None

    def _run_excavate_and_verify(self, suspect: dict[str, Any], total_wps: int) -> None:
        suspect_pt = Point(x=float(suspect["x"]), y=float(suspect["y"]), z=float(suspect["z"]))

        # 1. APPROACH
        self._publish_state(self._mission_id, "APPROACH", None, self._wp_index, total_wps)
        if not self._run_approach(suspect) or self._stop_requested:
            return

        # 2. VERIFY (굴착 전 기준 온도/스냅샷 확보)
        self._publish_state(self._mission_id, "VERIFY", None, self._wp_index, total_wps)
        before_res = self._call_capture_verify("BEFORE_EXCAVATE", suspect_pt)
        if before_res is None or not before_res.success or self._stop_requested:
            self.get_logger().warn("[mission_manager] BEFORE_EXCAVATE failed; skipping excavation")
            return
        before_temp_c = float(before_res.max_temp_c)

        # 3. EXCAVATE (1차: 지면 접촉 힘 기반 얕은 쓸기)
        self._publish_state(self._mission_id, "EXCAVATE", None, self._wp_index, total_wps)
        res1 = self._call_excavate(suspect_pt, self.cfg.shallow_dig_depth_m)
        if res1 is None or not res1.success or self._stop_requested:
            self.get_logger().warn(f"[mission_manager] 1st excavation failed: {getattr(res1, 'message', 'timeout')}")
            return

        # 4. VERIFY (1차 굴착 후 온도·잔불 노출 확인)
        self._publish_state(self._mission_id, "VERIFY", None, self._wp_index, total_wps)
        after1 = self._call_capture_verify("AFTER_EXCAVATE", suspect_pt)
        if after1 is None or not after1.success or self._stop_requested:
            return

        decision, reason_msg = decide_after_first_excavation(
            before_temp_c=before_temp_c,
            after_temp_c=float(after1.max_temp_c),
            verified=bool(after1.verified),
            temp_rise_threshold_c=self.cfg.temp_rise_threshold_c,
        )
        self.get_logger().info(f"[mission_manager] 1st verify decision={decision}: {reason_msg}")

        if decision != "RETRY_DEEPER":
            # CONFIRMED(잔불 노출 → CaptureVerify 서버가 /ember/detected 발행 완료) 또는 ABORT_NO_EMBER
            return

        # 5. EXCAVATE (2차: 온도 상승 확인됨 → 힘 더 실어 깊은 파기)
        self._publish_state(self._mission_id, "EXCAVATE", None, self._wp_index, total_wps)
        res2 = self._call_excavate(suspect_pt, self.cfg.deep_dig_depth_m)
        if res2 is None or not res2.success or self._stop_requested:
            self.get_logger().warn(f"[mission_manager] 2nd excavation failed: {getattr(res2, 'message', 'timeout')}")
            return

        # 6. VERIFY (2차 굴착 후 최종 확인)
        self._publish_state(self._mission_id, "VERIFY", None, self._wp_index, total_wps)
        after2 = self._call_capture_verify("AFTER_EXCAVATE", suspect_pt)
        if after2 is not None:
            self.get_logger().info(
                f"[mission_manager] 2nd verify: verified={after2.verified}, max_temp={after2.max_temp_c:.1f}C"
            )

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
                        self._run_excavate_and_verify(suspect, total_wps)
                    continue
                if outcome == "COMPLETED":
                    end_reason = "COMPLETED"
                elif outcome == "STOPPED" or self._stop_requested:
                    end_reason = "STOPPED"
                else:
                    end_reason = "FAILED"
                break
        finally:
            if self._stop_requested:
                end_reason = "STOPPED"
            final_idx = total_wps if end_reason == "COMPLETED" else self._wp_index
            self._publish_state(self._mission_id, "IDLE", end_reason, final_idx, total_wps)
            with self._lock:
                self._mission_id = None
                self._pending_suspect = None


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
