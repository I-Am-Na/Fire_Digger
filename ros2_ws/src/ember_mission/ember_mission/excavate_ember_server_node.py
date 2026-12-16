"""/excavate_ember ROS 2 Jazzy Action 서버 노드 (Isaac Sim 팔 브리지와 표준 토픽으로 분리 연동).
역할: ExcavateEmber Action 요청을 받아 ExcavationFSM을 20Hz로 구동하며,
      /cmd_vel(후진 견인)과 /excavate/arm_command(팔 접지·고정·복귀·토양제거)를 발행한다.
연동: ember_interfaces/action/ExcavateEmber, /odom, /spot/back/depth, /cmd_vel, /excavate/arm_{command,status}.
시간: FSM dt·경과시간은 sim time(/clock) 기준. /clock 이 실제 시간 clock_stall_sec 동안 멈추면 RETRACT 후 TIMEOUT 실패.
"""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from ember_interfaces.action import ExcavateEmber

from .excavation_core import ExcavationConfig, ExcavationFSM, RobotSnapshot, quat_to_rpy
from .sim_clock import ClockStallMonitor, sim_step_dt


class ExcavateEmberServerNode(Node):
    """후진 견인 굴착 Action 서버 (/excavate_ember)."""

    def __init__(self) -> None:
        super().__init__("excavate_ember_server")
        self._cb_group = ReentrantCallbackGroup()
        self._lock = threading.Lock()
        self._active_goal = False

        # YAML 파라미터 선언
        dp = self.declare_parameter
        self.cfg = ExcavationConfig(
            default_dig_depth_m=float(dp("default_dig_depth_m", 0.15).value),
            default_drag_distance_m=float(dp("default_drag_distance_m", 0.50).value),
            default_timeout_sec=float(dp("default_timeout_sec", 15.0).value),
            drag_speed_mps=float(dp("drag_speed_mps", 0.15).value),
            reach_min_m=float(dp("reach_min_m", 0.52).value),
            reach_max_m=float(dp("reach_max_m", 0.77).value),
            lateral_max_m=float(dp("lateral_max_m", 0.35).value),
            back_clear_margin_m=float(dp("back_clear_margin_m", 0.30).value),
            back_stop_dist_m=float(dp("back_stop_dist_m", 0.35).value),
            arm_error_rad_limit=float(dp("arm_error_rad_limit", 0.25).value),
            stall_speed_mps=float(dp("stall_speed_mps", 0.03).value),
            stall_duration_sec=float(dp("stall_duration_sec", 1.2).value),
            max_tilt_deg=float(dp("max_tilt_deg", 28.0).value),
            expose_trigger_dist_m=float(dp("expose_trigger_dist_m", 0.25).value),
            retract_stop_hold_sec=float(dp("retract_stop_hold_sec", 0.30).value),
            allow_missing_back_depth=bool(dp("allow_missing_back_depth", True).value),
            heading_hold_kp=float(dp("heading_hold_kp", 0.8).value),
            heading_hold_max_wz=float(dp("heading_hold_max_wz", 0.30).value),
        )
        # 실제 시간으로 이 시간 동안 /clock 이 늘지 않으면 시뮬레이터 정지로 보고 굴착 중단 (0 이하면 감지 끔)
        self._clock_stall_sec = float(dp("clock_stall_sec", 3.0).value)
        # 실제 시간으로 이 시간 동안 /excavate/arm_status 가 끊기면 팔 브리지 이상으로 중단 (0 이하면 감지 끔)
        self._arm_status_timeout_sec = float(dp("arm_status_timeout_sec", 3.0).value)

        # 최신 센서 상태
        self._has_odom = False
        self._x = self._y = self._z = 0.0
        self._roll_deg = self._pitch_deg = 0.0
        self._yaw_rad = 0.0
        self._lin_vel_x = 0.0
        self._back_clear_dist_m: Optional[float] = None
        self._arm_state = "STOWED"
        self._arm_max_error_rad = 0.0
        self._arm_status_rx_mono: Optional[float] = None

        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        # 구독: /odom, /spot/back/depth, /excavate/arm_status
        self.create_subscription(Odometry, "/odom", self._on_odom, qos_profile_sensor_data, callback_group=self._cb_group)
        self.create_subscription(Image, "/spot/back/depth", self._on_back_depth, qos_profile_sensor_data, callback_group=self._cb_group)
        self.create_subscription(String, "/excavate/arm_status", self._on_arm_status, reliable_qos, callback_group=self._cb_group)

        # 발행: /cmd_vel, /excavate/arm_command
        self._cmd_vel_pub = self.create_publisher(Twist, "/cmd_vel", reliable_qos)
        self._arm_cmd_pub = self.create_publisher(String, "/excavate/arm_command", reliable_qos)

        # Action 서버
        self._action_server = ActionServer(
            self,
            ExcavateEmber,
            "/excavate_ember",
            execute_callback=self._execute_cb,
            goal_callback=self._goal_cb,
            cancel_callback=self._cancel_cb,
            callback_group=self._cb_group,
        )
        self.get_logger().info("[excavate_ember_server] Ready on /excavate_ember (20 Hz)")

    # ── 콜백 ──
    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        roll, pitch, yaw = quat_to_rpy(q.x, q.y, q.z, q.w)
        with self._lock:
            self._has_odom = True
            self._x, self._y, self._z = float(p.x), float(p.y), float(p.z)
            self._roll_deg = math.degrees(roll)
            self._pitch_deg = math.degrees(pitch)
            self._yaw_rad = yaw
            self._lin_vel_x = float(msg.twist.twist.linear.x)

    def _on_back_depth(self, msg: Image) -> None:
        if msg.encoding != "32FC1" or msg.width <= 0 or msg.height <= 0:
            return
        arr = np.frombuffer(msg.data, dtype=np.float32).reshape((msg.height, msg.width))
        # 중앙 ROI (가로 40%, 세로 40%)
        y0, y1 = int(msg.height * 0.30), int(msg.height * 0.70)
        x0, x1 = int(msg.width * 0.30), int(msg.width * 0.70)
        roi = arr[y0:y1, x0:x1]
        valid = roi[np.isfinite(roi) & (roi >= 0.15) & (roi <= 15.0)]
        dist = float(np.percentile(valid, 5)) if valid.size > 0 else None
        with self._lock:
            self._back_clear_dist_m = dist

    def _on_arm_status(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warn(
                f"[excavate_ember_server] Invalid /excavate/arm_status JSON: {msg.data[:120]}",
                throttle_duration_sec=5.0,
            )
            return
        with self._lock:
            self._arm_state = str(data.get("state", self._arm_state))
            self._arm_max_error_rad = float(data.get("max_joint_error_rad", 0.0))
            self._arm_status_rx_mono = time.monotonic()

    def _arm_status_age_sec(self) -> Optional[float]:
        with self._lock:
            rx = self._arm_status_rx_mono
        return None if rx is None else max(0.0, time.monotonic() - rx)

    def _snapshot(self) -> RobotSnapshot:
        with self._lock:
            return RobotSnapshot(
                x=self._x,
                y=self._y,
                z=self._z,
                roll_deg=self._roll_deg,
                pitch_deg=self._pitch_deg,
                yaw_rad=self._yaw_rad,
                lin_vel_x=self._lin_vel_x,
                back_clear_dist_m=self._back_clear_dist_m,
                arm_state=self._arm_state,
                arm_max_error_rad=self._arm_max_error_rad,
            )

    def _publish_cmd_vel(self, vx: float, wz: float = 0.0) -> None:
        msg = Twist()
        msg.linear.x = float(vx)
        msg.angular.z = float(wz)
        self._cmd_vel_pub.publish(msg)

    def _publish_arm_cmd(self, payload: dict) -> None:
        msg = String()
        msg.data = json.dumps(payload)
        self._arm_cmd_pub.publish(msg)

    # ── Action 핸들러 ──
    def _goal_cb(self, _goal_request: ExcavateEmber.Goal) -> GoalResponse:
        with self._lock:
            if self._active_goal:
                self.get_logger().warn("[excavate_ember_server] Rejecting goal: another excavation is active")
                return GoalResponse.REJECT
            self._active_goal = True
        return GoalResponse.ACCEPT

    def _sim_now(self) -> float:
        """노드 시계(use_sim_time=true 이면 /clock) 현재 시각 [s]."""
        return self.get_clock().now().nanoseconds * 1e-9

    def _cancel_cb(self, _goal_handle) -> CancelResponse:
        self.get_logger().info("[excavate_ember_server] Cancel requested")
        return CancelResponse.ACCEPT

    def _execute_cb(self, goal_handle) -> ExcavateEmber.Result:
        goal = goal_handle.request
        fsm = ExcavationFSM(self.cfg)
        t_start = self._sim_now()
        result = ExcavateEmber.Result()

        try:
            with self._lock:
                has_odom = self._has_odom
            if not has_odom:
                self._publish_cmd_vel(0.0)
                goal_handle.abort()
                result.success = False
                result.error_code = "TIMEOUT"
                result.message = "NO_ODOM: /odom not received yet"
                result.elapsed_sec = float(self._sim_now() - t_start)
                result.dragged_distance_m = 0.0
                self.get_logger().warn(f"[excavate_ember_server] Early abort: {result.message}")
                return result

            if self._arm_status_timeout_sec > 0.0:
                arm_age = self._arm_status_age_sec()
                if arm_age is None or arm_age > self._arm_status_timeout_sec:
                    self._publish_cmd_vel(0.0)
                    goal_handle.abort()
                    result.success = False
                    result.error_code = "TIMEOUT"
                    age_str = "never received" if arm_age is None else f"stale for {arm_age:.1f}s"
                    result.message = f"ARM_STATUS_TIMEOUT: /excavate/arm_status {age_str}"
                    result.elapsed_sec = float(self._sim_now() - t_start)
                    result.dragged_distance_m = 0.0
                    self.get_logger().warn(f"[excavate_ember_server] Early abort: {result.message}")
                    return result

            snap = self._snapshot()
            if snap.back_clear_dist_m is None and self.cfg.allow_missing_back_depth:
                self.get_logger().warn("[excavate_ember_server] /spot/back/depth not received; proceeding (allow_missing_back_depth=true)")

            target_xyz = (float(goal.target_point.x), float(goal.target_point.y), float(goal.target_point.z))
            self.get_logger().info(
                f"[excavate_ember_server] Goal accepted: mission={goal.mission_id} "
                f"target=({target_xyz[0]:.2f}, {target_xyz[1]:.2f}, {target_xyz[2]:.2f}) "
                f"robot=({snap.x:.2f}, {snap.y:.2f}) depth={float(goal.dig_depth_m):.2f}m "
                f"drag={float(goal.drag_distance_m):.2f}m"
            )
            early = fsm.start(
                target_map_xyz=target_xyz,
                dig_depth_m=float(goal.dig_depth_m),
                drag_distance_m=float(goal.drag_distance_m),
                timeout_sec=float(goal.timeout_sec),
                snap=snap,
            )
            if early is not None:
                self._publish_cmd_vel(0.0)
                goal_handle.abort()
                result.success = False
                result.error_code = early.error_code
                result.message = early.message
                result.elapsed_sec = float(self._sim_now() - t_start)
                result.dragged_distance_m = 0.0
                self.get_logger().warn(
                    f"[excavate_ember_server] Early abort: code={early.error_code} msg={early.message}"
                )
                return result

            period = 0.05  # 20 Hz (루프 주기는 실제 시간, FSM 시간은 sim time)
            last_arm_cmd = None
            prev_sim = t_start
            stall = ClockStallMonitor(self._clock_stall_sec)
            stall.reset(t_start)
            while rclpy.ok():
                loop_t0 = time.monotonic()
                now_sim = self._sim_now()
                if stall.update(now_sim):
                    # 시뮬레이터 일시정지·종료: 더 진행할 수 없으므로 정지 + 팔 복귀 명령 후 실패
                    self._publish_cmd_vel(0.0)
                    if last_arm_cmd is not None and last_arm_cmd != "RETRACT":
                        self._publish_arm_cmd({"cmd": "RETRACT"})
                    msg = (f"SIM_CLOCK_STALLED: /clock not advancing for "
                           f"{stall.stalled_for_sec():.1f}s (phase={fsm.phase})")
                    self.get_logger().error(f"[excavate_ember_server] {msg}")
                    goal_handle.abort()
                    result.success = False
                    result.error_code = "TIMEOUT"
                    result.message = msg
                    result.elapsed_sec = float(now_sim - t_start)
                    result.dragged_distance_m = float(fsm.dragged_distance_m)
                    return result

                if self._arm_status_timeout_sec > 0.0:
                    arm_age = self._arm_status_age_sec()
                    if arm_age is None or arm_age > self._arm_status_timeout_sec:
                        self._publish_cmd_vel(0.0)
                        if last_arm_cmd is not None:
                            self._publish_arm_cmd({"cmd": "RETRACT"})
                        age_str = "never received" if arm_age is None else f"stale for {arm_age:.1f}s"
                        msg = f"RETRACT_TIMEOUT: /excavate/arm_status {age_str} (phase={fsm.phase})"
                        self.get_logger().error(f"[excavate_ember_server] {msg}")
                        goal_handle.abort()
                        result.success = False
                        result.error_code = "TIMEOUT"
                        result.message = msg
                        result.elapsed_sec = float(now_sim - t_start)
                        result.dragged_distance_m = float(fsm.dragged_distance_m)
                        return result
                dt = sim_step_dt(prev_sim, now_sim)
                prev_sim = now_sim
                snap = self._snapshot()
                out = fsm.step(dt, snap, cancel_requested=goal_handle.is_cancel_requested)

                # /cmd_vel 발행 (후진 속도 + Heading-Hold 각속도 보정)
                self._publish_cmd_vel(out.cmd_vel_x, out.cmd_vel_wz)

                # 팔 브리지 명령 발행 (상태 변경 또는 주기적 유지)
                if out.arm_cmd == "POSITION" and last_arm_cmd != "POSITION":
                    self._publish_arm_cmd({
                        "cmd": "POSITION",
                        "target_base_xyz": list(fsm.target_base_xyz),
                        "dig_depth_m": fsm.dig_depth_m,
                    })
                    self.get_logger().info(
                        f"[excavate_ember_server] Phase POSITIONING -> arm POSITION "
                        f"target_base={[round(v, 3) for v in fsm.target_base_xyz]} depth={fsm.dig_depth_m:.2f}m"
                    )
                    last_arm_cmd = "POSITION"
                elif out.arm_cmd == "HOLD" and last_arm_cmd != "HOLD":
                    self._publish_arm_cmd({"cmd": "HOLD"})
                    self.get_logger().info("[excavate_ember_server] Phase DIGGING -> arm HOLD (dragging backward)")
                    last_arm_cmd = "HOLD"
                elif out.arm_cmd == "RETRACT" and (last_arm_cmd != "RETRACT" or out.retract_retry):
                    self._publish_arm_cmd({"cmd": "RETRACT"})
                    if out.retract_retry:
                        self.get_logger().warn("[excavate_ember_server] Phase RETRACTING -> retrying arm RETRACT")
                    else:
                        self.get_logger().info("[excavate_ember_server] Phase RETRACTING -> arm RETRACT")
                    last_arm_cmd = "RETRACT"

                if out.trigger_expose:
                    self._publish_arm_cmd({
                        "cmd": "EXPOSE",
                        "target_map_xyz": list(target_xyz),
                        "dig_depth_m": fsm.dig_depth_m,
                    })
                    self.get_logger().info(
                        f"[excavate_ember_server] Triggered EXPOSE at ({target_xyz[0]:.2f}, {target_xyz[1]:.2f}, {target_xyz[2]:.2f})"
                    )

                # Feedback 발행
                fb = ExcavateEmber.Feedback()
                fb.phase = out.phase
                fb.progress = float(out.progress)
                goal_handle.publish_feedback(fb)

                if out.done:
                    self._publish_cmd_vel(0.0)
                    result.success = bool(out.success)
                    result.error_code = str(out.error_code)
                    result.message = str(out.message)
                    result.elapsed_sec = float(self._sim_now() - t_start)
                    result.dragged_distance_m = float(out.dragged_distance_m)
                    log_fn = self.get_logger().info if out.success else self.get_logger().warn
                    log_fn(
                        f"[excavate_ember_server] Finished: success={result.success} "
                        f"code={result.error_code or 'NONE'} dragged={result.dragged_distance_m:.2f}m "
                        f"elapsed={result.elapsed_sec:.2f}s msg={result.message}"
                    )
                    if out.error_code == "CANCELED":
                        goal_handle.canceled()
                    elif out.success:
                        goal_handle.succeed()
                    else:
                        goal_handle.abort()
                    return result

                sleep_s = period - (time.monotonic() - loop_t0)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

            # 노드 종료 시 안전 정지
            self._publish_cmd_vel(0.0)
            goal_handle.abort()
            result.success = False
            result.error_code = "CANCELED"
            result.message = "Node shutdown during excavation"
            result.elapsed_sec = float(self._sim_now() - t_start)
            result.dragged_distance_m = float(fsm.dragged_distance_m)
            return result
        finally:
            self._publish_cmd_vel(0.0)
            with self._lock:
                self._active_goal = False


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ExcavateEmberServerNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_cmd_vel(0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
