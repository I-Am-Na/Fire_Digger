"""테스트용 Mock /vision/capture_verify 서비스 서버 노드.
역할: ember_vision의 실제 CaptureVerify 서버 연동 전, 지중 잔불 반복 굴착(굴착 후 촬영만, 굴착 전 촬영 없음)의
      잔불 노출 시나리오를 검증하고 확정 시 /ember/detected(stage='confirmed', before_* = null)를 발행한다.
      시나리오: expose_on_first | expose_on_second(기본) | never_exposed (구 이름 no_temp_rise 도 허용).
연동: /vision/capture_verify (ember_interfaces/srv/CaptureVerify), /ember/detected (std_msgs/String).
"""

from __future__ import annotations

import json
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from ember_interfaces.srv import CaptureVerify

from .mission_core import utc_now_iso


class MockCaptureVerifyNode(Node):
    """시나리오 기반 Mock /vision/capture_verify 서비스 서버."""

    def __init__(self) -> None:
        super().__init__("mock_capture_verify")
        self.declare_parameter("mock_scenario", "expose_on_second")
        self._scenario = str(self.get_parameter("mock_scenario").value)
        self._after_count = 0
        self._last_point: tuple[float, float] | None = None

        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._detected_pub = self.create_publisher(String, "/ember/detected", reliable_qos)
        self.create_service(CaptureVerify, "/vision/capture_verify", self._on_verify)
        # Isaac 없이 분사 단계를 확인하기 위한 가짜 분사기 (실제 PC A 와 함께 쓰지 않는다)
        self._spray_pub = self.create_publisher(String, "/spray/status", reliable_qos)
        self.create_subscription(String, "/spray/command", self._on_spray, reliable_qos)
        self.get_logger().info(f"[mock_capture_verify] Ready (scenario={self._scenario})")

    def _on_spray(self, msg: String) -> None:
        cmd = json.loads(msg.data)
        if cmd.get("cmd") != "START":
            return
        status = {"request_id": cmd["request_id"], "state": "DONE",
                  "target_map_xyz": cmd["target_map_xyz"], "miss_m": 0.0, "message": "mock spray"}
        self._spray_pub.publish(String(data=json.dumps(status)))

    def _on_verify(self, req: CaptureVerify.Request, res: CaptureVerify.Response) -> CaptureVerify.Response:
        res.success = True
        if req.mode == "BEFORE_EXCAVATE":  # 미션은 더 이상 호출하지 않지만 스펙상 허용 모드
            res.verified = False
            res.max_temp_c = 72.0
            res.message = "Mock BEFORE_EXCAVATE captured"
            return res

        if req.mode == "AFTER_SUPPRESS":
            res.verified = True
            res.max_temp_c = 25.0
            res.message = "Mock AFTER_SUPPRESS suppressed"
            return res

        # AFTER_EXCAVATE: 의심 지점이 바뀌면 굴착 횟수를 새로 센다
        point = (round(float(req.suspect_point.x), 2), round(float(req.suspect_point.y), 2))
        if point != self._last_point:
            self._after_count = 0
            self._last_point = point
        self._after_count += 1
        res.rgb_path = f"/tmp/fire_digger_snapshots/mock_after_{self._after_count}_rgb.jpg"
        res.thermal_path = f"/tmp/fire_digger_snapshots/mock_after_{self._after_count}_thermal.jpg"

        if self._scenario == "expose_on_first":
            res.verified = True
            res.max_temp_c = 310.0
            res.message = "Ember exposed on 1st attempt"
        elif self._scenario in ("never_exposed", "no_temp_rise"):
            res.verified = False
            res.max_temp_c = 73.0
            res.message = f"Still covered after excavation #{self._after_count}"
        else:  # expose_on_second (기본값)
            if self._after_count == 1:
                res.verified = False
                res.max_temp_c = 92.0  # +20°C 상승했으나 아직 미노출
                res.message = "Temp rose (+20.0C) but still covered"
            else:
                res.verified = True
                res.max_temp_c = 325.0
                res.message = "Ember exposed on 2nd deep excavation"

        if res.verified:
            payload = {
                "mission_id": req.mission_id,
                "stage": "confirmed",
                "x": float(req.suspect_point.x),
                "y": float(req.suspect_point.y),
                "z": float(req.suspect_point.z),
                "max_temp_c": float(res.max_temp_c),
                "confidence": 0.95,
                "algorithm": "opencv",
                "rgb_path": res.rgb_path,
                "thermal_path": res.thermal_path,
                "before_rgb_path": None,
                "before_thermal_path": None,
                "detected_at": utc_now_iso(),
            }
            msg = String()
            msg.data = json.dumps(payload)
            self._detected_pub.publish(msg)
            self.get_logger().info(f"[mock_capture_verify] Published confirmed /ember/detected ({res.max_temp_c:.1f}C)")

        return res


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MockCaptureVerifyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
