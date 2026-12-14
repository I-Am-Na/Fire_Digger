"""테스트용 Mock /vision/capture_verify 서비스 서버 노드.
역할: ember_vision의 실제 CaptureVerify 서버 연동 전, 1차(얕은 쓸기) → 2차(강한 파기)
      온도 변화 및 잔불 노출 시나리오를 검증하고 확정 시 /ember/detected(stage='confirmed')를 발행한다.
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
        self._before_rgb = "/tmp/fire_digger_snapshots/mock_before_rgb.jpg"
        self._before_thermal = "/tmp/fire_digger_snapshots/mock_before_thermal.jpg"

        reliable_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._detected_pub = self.create_publisher(String, "/ember/detected", reliable_qos)
        self.create_service(CaptureVerify, "/vision/capture_verify", self._on_verify)
        self.get_logger().info(f"[mock_capture_verify] Ready (scenario={self._scenario})")

    def _on_verify(self, req: CaptureVerify.Request, res: CaptureVerify.Response) -> CaptureVerify.Response:
        res.success = True
        if req.mode == "BEFORE_EXCAVATE":
            self._after_count = 0
            res.verified = False
            res.max_temp_c = 72.0
            res.rgb_path = self._before_rgb
            res.thermal_path = self._before_thermal
            res.message = "Mock BEFORE_EXCAVATE captured"
            return res

        # AFTER_EXCAVATE
        self._after_count += 1
        res.rgb_path = f"/tmp/fire_digger_snapshots/mock_after_{self._after_count}_rgb.jpg"
        res.thermal_path = f"/tmp/fire_digger_snapshots/mock_after_{self._after_count}_thermal.jpg"

        if self._scenario == "expose_on_first":
            res.verified = True
            res.max_temp_c = 310.0
            res.message = "Ember exposed on 1st attempt"
        elif self._scenario == "no_temp_rise":
            res.verified = False
            res.max_temp_c = 73.0
            res.message = "No significant temp rise (+1.0C)"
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
                "before_rgb_path": self._before_rgb,
                "before_thermal_path": self._before_thermal,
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
