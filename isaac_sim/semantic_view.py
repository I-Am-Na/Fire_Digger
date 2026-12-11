"""/camera/semantic(32SC1 원시 클래스 ID)을 색으로 바꿔 /camera/semantic_color(rgb8)로 재발행하는 확인용 노드. rqt_image_view 로 보기 위함.
연동: /camera/semantic(BEST_EFFORT) · /camera/semantic_labels(RELIABLE+TRANSIENT_LOCAL, JSON) 구독. 콘솔에 프레임별 ID·라벨·픽셀 수 출력.
실행(Isaac 밖, ros_set 터미널): python3 isaac_sim/semantic_view.py  →  rqt_image_view /camera/semantic_color
명세 토픽이 아닌 디버그 전용 출력이다 (INTERFACE_SPEC 변경 없음).
"""

import json

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

PALETTE = {"exposed_ember": (255, 40, 0), "buried_ember": (255, 160, 0), "tree": (0, 160, 0),
           "ground": (110, 90, 70), "BACKGROUND": (0, 0, 0), "UNLABELLED": (60, 60, 60)}
PRINT_EVERY = 5   # 수신 프레임 N개마다 통계 출력


def _fallback_color(i):
    rng = np.random.default_rng(int(i) + 7)
    return tuple(int(v) for v in rng.integers(60, 255, 3))


class SemanticView(Node):
    def __init__(self):
        super().__init__("semantic_view")
        self.labels = {}
        self.n = 0
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/camera/semantic_labels", self.on_labels, latched)
        self.create_subscription(Image, "/camera/semantic", self.on_image, qos_profile_sensor_data)
        self.pub = self.create_publisher(Image, "/camera/semantic_color", qos_profile_sensor_data)
        self.get_logger().info("대기: /camera/semantic, /camera/semantic_labels → /camera/semantic_color")

    def on_labels(self, msg):
        try:
            d = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warn(f"labels JSON 파싱 실패: {msg.data[:200]}")
            return
        new = {}
        for k, v in d.items():
            if k.isdigit():
                new[int(k)] = v.get("class", str(v)) if isinstance(v, dict) else str(v)
        if new != self.labels:
            self.labels = new
            self.get_logger().info(f"labels: {self.labels}")

    def on_image(self, msg):
        if msg.encoding != "32SC1":
            self.get_logger().warn(f"encoding {msg.encoding} (기대 32SC1)")
            return
        ids = np.frombuffer(msg.data, dtype=np.int32).reshape(msg.height, msg.step // 4)[:, :msg.width]
        uniq, cnt = np.unique(ids, return_counts=True)
        rgb = np.zeros((msg.height, msg.width, 3), np.uint8)
        for i in uniq:
            name = self.labels.get(int(i), "")
            rgb[ids == i] = PALETTE.get(name, _fallback_color(i))
        out = Image(header=msg.header, height=msg.height, width=msg.width, encoding="rgb8",
                    is_bigendian=0, step=msg.width * 3, data=rgb.tobytes())
        self.pub.publish(out)
        self.n += 1
        if self.n % PRINT_EVERY == 1:
            stats = {f"{int(i)}:{self.labels.get(int(i), '?')}": int(c) for i, c in zip(uniq, cnt)}
            self.get_logger().info(f"#{self.n} {msg.width}x{msg.height} ID별 픽셀 {stats}")


def main():
    rclpy.init()
    node = SemanticView()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
