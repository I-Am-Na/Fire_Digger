"""노드 공통 main: Ctrl-C / 외부 종료를 조용히 처리한다."""
import rclpy
from rclpy.executors import ExternalShutdownException


def run(node_cls, args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = node_cls()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
