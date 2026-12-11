"""fake_camera_node: Isaac Sim 없이 Isaac 과 같은 토픽을 흉내 낸다.

발행 (기본 이름은 Isaac Action Graph 설정과 동일)
  /camera/rgb (rgb8), /camera/depth (32FC1 m), /camera/semantic_segmentation (32SC1),
  /camera/semantic_labels (String JSON), /camera/camera_info
  TF: map -> sim_camera_optical (정적)

장면: 높이 0.8 m 카메라가 35° 아래를 본다.
  hotspot_3cm (2.0, 0.3), rock (2.6, -0.7), hotspot_1cm (3.5, 0.9)
"""
import json

from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header, String
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

from .fake_scene import make_intrinsics, render_scene
from .geometry import rot_to_quat
from .image_utils import numpy_to_imgmsg
from .ros_main import run


class FakeCameraNode(Node):
    def __init__(self):
        super().__init__('fake_camera_node')
        dp = self.declare_parameter
        dp('ns', '/camera')
        dp('frame_id', 'sim_camera_optical')
        dp('map_frame', 'map')
        dp('width', 640)
        dp('height', 480)
        dp('hfov_deg', 70.0)
        dp('cam_height_m', 0.8)
        dp('pitch_down_deg', 35.0)
        dp('rate_hz', 10.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.K = make_intrinsics(g('width'), g('height'), g('hfov_deg'))
        self.scene = render_scene(self.K, g('cam_height_m'), g('pitch_down_deg'))
        self.frame_id = g('frame_id')

        ns = g('ns').rstrip('/')
        self.pub_rgb = self.create_publisher(Image, f'{ns}/rgb', 5)
        self.pub_depth = self.create_publisher(Image, f'{ns}/depth', 5)
        self.pub_seg = self.create_publisher(Image, f'{ns}/semantic_segmentation', 5)
        self.pub_lab = self.create_publisher(String, f'{ns}/semantic_labels', 5)
        self.pub_info = self.create_publisher(CameraInfo, f'{ns}/camera_info', 5)

        self.labels_json = json.dumps(
            {str(k): {'class': v} for k, v in self.scene['labels'].items()})

        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = g('map_frame')
        tf.child_frame_id = self.frame_id
        t = self.scene['t_map_opt']
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (
            float(v) for v in t)
        q = rot_to_quat(self.scene['R_map_opt'])
        (tf.transform.rotation.x, tf.transform.rotation.y,
         tf.transform.rotation.z, tf.transform.rotation.w) = (float(v) for v in q)
        self.tf_pub = StaticTransformBroadcaster(self)
        self.tf_pub.sendTransform(tf)

        self.create_timer(1.0 / g('rate_hz'), self._tick)
        objs = ', '.join(f'{o[0]}({o[1]}, {o[2]})' for o in self.scene['objects'])
        self.get_logger().info(f'가짜 카메라 발행 시작 ({ns}/*). 물체: {objs}')

    def _camera_info(self, header):
        K = self.K
        m = CameraInfo()
        m.header = header
        m.width, m.height = K.width, K.height
        m.distortion_model = 'plumb_bob'
        m.d = [0.0] * 5
        m.k = [K.fx, 0.0, K.cx, 0.0, K.fy, K.cy, 0.0, 0.0, 1.0]
        m.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        m.p = [K.fx, 0.0, K.cx, 0.0, 0.0, K.fy, K.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return m

    def _tick(self):
        h = Header()
        h.stamp = self.get_clock().now().to_msg()
        h.frame_id = self.frame_id
        sc = self.scene
        self.pub_lab.publish(String(data=self.labels_json))
        self.pub_info.publish(self._camera_info(h))
        self.pub_seg.publish(numpy_to_imgmsg(sc['seg'], '32SC1', h))
        self.pub_depth.publish(numpy_to_imgmsg(sc['depth'], '32FC1', h))
        self.pub_rgb.publish(numpy_to_imgmsg(sc['rgb'], 'rgb8', h))


def main(args=None):
    run(FakeCameraNode, args)


if __name__ == '__main__':
    main()
