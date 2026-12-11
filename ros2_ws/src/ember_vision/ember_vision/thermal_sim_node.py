"""thermal_sim_node: 시맨틱 세그멘테이션 -> 가상 열화상.

구독
  seg_topic          (sensor_msgs/Image, 32SC1 등 정수 ID)   Isaac Camera Helper semantic_segmentation
  labels_topic       (std_msgs/String, JSON)                Isaac semantic_labels
  depth_topic        (sensor_msgs/Image, 32FC1, 선택)        하늘 등 무효 픽셀 마스킹용
  camera_info_topic  (sensor_msgs/CameraInfo)               그대로 thermal_info_topic 로 재발행
발행
  thermal_topic      (32FC1, °C)       탐지 노드 입력
  color_topic        (bgr8)            web_video_server / 대시보드용
  thermal_info_topic (CameraInfo)
서비스
  ~/set_dug (std_srvs/SetBool)  true: 묻힌 열원을 '굴착됨(드러남)' 으로, false: 원상복구
      굴착 팀 연동 전 재측정 판정을 테스트하기 위한 것.
"""
import json

import numpy as np
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from std_srvs.srv import SetBool

from .image_utils import colorize_temperature, guarded, imgmsg_to_numpy, numpy_to_imgmsg
from .thermal_model import ThermalParams, ThermalSimulator, parse_semantic_labels
from .ros_main import run


class ThermalSimNode(Node):
    def __init__(self):
        super().__init__('thermal_sim_node')
        dp = self.declare_parameter
        dp('seg_topic', '/camera/semantic_segmentation')
        dp('labels_topic', '/camera/semantic_labels')
        dp('depth_topic', '/camera/depth')
        dp('camera_info_topic', '/camera/camera_info')
        dp('thermal_topic', '/thermal/image_raw')
        dp('color_topic', '/thermal/image_color')
        dp('thermal_info_topic', '/thermal/camera_info')
        dp('use_depth_mask', True)

        dp('ambient_c', 15.0)
        dp('time_of_day', 'night')
        dp('default_cover_cm', 3.0)
        dp('exposed_delta_k', 150.0)
        dp('rock_day_delta_k', 12.0)
        dp('rock_night_delta_k', 1.0)
        dp('ground_variation_k', 0.8)
        dp('noise_k', 0.08)
        dp('blur_px_per_cm', 3.0)
        # "라벨:온도차K" 목록. 예: ["ash:3.0", "log:1.5"]
        # 빈 목록 대신 [''] 로 선언 (타입만 선언하면 Jazzy 에서 읽을 때 예외)
        dp('fixed_deltas', [''])
        dp('dug_labels', [''])
        dp('color_min_c', 5.0)
        dp('color_max_c', 60.0)

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.sim = ThermalSimulator(self._make_params())
        self.id_to_label = {}
        self.last_depth = None
        self.add_on_set_parameters_callback(self._on_params)

        self.pub_t = self.create_publisher(Image, g('thermal_topic'), 5)
        self.pub_c = self.create_publisher(Image, g('color_topic'), 5)
        self.pub_i = self.create_publisher(CameraInfo, g('thermal_info_topic'), 5)
        self.create_subscription(Image, g('seg_topic'), self._on_seg, qos_profile_sensor_data)
        # Isaac 쪽 QoS 가 best-effort 여도 받도록 sensor_data QoS 사용
        self.create_subscription(String, g('labels_topic'), self._on_labels,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, g('camera_info_topic'), self.pub_i.publish,
                                 qos_profile_sensor_data)
        if g('use_depth_mask'):
            self.create_subscription(Image, g('depth_topic'), self._on_depth,
                                     qos_profile_sensor_data)
        self.create_service(SetBool, '~/set_dug', self._on_set_dug)
        self.get_logger().info(
            f"thermal_sim 시작: {g('seg_topic')} -> {g('thermal_topic')} "
            f"(time_of_day={g('time_of_day')}, ambient={g('ambient_c')}°C)")

    # ------------------------------------------------------------------
    def _make_params(self, overrides=None):
        v = {n: self.get_parameter(n).value for n in (
            'ambient_c', 'time_of_day', 'default_cover_cm', 'exposed_delta_k',
            'rock_day_delta_k', 'rock_night_delta_k', 'ground_variation_k', 'noise_k',
            'blur_px_per_cm', 'fixed_deltas', 'dug_labels')}
        if overrides:
            v.update(overrides)
        fixed = {}
        for item in v['fixed_deltas'] or []:
            if not item:
                continue
            try:
                k, d = item.split(':')
                fixed[k.strip().lower()] = float(d)
            except ValueError:
                self.get_logger().warn(f'fixed_deltas 형식 오류(라벨:값): {item}')
        old = getattr(self, 'sim', None)
        return ThermalParams(
            ambient_c=float(v['ambient_c']), time_of_day=str(v['time_of_day']),
            default_cover_cm=float(v['default_cover_cm']),
            exposed_delta_k=float(v['exposed_delta_k']),
            rock_day_delta_k=float(v['rock_day_delta_k']),
            rock_night_delta_k=float(v['rock_night_delta_k']),
            ground_variation_k=float(v['ground_variation_k']), noise_k=float(v['noise_k']),
            blur_px_per_cm=float(v['blur_px_per_cm']), fixed_deltas=fixed,
            dug_labels={x.lower() for x in (v['dug_labels'] or []) if x},
            dug_all=old.p.dug_all if old else False)

    def _on_params(self, params):
        from rcl_interfaces.msg import SetParametersResult
        overrides = {p.name: p.value for p in params}
        try:
            dug_all = self.sim.p.dug_all
            self.sim = ThermalSimulator(self._make_params(overrides))
            self.sim.p.dug_all = dug_all
        except Exception as e:  # noqa: BLE001
            return SetParametersResult(successful=False, reason=str(e))
        return SetParametersResult(successful=True)

    def _on_set_dug(self, req, res):
        self.sim.p.dug_all = bool(req.data)
        res.success = True
        res.message = '묻힌 열원 = 굴착됨(노출)' if req.data else '묻힌 열원 = 원래 상태'
        self.get_logger().info(res.message)
        return res

    @guarded
    def _on_labels(self, msg):
        try:
            self.id_to_label = parse_semantic_labels(json.loads(msg.data))
        except (json.JSONDecodeError, AttributeError) as e:
            self.get_logger().warn(f'semantic_labels 파싱 실패: {e}', throttle_duration_sec=5.0)

    def _on_depth(self, msg):
        self.last_depth = msg

    @guarded
    def _on_seg(self, msg):
        if msg.encoding in ('rgba8', 'bgra8', 'rgb8', 'bgr8'):
            self.get_logger().error(
                '세그멘테이션이 컬러 이미지로 들어옵니다. Isaac 쪽 colorize 를 끄고 '
                '정수 ID 이미지(32SC1)로 발행하세요.', throttle_duration_sec=10.0)
            return
        if not self.id_to_label:
            self.get_logger().warn(
                f"아직 라벨 JSON 이 없습니다 ({self.get_parameter('labels_topic').value}). "
                'Camera Helper 의 enableSemanticLabels 를 켰는지 확인하세요.',
                throttle_duration_sec=5.0)
        seg = imgmsg_to_numpy(msg)
        valid = None
        if self.last_depth is not None:
            d = imgmsg_to_numpy(self.last_depth)
            if d.shape == seg.shape:
                valid = np.isfinite(d) & (d > 0)
        temps = self.sim.render(seg, self.id_to_label, valid)
        self.pub_t.publish(numpy_to_imgmsg(temps, '32FC1', msg.header))
        if self.pub_c.get_subscription_count() > 0:
            color = colorize_temperature(temps, self.get_parameter('color_min_c').value,
                                         self.get_parameter('color_max_c').value)
            self.pub_c.publish(numpy_to_imgmsg(color, 'bgr8', msg.header))


def main(args=None):
    run(ThermalSimNode, args)


if __name__ == '__main__':
    main()
