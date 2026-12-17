"""thermal_sim_node: 시맨틱 세그멘테이션 -> 가상 열화상.

구독
  seg_topic          (sensor_msgs/Image, 32SC1 등 정수 ID)   Isaac Camera Helper semantic_segmentation
  labels_topic       (std_msgs/String, JSON)                Isaac semantic_labels
  /spray/status      (std_msgs/String, JSON)                state=DONE 지점의 열을 끈다
  depth_topic        (sensor_msgs/Image, 32FC1, 선택)        하늘 등 무효 픽셀 마스킹, 열 확산용 픽셀 좌표
  camera_info_topic  (sensor_msgs/CameraInfo)               그대로 thermal_info_topic 로 재발행
  TF target_frame <- 카메라                                  heat_spread.enabled 일 때 픽셀 월드 좌표 계산
발행
  thermal_topic      (32FC1, °C)       탐지 노드 입력
  color_topic        (bgr8)            web_video_server / 대시보드용. color_mode=spec 이면
                                       INTERFACE_SPEC 2.2 온도-강도 표를 따른다.
                                       오른쪽 위 온도 띠, 열원마다 최고 온도를 함께 그린다
  thermal_info_topic (CameraInfo)
서비스
  ~/set_dug (std_srvs/SetBool)  true: 묻힌 열원을 '굴착됨(드러남)' 으로, false: 원상복구
      굴착 팀 연동 전 재측정 판정을 테스트하기 위한 것.
"""
import json

import numpy as np
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformException, TransformListener

from .detection import ThresholdDetector
from .evaluation import load_gt_file, world_to_map
from .geometry import Intrinsics, depth_to_points, optical_to_frame_rotation, transform_to_rt
from .image_utils import (SPEC_TICKS, colorize_spec_thermal, colorize_temperature, draw_color_bar,
                          draw_temperatures, guarded, imgmsg_to_numpy, numpy_to_imgmsg)
from .thermal_model import (HeatClock, HeatSpreadParams, ThermalParams,
                            ThermalSimulator, parse_semantic_labels)
from .ros_main import run

MAX_DEPTH_AGE_S = 0.5      # 세그멘테이션과 이보다 시각이 어긋난 깊이로는 열 확산을 계산하지 않는다


class ThermalSimNode(Node):
    def __init__(self):
        super().__init__('thermal_sim_node')
        dp = self.declare_parameter
        dp('seg_topic', '/camera/semantic')
        dp('labels_topic', '/camera/semantic_labels')
        dp('depth_topic', '/camera/depth')
        dp('camera_info_topic', '/camera/camera_info')
        dp('thermal_topic', '/thermal/image_raw')
        dp('color_topic', '/camera/thermal_fake')
        dp('thermal_info_topic', '/thermal/camera_info')
        dp('use_depth_mask', True)

        dp('ambient_c', 20.0)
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
        dp('color_mode', 'spec')       # spec | linear(color_min_c~color_max_c)
        dp('color_min_c', 5.0)
        dp('color_max_c', 60.0)
        dp('label_min_dt_k', 3.0)      # 주변보다 이만큼 뜨거운 곳에 온도를 글자로 표시

        # 열원 거리에 따른 열 확산 (기본 꺼짐). 좌표는 target_frame 기준
        dp('heat_spread.enabled', False)
        dp('heat_spread.length_m', 1.0)
        dp('heat_spread.max_radius_m', 5.0)
        dp('heat_spread.time_constant_s', 0.0)   # 0: 다 퍼진 상태 | >0: 시간에 따라 퍼짐
        dp('heat_spread.absorption', ['grass:1.0', 'tree:0.8', 'rock:0.5', 'sky:0.0'])
        dp('ground_truth_file', '')    # 열원 위치. 비우면 화면에 보이는 hot 라벨의 3D 중심
        dp('map_origin_in_world', [0.0, 0.0, 0.0, 0.0])   # eval_node 와 같은 뜻
        dp('target_frame', 'map')
        dp('camera_frame', '')         # 비우면 이미지 header.frame_id
        dp('camera_frame_convention', 'optical')  # optical | ros_body | usd

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.K = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.ground_truth = self._load_ground_truth(g('ground_truth_file'))
        self.sim = ThermalSimulator(self._make_params())
        self.heat_clock = HeatClock()
        self.id_to_label = {}
        self.extinguished = []          # /spray/status DONE 으로 받은 진압 지점 (map x, y, z)
        self.last_depth = None
        self.add_on_set_parameters_callback(self._on_params)

        self.pub_t = self.create_publisher(Image, g('thermal_topic'), 5)
        self.pub_c = self.create_publisher(Image, g('color_topic'), 5)
        self.pub_i = self.create_publisher(CameraInfo, g('thermal_info_topic'), 5)
        self.create_subscription(Image, g('seg_topic'), self._on_seg, qos_profile_sensor_data)
        # Isaac 쪽 QoS 가 best-effort 여도 받도록 sensor_data QoS 사용
        self.create_subscription(String, g('labels_topic'), self._on_labels,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, g('camera_info_topic'), self._on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, g('depth_topic'), self._on_depth, qos_profile_sensor_data)
        self.create_subscription(String, '/spray/status', self._on_spray_status, 10)
        self.create_service(SetBool, '~/set_dug', self._on_set_dug)
        self.get_logger().info(
            f"thermal_sim 시작: {g('seg_topic')} -> {g('thermal_topic')} "
            f"(time_of_day={g('time_of_day')}, ambient={g('ambient_c')}°C, "
            f"heat_spread={g('heat_spread.enabled')}, 정답 {len(self.ground_truth)}개)")

    # ------------------------------------------------------------------
    def _make_params(self, overrides=None):
        v = {n: self.get_parameter(n).value for n in (
            'ambient_c', 'time_of_day', 'default_cover_cm', 'exposed_delta_k',
            'rock_day_delta_k', 'rock_night_delta_k', 'ground_variation_k', 'noise_k',
            'blur_px_per_cm', 'fixed_deltas', 'dug_labels', 'heat_spread.enabled',
            'heat_spread.length_m', 'heat_spread.max_radius_m', 'heat_spread.absorption',
            'heat_spread.time_constant_s')}
        if overrides:
            v.update(overrides)
        fixed = self._parse_label_values('fixed_deltas', v['fixed_deltas'])
        absorption = self._parse_label_values('heat_spread.absorption',
                                              v['heat_spread.absorption'])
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
            heat_spread=HeatSpreadParams(
                enabled=bool(v['heat_spread.enabled']),
                length_m=float(v['heat_spread.length_m']),
                max_radius_m=float(v['heat_spread.max_radius_m']), absorption=absorption,
                time_constant_s=float(v['heat_spread.time_constant_s'])),
            dug_all=old.p.dug_all if old else False)

    def _parse_label_values(self, name, items):
        """["라벨:값", ...] -> {라벨: 값}"""
        out = {}
        for item in items or []:
            if not item:
                continue
            try:
                k, d = item.split(':')
                out[k.strip().lower()] = float(d)
            except ValueError:
                self.get_logger().warn(f'{name} 형식 오류(라벨:값): {item}')
        return out

    def _load_ground_truth(self, path):
        if not path:
            return []
        try:
            gts = load_gt_file(path)
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'정답 파일을 읽지 못해 화면의 hot 라벨로 대신합니다: {e}')
            return []
        origin = list(self.get_parameter('map_origin_in_world').value)
        if any(origin):
            for gt in gts:
                gt['position'] = [float(x) for x in world_to_map(gt['position'], origin)]
        return gts

    def _on_params(self, params):
        from rcl_interfaces.msg import SetParametersResult
        overrides = {p.name: p.value for p in params}
        try:
            if 'ground_truth_file' in overrides:
                self.ground_truth = self._load_ground_truth(overrides['ground_truth_file'])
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
    def _on_spray_status(self, msg):
        """꺼진 잔불은 이후 열화상에서 식은 것으로 그린다 (노드를 다시 띄우면 초기화)."""
        try:
            targets = extinguished_points(json.loads(msg.data))
        except (json.JSONDecodeError, AttributeError, KeyError, TypeError, ValueError):
            return
        for target in targets:
            if target not in self.extinguished:
                self.extinguished.append(target)
                self.get_logger().info(f'진압 지점 반영: {target}')

    @guarded
    def _on_labels(self, msg):
        try:
            self.id_to_label = parse_semantic_labels(json.loads(msg.data))
        except (json.JSONDecodeError, AttributeError) as e:
            self.get_logger().warn(f'semantic_labels 파싱 실패: {e}', throttle_duration_sec=5.0)

    def _on_depth(self, msg):
        self.last_depth = msg

    def _on_info(self, msg):
        self.K = Intrinsics.from_camera_info(msg)
        self.pub_i.publish(msg)

    def _camera_pose(self, header):
        """카메라 -> target_frame (R, t). TF 가 없으면 None."""
        target = self.get_parameter('target_frame').value
        source = self.get_parameter('camera_frame').value or header.frame_id
        for t in (Time.from_msg(header.stamp), Time()):   # 정확한 시각 -> 최신 순
            try:
                return transform_to_rt(self.tf_buffer.lookup_transform(target, source, t))
            except TransformException as e:
                err = e
        self.get_logger().warn(
            f'TF {target} <- {source} 없음: {err}. 정답 위치 대신 화면의 hot 라벨로 열 확산을 '
            '계산합니다.', throttle_duration_sec=10.0)
        return None

    def _world_points(self, seg_msg, shape):
        """열 확산용 (픽셀 좌표 H×W×3, 정답 위치). 계산할 수 없으면 (None, None)."""
        msg = self.last_depth
        reason = None
        if self.K is None or msg is None:
            reason = 'camera_info 또는 depth 대기 중'
        elif abs(Time.from_msg(msg.header.stamp).nanoseconds
                 - Time.from_msg(seg_msg.header.stamp).nanoseconds) > MAX_DEPTH_AGE_S * 1e9:
            reason = 'depth 와 세그멘테이션의 시각이 다름'
        elif (msg.height, msg.width) != shape:
            reason = 'depth 와 세그멘테이션의 해상도가 다름'
        if reason:
            self.get_logger().warn(f'열 확산을 건너뜁니다: {reason}', throttle_duration_sec=5.0)
            return None, None
        depth = imgmsg_to_numpy(msg).astype(np.float32)
        if msg.encoding == '16UC1':            # mm 단위 깊이 대응
            depth = depth / 1000.0
        h, w = shape
        K = self.K if (self.K.width, self.K.height) == (w, h) else self.K.scaled_to(w, h)
        pose = self._camera_pose(msg.header)
        if pose is None:                       # 거리만 필요하므로 카메라 좌표로도 계산할 수 있다
            return depth_to_points(depth, K, np.eye(3), np.zeros(3)), None
        R = pose[0] @ optical_to_frame_rotation(
            self.get_parameter('camera_frame_convention').value)
        return depth_to_points(depth, K, R, pose[1]), self.ground_truth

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
        if self.get_parameter('use_depth_mask').value and self.last_depth is not None:
            d = imgmsg_to_numpy(self.last_depth)
            if d.shape == seg.shape:
                valid = np.isfinite(d) & (d > 0)
        points = gts = None
        hs = self.sim.p.heat_spread
        extinguished = None
        if hs.enabled or self.extinguished:
            points, gts = self._world_points(msg, seg.shape)
            # TF 가 없으면 좌표가 카메라 기준이라 map 의 진압 지점과 비교할 수 없다
            if self.extinguished and self.last_depth is not None \
                    and self._camera_pose(self.last_depth.header) is not None:
                extinguished = self.extinguished
        elapsed = self.heat_clock.elapsed(Time.from_msg(msg.header.stamp).nanoseconds * 1e-9,
                                          hs.enabled and hs.time_constant_s > 0)
        temps = self.sim.render(seg, self.id_to_label, valid, points, gts, elapsed, extinguished)
        self.pub_t.publish(numpy_to_imgmsg(temps, '32FC1', msg.header))
        if self.pub_c.get_subscription_count() > 0:
            if self.get_parameter('color_mode').value == 'linear':
                color = colorize_temperature(temps, self.get_parameter('color_min_c').value,
                                             self.get_parameter('color_max_c').value)
            else:
                color = colorize_spec_thermal(temps)
                draw_color_bar(color, SPEC_TICKS)
            detector = ThresholdDetector(self.get_parameter('label_min_dt_k').value)
            draw_temperatures(color, detector.detect(temps, valid)[2])
            self.pub_c.publish(numpy_to_imgmsg(color, 'bgr8', msg.header))


def extinguished_points(status):
    """/spray/status 에서 꺼진 지점들. 착탄 판정 결과(extinguished)가 없으면 DONE 의 목표 좌표를 쓴다."""
    if 'extinguished' in status:
        found = status['extinguished']
    else:
        found = [status['target_map_xyz']] if status.get('state') == 'DONE' else []
    return [tuple(float(v) for v in p) for p in found if len(p) == 3]


def main(args=None):
    run(ThermalSimNode, args)


if __name__ == '__main__':
    main()
