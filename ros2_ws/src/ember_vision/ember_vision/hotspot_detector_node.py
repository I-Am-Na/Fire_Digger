"""hotspot_detector_node: 열화상 + 깊이 -> 의심 지점 3D 좌표 (map).

흐름: 온도 맵 -> ambient 대비 dT -> 임계값 + blob(OpenCV)
      -> blob 깊이(중앙값) + camera_info 로 카메라 좌표 3D
      -> TF 로 target_frame(map) 변환 -> 의심 지점 등록/병합 -> 마커

구독
  thermal_topic      (32FC1 °C)        thermal_sim_node 출력
  depth_topic        (32FC1 m)         Isaac depth (열화상과 같은 카메라·해상도 가정)
  camera_info_topic  (CameraInfo)
  rgb_topic          (rgb8)            연기 YOLO 를 쓰는 동안에만 구독
  result_topic       (String JSON)     inspection_node 판정 결과 -> 지점 상태 갱신
  algorithm_topic    (String)          "threshold" / "yolo" ... 웹 토글용 알고리즘 전환
  mission_state_topic(String JSON)     새 mission_id 가 오면 의심 지점 목록을 비운다 (이전 미션·IDLE 때 지점)
발행
  detections_topic   (String JSON)     프레임별 탐지 결과
  suspects_topic     (String JSON)     누적 의심 지점 목록 (2 Hz), 지금 미션의 mission_id 포함
  suspect_poses_topic(PoseArray)       같은 내용, 기본 메시지
  markers_topic      (MarkerArray)     rviz 표시 (노랑=의심, 빨강=확인, 초록=해제)
  debug_image_topic  (bgr8)            web_video_server 용 표시 영상 (연기 YOLO 는 RGB 위에 열을 칠하고 연기·열원 박스 표시,
                                       연기 박스는 화면에서만 기둥 꼭대기까지 늘림. detections 의 bbox 는 모델 그대로)
  algorithm_status_topic (String JSON) 실제 사용 중인 알고리즘·전환 성공 여부 (latched)
  stats_topic        (String JSON)     FPS, 처리 시간, 지연, 건너뛴 프레임 (stats_period_s 마다)

프레임 드랍 방어: max_rate_hz > 0 이면 그보다 빨리 들어오는 프레임은 건너뛴다.
화면 끝이나 능선·물체 윤곽에 걸려 잘린 열은 탐지 결과로만 내보내고 의심 지점으로 등록하지 않는다
(reject_cut_off). 로봇이 움직여 열원이 온전히 보이면 그때 등록한다.
구독 큐 깊이가 작아서(sensor_data QoS) 처리가 밀리면 오래된 프레임은 버려진다.

algorithm 파라미터를 실행 중에 바꾸면 탐지기가 바뀐다 (detection.register_detector 참고).
"""
import importlib
import json
import time
from collections import deque

import cv2
import numpy as np
from geometry_msgs.msg import Pose, PoseArray
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .detection import available_detectors, is_cut_off, make_detector, occluder_edges
from .geometry import (Intrinsics, apply_rt, backproject, optical_to_frame_rotation,
                       robust_depth, transform_to_rt)
from .image_utils import (SPEC_TICKS, colorize_spec_thermal, draw_color_bar, draw_label, dumps_safe,
                          guarded, imgmsg_to_numpy, numpy_to_imgmsg, overlay_heat, smoke_plume_box,
                          to_bgr8)
from .perf import PerfStats
from .tracking import (DEFAULT_COLOR, STATE_COLOR, SuspectRegistry, mission_update,
                       state_from_result)
from .ros_main import run

DETECTOR_PARAMS = ('delta_threshold_k', 'min_area_px', 'max_area_frac', 'morph_kernel_px')
YOLO_PARAMS = ('yolo_model', 'yolo_conf', 'yolo_imgsz', 'yolo_device')

SMOKE_COLOR = (255, 220, 120)          # 연기 박스 (BGR, 하늘색)

# 'yolo' 탐지기를 레지스트리에 등록 (ultralytics 는 실제로 쓸 때만 import)
importlib.import_module('.yolo_utils', __package__)


class HotspotDetectorNode(Node):
    def __init__(self):
        super().__init__('hotspot_detector_node')
        dp = self.declare_parameter
        dp('thermal_topic', '/thermal/image_raw')
        dp('depth_topic', '/camera/depth')
        dp('camera_info_topic', '/camera/camera_info')
        dp('rgb_topic', '/camera/rgb')
        dp('result_topic', '/inspection/result')
        dp('mission_state_topic', '/mission/state')
        dp('detections_topic', '/hotspot/detections')
        dp('suspects_topic', '/hotspot/suspects')
        dp('suspect_poses_topic', '/hotspot/suspect_poses')
        dp('markers_topic', '/hotspot/markers')
        dp('debug_image_topic', '/hotspot/debug_image')

        dp('target_frame', 'map')
        dp('camera_frame', '')                 # 비우면 이미지 header.frame_id 사용
        dp('camera_frame_convention', 'optical')  # optical | ros_body | usd
        dp('sync_slop_s', 0.1)

        dp('algorithm', 'threshold')
        dp('delta_threshold_k', 3.0)
        dp('min_area_px', 30)
        dp('max_area_frac', 0.3)
        dp('morph_kernel_px', 5)
        dp('min_depth_m', 0.15)              # INTERFACE_SPEC 1.2 깊이 유효 범위
        dp('max_depth_m', 15.0)

        dp('reject_cut_off', True)           # 화면 끝·능선에 잘린 열은 등록하지 않음
        dp('merge_radius_m', 0.5)
        dp('min_hits', 3)
        dp('candidate_timeout_s', 5.0)
        dp('algorithm_topic', '/hotspot/set_algorithm')
        dp('algorithm_status_topic', '/hotspot/algorithm_status')
        dp('stats_topic', '/hotspot/stats')
        dp('stats_period_s', 2.0)
        dp('log_stats', True)
        dp('max_rate_hz', 0.0)               # 0 = 제한 없음
        # algorithm=yolo 일 때만 사용 (기본은 OpenCV threshold)
        dp('yolo_model', '')                 # 비우면 패키지의 best.pt
        dp('yolo_conf', 0.35)
        dp('yolo_imgsz', 640)
        dp('yolo_device', '')                # '' 자동, 'cpu', '0'(GPU)

        g = self._p
        start_msg = 'detector ready'
        try:
            self.detector = self._build_detector({})
        except Exception as e:  # noqa: BLE001  (모델 파일 없음 등 -> OpenCV 로 시작)
            self.get_logger().error(f'탐지기 생성 실패({e}). threshold(OpenCV)로 시작합니다.')
            self.detector = self._build_detector({'algorithm': 'threshold'})
            start_msg = f"{g('algorithm')} 사용 불가, OpenCV 로 시작: {e}"
        self.registry = SuspectRegistry(g('merge_radius_m'), g('min_hits'),
                                        g('candidate_timeout_s'))
        self.mission_id = None
        self.K = None
        self.R_frame_opt = optical_to_frame_rotation(g('camera_frame_convention'))
        self.add_on_set_parameters_callback(self._on_params)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.pub_det = self.create_publisher(String, g('detections_topic'), 10)
        self.pub_sus = self.create_publisher(String, g('suspects_topic'), 10)
        self.pub_pose = self.create_publisher(PoseArray, g('suspect_poses_topic'), 10)
        self.pub_mk = self.create_publisher(MarkerArray, g('markers_topic'), 10)
        self.pub_dbg = self.create_publisher(Image, g('debug_image_topic'), 5)

        self.create_subscription(CameraInfo, g('camera_info_topic'), self._on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(String, g('result_topic'), self._on_result, 10)
        self.create_subscription(String, g('algorithm_topic'), self._on_algorithm, 10)
        self.create_subscription(  # 미션 관리 노드가 latched 로 보낸다 (INTERFACE_SPEC 2.1)
            String, g('mission_state_topic'), self._on_mission_state,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub_stats = self.create_publisher(String, g('stats_topic'), 10)
        self.perf = PerfStats()
        self._last_proc_t = 0.0
        self.create_timer(float(g('stats_period_s')), self._publish_stats)
        self.pub_status = self.create_publisher(
            String, g('algorithm_status_topic'),
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.rgb_buf = deque(maxlen=15)
        self.sub_rgb = None
        self._update_rgb_subscription(self.detector)
        self._publish_status(True, start_msg)
        self.sub_t = Subscriber(self, Image, g('thermal_topic'), qos_profile=qos_profile_sensor_data)
        self.sub_d = Subscriber(self, Image, g('depth_topic'), qos_profile=qos_profile_sensor_data)
        self.sync = ApproximateTimeSynchronizer([self.sub_t, self.sub_d], 10, g('sync_slop_s'))
        self.sync.registerCallback(self._on_frame)
        self.create_timer(0.5, self._publish_suspects)

        self._tf_warned = False
        self.get_logger().info(
            f"hotspot_detector 시작: algorithm={g('algorithm')} "
            f"(가능: {available_detectors()}), dT>{g('delta_threshold_k')} K, "
            f"target_frame={g('target_frame')}")

    def _p(self, name):
        return self.get_parameter(name).value

    # ------------------------------------------------------------------
    def _build_detector(self, overrides):
        name = overrides.get('algorithm', self._p('algorithm'))
        keys = DETECTOR_PARAMS + (YOLO_PARAMS if name == 'yolo' else ())
        params = {k: overrides.get(k, self._p(k)) for k in keys}
        return make_detector(name, **params)

    def _on_params(self, params):
        ov = {p.name: p.value for p in params}
        yolo_changed = self.detector.name == 'yolo' and any(k in ov for k in YOLO_PARAMS)
        rebuild = 'algorithm' in ov or yolo_changed or any(k in ov for k in DETECTOR_PARAMS)
        try:
            if rebuild:
                # 시작 때 YOLO 로딩에 실패했으면 파라미터와 실제 탐지기가 다르므로 실제 것을 기준으로 한다
                detector = self._build_detector({'algorithm': self.detector.name, **ov})
                self._update_rgb_subscription(detector)
                self.detector = detector
                self._publish_status(True, f'{self.detector.name} detector ready')
                self.get_logger().info(f'탐지기 갱신: {self.detector.name} {ov}')
            if 'camera_frame_convention' in ov:
                self.R_frame_opt = optical_to_frame_rotation(ov['camera_frame_convention'])
            self.registry.configure(ov.get('merge_radius_m'), ov.get('min_hits'),
                                    ov.get('candidate_timeout_s'))
        except Exception as e:  # noqa: BLE001
            if rebuild:
                self._publish_status(False, str(e))
            return SetParametersResult(successful=False, reason=str(e))
        return SetParametersResult(successful=True)

    def _publish_status(self, ready, message):
        self.pub_status.publish(String(data=dumps_safe(
            {'algorithm': self.detector.name, 'ready': ready, 'message': message})))

    def _on_rgb(self, msg):
        self.rgb_buf.append(msg)

    def _update_rgb_subscription(self, detector):
        """RGB 는 연기 YOLO 를 쓸 때만 받는다 (OpenCV 모드에서 대역폭·CPU 절약)."""
        need = getattr(detector, 'needs_rgb', False)
        if need and self.sub_rgb is None:
            self.sub_rgb = self.create_subscription(
                Image, self._p('rgb_topic'), self._on_rgb, qos_profile_sensor_data)
        elif not need and self.sub_rgb is not None:
            self.destroy_subscription(self.sub_rgb)
            self.sub_rgb = None
            self.rgb_buf.clear()

    def _rgb_near(self, stamp, size):
        """stamp 에 가장 가까운 RGB 를 BGR·(w, h) 크기로. sync_slop_s 안에 없으면 None."""
        def gap(m):
            return abs(Time.from_msg(m.header.stamp).nanoseconds - Time.from_msg(stamp).nanoseconds)
        msg = min(self.rgb_buf, key=gap, default=None)
        if msg is None or gap(msg) > self._p('sync_slop_s') * 1e9:
            return None
        bgr = to_bgr8(imgmsg_to_numpy(msg), msg.encoding)
        return bgr if bgr.shape[1::-1] == size else cv2.resize(bgr, size)

    @guarded
    def _on_algorithm(self, msg):
        name = msg.data.strip()
        r = self.set_parameters([Parameter('algorithm', value=name)])[0]
        if not r.successful:
            self.get_logger().warn(f'알고리즘 전환 실패: {r.reason}')

    def _publish_stats(self):
        st = self.perf.summary()
        st['algorithm'] = self.detector.name
        st['suspects'] = len(self.registry.visible())
        self.pub_stats.publish(String(data=dumps_safe(st)))
        if self._p('log_stats') and st['processed']:
            self.get_logger().info(
                f"[stats] {st['fps']} FPS, 처리 {st['proc_ms_mean']} ms (p95 {st['proc_ms_p95']}), "
                f"지연 {st['latency_ms_mean']} ms, 건너뜀 {st['skipped']}/{st['received']}")

    @guarded
    def _on_info(self, msg):
        self.K = Intrinsics.from_camera_info(msg)

    @guarded
    def _on_result(self, msg):
        try:
            r = json.loads(msg.data)
            sid = int(r['suspect_id'])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return
        state = state_from_result(r)
        if state is not None:
            self.registry.set_state(sid, state)

    @guarded
    def _on_mission_state(self, msg):
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if not isinstance(data, dict):
            return
        self.mission_id, started = mission_update(self.mission_id, data)
        if started:
            dropped = len(self.registry.visible())
            self.registry.reset()
            self.get_logger().info(
                f'새 미션 {self.mission_id}: 이전 의심 지점 {dropped}개를 비웁니다')
            self._publish_suspects()

    def _lookup(self, source_frame, stamp):
        """source_frame -> target_frame 변환 (R, t). 실패하면 None."""
        target = self._p('target_frame')
        if source_frame == target:
            return np.eye(3), np.zeros(3)
        for t in (Time.from_msg(stamp), Time()):   # 정확한 시각 -> 최신 순으로 시도
            try:
                return transform_to_rt(self.tf_buffer.lookup_transform(target, source_frame, t))
            except TransformException as e:
                err = e
        if not self._tf_warned:
            self.get_logger().warn(f'TF {target} <- {source_frame} 없음: {err}. '
                                   '카메라 좌표만 발행하고 의심 지점 등록은 건너뜁니다.')
            self._tf_warned = True
        return None

    # ------------------------------------------------------------------
    @guarded
    def _on_frame(self, thermal_msg, depth_msg):
        self.perf.received += 1
        if self.K is None:
            self.get_logger().warn('camera_info 대기 중', throttle_duration_sec=5.0)
            return
        t0 = time.monotonic()
        max_rate = float(self._p('max_rate_hz'))
        if max_rate > 0 and t0 - self._last_proc_t < 1.0 / max_rate:
            self.perf.skipped += 1
            return
        self._last_proc_t = t0
        temps = imgmsg_to_numpy(thermal_msg).astype(np.float32)
        depth = imgmsg_to_numpy(depth_msg).astype(np.float32)
        if depth_msg.encoding == '16UC1':      # mm 단위 깊이 대응
            depth = depth / 1000.0
        h, w = temps.shape
        if depth.shape != temps.shape:
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
        K = self.K if (self.K.width, self.K.height) == (w, h) else self.K.scaled_to(w, h)
        valid = np.isfinite(depth) & (depth > 0)

        bgr = None
        if getattr(self.detector, 'needs_rgb', False):
            bgr = self._rgb_near(thermal_msg.header.stamp, (w, h))
            if bgr is None:
                self.perf.skipped += 1
                self.get_logger().warn(
                    f"열화상과 시각이 맞는 RGB 가 없습니다 ({self._p('rgb_topic')})",
                    throttle_duration_sec=5.0)
                return
            ambient, dt, blobs = self.detector.detect(temps, valid, bgr=bgr, depth=depth, fx=K.fx)
        else:
            ambient, dt, blobs = self.detector.detect(temps, valid)

        frame = self._p('camera_frame') or thermal_msg.header.frame_id
        rt = self._lookup(frame, thermal_msg.header.stamp)
        now = Time.from_msg(thermal_msg.header.stamp).nanoseconds * 1e-9
        edges = occluder_edges(depth) if blobs and self._p('reject_cut_off') else None
        out = []
        for b in blobs:
            z = robust_depth(depth, b.core_mask, self._p('min_depth_m'), self._p('max_depth_m'))
            d = b.to_dict()
            d['depth_m'] = None if np.isnan(z) else round(z, 3)
            d['p_cam'] = d['p_map'] = d['suspect_id'] = None
            if not np.isnan(z):
                p_opt = backproject(b.u, b.v, z, K)
                p_cam = self.R_frame_opt @ p_opt
                d['p_cam'] = [round(float(x), 3) for x in p_cam]
                if rt is not None:
                    p_map = apply_rt(rt[0], rt[1], p_cam)
                    d['p_map'] = [round(float(x), 3) for x in p_map]
                    # 잘린 열은 진짜 열원 자리가 아닐 수 있다. 연기를 함께 본 것은 근거가 있으니 등록한다
                    if edges is not None and b.score is None and is_cut_off(b, dt, edges):
                        out.append(d)
                        continue
                    s = self.registry.update(p_map, b.peak_dt_k, b.peak_c, now,
                                             frame=self.perf.received, source=b.source,
                                             score=b.score, algorithm=self.detector.name,
                                             distance=z)
                    d['suspect_id'] = s.id
                    d['state'] = s.state
            out.append(d)
        self.registry.prune(now)
        proc_s = time.monotonic() - t0
        latency = (self.get_clock().now().nanoseconds * 1e-9) - now
        self.perf.add(proc_s, latency if 0 <= latency < 10 else None)

        self.pub_det.publish(String(data=dumps_safe({
            'stamp': round(now, 3), 'camera_frame': frame,
            'target_frame': self._p('target_frame'), 'algorithm': self.detector.name,
            'ambient_c': round(ambient, 2), 'proc_ms': round(proc_s * 1000, 1),
            'detections': out})))

        if self.pub_dbg.get_subscription_count() > 0:
            self.pub_dbg.publish(numpy_to_imgmsg(
                self._debug_image(temps, ambient, blobs, out, bgr), 'bgr8', thermal_msg.header))

    def _debug_image(self, temps, ambient, blobs, out, bgr=None):
        # 연기 모델은 기둥 아래쪽(학습 라벨 높이)만 잡으므로 화면에서만 위로 이어진 연기까지 늘린다
        plume = [smoke_plume_box(bgr, b.bbox) if bgr is not None and b.score is not None else None
                 for b in blobs]
        if bgr is not None:
            cores = [b.core_mask for b in blobs if b.source == 'thermal']
            img = overlay_heat(bgr, temps, temps - ambient > self._p('delta_threshold_k'),
                               [p for p in plume if p is not None],
                               np.any(cores, axis=0) if cores else None)
        else:
            img = colorize_spec_thermal(temps)
            draw_color_bar(img, SPEC_TICKS)
        placed = []
        for b, d, shown in zip(blobs, out, plume):
            state = d.get('state', 'candidate')
            r, g, bl = STATE_COLOR.get(state, DEFAULT_COLOR)
            col = (int(bl * 255), int(g * 255), int(r * 255))
            sid = d['suspect_id'] if d['suspect_id'] is not None else '-'
            dist = f" {d['depth_m']:.1f}m" if d['depth_m'] else ''
            # 연기 모델이면 연기 박스(하늘색)와 열원 박스(상태 색)를 따로 그린다
            smoke = bgr is not None and b.score is not None
            boxes = []
            if smoke:
                boxes.append((shown, SMOKE_COLOR, f'#{sid} smoke {b.score:.2f}'
                              + (dist if b.heat_bbox is None else '')))
            if not smoke or b.heat_bbox is not None:
                score = '' if smoke or b.score is None else f' {b.score:.2f}'
                boxes.append((b.heat_bbox or b.bbox, col, f'#{sid}{score} {b.peak_c:.1f}C{dist}'))
            for (x, y, w, h), color, text in boxes:
                cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
                under = smoke and color is col         # 연기를 가리지 않게 열원 글자는 아래에
                draw_label(img, text, x, y + h + 16 if under else y - 5, color=color, placed=placed)
        cv2.putText(img, f'ambient {ambient:.1f}C  [{self.detector.name}]', (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def _publish_suspects(self):
        items = self.registry.visible()
        frame = self._p('target_frame')
        stamp = self.get_clock().now().to_msg()
        self.pub_sus.publish(String(data=dumps_safe(
            {'frame_id': frame, 'mission_id': self.mission_id,
             'suspects': [s.to_dict() for s in items]})))

        pa = PoseArray()
        pa.header.frame_id = frame
        pa.header.stamp = stamp
        ma = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        for s in items:
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in s.position)
            pose.orientation.w = 1.0
            pa.poses.append(pose)
            r, g, b = STATE_COLOR.get(s.state, DEFAULT_COLOR)
            m = Marker()
            m.header.frame_id = frame
            m.header.stamp = stamp
            m.ns, m.id = 'hotspot', s.id
            m.type, m.action = Marker.CYLINDER, Marker.ADD
            m.pose = pose
            m.scale.x = m.scale.y = 0.4
            m.scale.z = 0.05
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, 0.8
            ma.markers.append(m)
            t = Marker()
            t.header = m.header
            t.ns, t.id = 'hotspot_text', s.id
            t.type, t.action = Marker.TEXT_VIEW_FACING, Marker.ADD
            t.pose.position.x, t.pose.position.y = pose.position.x, pose.position.y
            t.pose.position.z = pose.position.z + 0.4
            t.pose.orientation.w = 1.0
            t.scale.z = 0.2
            t.color.r = t.color.g = t.color.b = t.color.a = 1.0
            t.text = f'#{s.id} {s.state} dT{s.max_dt_k:.0f}K'
            ma.markers.append(t)
        self.pub_pose.publish(pa)
        self.pub_mk.publish(ma)


def main(args=None):
    run(HotspotDetectorNode, args)


if __name__ == '__main__':
    main()
