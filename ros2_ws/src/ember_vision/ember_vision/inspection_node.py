"""inspection_node: 굴착 전후 스냅샷 + 재측정 판정 + 보고.

미션 관리(다른 팀원)가 부르는 방법 두 가지
  1) 명령 토픽 command_topic (std_msgs/String): "before 3", "after 3"
     before 에 id 가 없으면 target_id 또는 가장 뜨거운 의심 지점,
     after 에 id 가 없으면 진행 중인 측정(하나일 때)을 쓴다.
  2) 서비스: ~/capture_before, ~/capture_after (std_srvs/Trigger)
     목표 id 는 target_id_topic (std_msgs/Int32) 로 미리 지정

before: 목표 지점을 열화상에 투영해 주변 반경 roi_radius_m 의 최고 온도를 재고
        RGB·열화상 사진을 저장
after : 같은 방식으로 다시 재고 판정(confirmed / cleared / inconclusive), 사진 저장,
        report.json + 비교 이미지(compare.png) 저장, result_topic 발행

거부하는 경우 (파일을 쓰지 않고 result_topic 에 status=error 로 알림)
  - before 없이 after, 굴착 전과 같은 영상 프레임으로 after
  - 열화상 프레임이 max_frame_age_s 보다 오래됨 (영상 멈춤)
  - 목표가 화면 밖이거나 TF 가 없음 (allow_frame_max=false 일 때)
  - 의심 지점 목록에 없는 id

저장 위치: <output_dir>/<노드시작시각>/suspect_<id>_<HHMMSS>/   (측정마다 새 폴더)
          <output_dir>/<노드시작시각>/reports.jsonl (모든 판정 한 줄씩)
snapshot_url_base 를 주면 result JSON 에 사진 URL 이 들어간다 (웹 전/후 비교 모달용).
"""
import json
import os
import time

import cv2
import numpy as np
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Int32, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .detection import estimate_ambient
from .geometry import (Intrinsics, apply_rt, optical_to_frame_rotation, project,
                       transform_to_rt)
from .image_utils import (colorize_temperature, dumps_safe, guarded, imgmsg_to_numpy,
                          numpy_to_imgmsg, to_bgr8, write_image)
from .tracking import DEFAULT_COLOR, STATE_COLOR
from .verification import (InspectionError, InspectionSession, measure_frame_max, measure_roi,
                           new_attempt_dir)
from .ros_main import run


class InspectionNode(Node):
    def __init__(self):
        super().__init__('inspection_node')
        dp = self.declare_parameter
        dp('thermal_topic', '/thermal/image_raw')
        dp('rgb_topic', '/camera/rgb')
        dp('depth_topic', '/camera/depth')
        dp('camera_info_topic', '/camera/camera_info')
        dp('suspects_topic', '/hotspot/suspects')
        dp('command_topic', '/inspection/command')
        dp('target_id_topic', '/inspection/target_id')
        dp('result_topic', '/inspection/result')
        dp('markers_topic', '/inspection/markers')
        dp('compare_image_topic', '/inspection/compare_image')

        dp('target_frame', 'map')
        dp('camera_frame', '')
        dp('camera_frame_convention', 'optical')
        dp('roi_radius_m', 0.3)
        dp('rise_threshold_k', 5.0)
        dp('abs_confirm_dt_k', 30.0)
        dp('output_dir', os.path.expanduser('~/wildfire_snapshots'))
        dp('save_raw_thermal', True)
        # 웹 서버(다른 PC)가 사진을 가져갈 주소. 예: http://192.168.10.12:8081
        # 비우면 URL 없이 파일 이름만 보낸다. launch 의 snapshot_http 가 이 폴더를 서비스한다.
        dp('snapshot_url_base', '')
        dp('color_min_c', 5.0)
        dp('color_max_c', 60.0)

        dp('max_frame_age_s', 2.0)          # 이보다 오래된 열화상 프레임이면 측정 거부 (0=검사 안 함)
        dp('allow_frame_max', False)        # 목표가 화면에 없을 때 화면 최댓값으로라도 잴지

        g = self._p
        self.output_dir = os.path.expanduser(g('output_dir'))
        self.session_dir = os.path.join(self.output_dir, time.strftime('%Y%m%d_%H%M%S'))
        os.makedirs(self.session_dir, exist_ok=True)
        self.R_frame_opt = optical_to_frame_rotation(g('camera_frame_convention'))

        self.latest = {}          # 'thermal' | 'rgb' | 'depth' -> msg
        self.K = None
        self.suspects = {}        # id -> dict
        self.smoke_ids = set()    # 연기만 보인 적이 있는 지점. 열이 없어도 해제하지 않는다
        self.suspects_frame = self._p('target_frame')
        self.target_id = None
        self.session = InspectionSession(g('rise_threshold_k'), g('abs_confirm_dt_k'))
        self.verdicts = {}        # id -> 판정 dict (마커용)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        for key, topic in (('thermal', 'thermal_topic'), ('rgb', 'rgb_topic'),
                           ('depth', 'depth_topic')):
            self.create_subscription(Image, g(topic), self._store(key), qos_profile_sensor_data)
        self.create_subscription(CameraInfo, g('camera_info_topic'), self._on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(String, g('suspects_topic'), self._on_suspects, 10)
        self.create_subscription(String, g('command_topic'), self._on_command, 10)
        self.create_subscription(Int32, g('target_id_topic'), self._on_target, 10)
        self.pub_res = self.create_publisher(String, g('result_topic'), 10)
        self.pub_mk = self.create_publisher(MarkerArray, g('markers_topic'), 10)
        self.pub_cmp = self.create_publisher(Image, g('compare_image_topic'), 1)
        self.create_service(Trigger, '~/capture_before', self._srv('before'))
        self.create_service(Trigger, '~/capture_after', self._srv('after'))
        self.get_logger().info(f'inspection 시작: 저장 위치 {self.session_dir}')

    def _p(self, name):
        return self.get_parameter(name).value

    # ---------------------------------------------------------------- 입력
    def _store(self, key):
        def cb(msg):
            self.latest[key] = msg
        return cb

    @guarded
    def _on_info(self, msg):
        self.K = Intrinsics.from_camera_info(msg)

    def _on_suspects(self, msg):
        try:
            data = json.loads(msg.data)
            self.suspects = {int(s['id']): s for s in data['suspects']}
            self.suspects_frame = data.get('frame_id', self._p('target_frame'))
            self.smoke_ids &= set(self.suspects)
            self.smoke_ids |= {i for i, s in self.suspects.items() if s.get('source') == 'smoke'}
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass

    def _on_target(self, msg):
        self.target_id = int(msg.data)

    def _on_command(self, msg):
        parts = msg.data.strip().split()
        if not parts or parts[0] not in ('before', 'after'):
            self.get_logger().warn(f'알 수 없는 명령: "{msg.data}" (예: "before 3", "after 3")')
            return
        sid = int(parts[1]) if len(parts) > 1 and parts[1].lstrip('-').isdigit() else None
        ok, text = self.capture(parts[0], sid)
        (self.get_logger().info if ok else self.get_logger().warn)(text)
        if not ok:
            self._publish_result({'suspect_id': sid, 'status': 'error', 'phase': parts[0],
                                  'message': text})

    def _srv(self, phase):
        def cb(_req, res):
            res.success, res.message = self.capture(phase, None)
            return res
        return cb

    # ---------------------------------------------------------------- 측정
    def _pick_before_target(self, sid):
        if sid is None:
            sid = self.target_id
        if sid is None:
            cands = [s for s in self.suspects.values() if s.get('state') in ('suspect', 'inspecting')]
            if cands:
                sid = int(max(cands, key=lambda s: s.get('max_dt_k') or 0)['id'])
        return sid

    def _pick_after_target(self, sid):
        sid = self.session.resolve_after_sid(sid)
        if sid is None and self.target_id in self.session.pending:
            sid = self.target_id
        return sid

    def _fresh_thermal(self):
        tmsg = self.latest.get('thermal')
        if tmsg is None:
            raise InspectionError('열화상 영상이 아직 없습니다')
        stamp = Time.from_msg(tmsg.header.stamp).nanoseconds * 1e-9
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        max_age = float(self._p('max_frame_age_s'))
        if max_age > 0 and age > max_age:
            raise InspectionError(f'열화상 프레임이 {age:.1f} s 전 것입니다 (영상이 멈췄는지 확인)')
        return tmsg, stamp

    def _measure(self, tmsg, sid):
        """목표 지점을 열화상에 투영해 주변 온도를 잰다."""
        temps = imgmsg_to_numpy(tmsg).astype(np.float32)
        h, w = temps.shape
        valid = None
        dmsg = self.latest.get('depth')
        if dmsg is not None:
            d = imgmsg_to_numpy(dmsg)
            if d.shape == temps.shape:
                valid = np.isfinite(d) & (d > 0)
        ambient = estimate_ambient(temps, valid)

        why = None
        s = self.suspects.get(sid)
        if self.K is None:
            why = 'camera_info 없음'
        else:
            K = self.K if (self.K.width, self.K.height) == (w, h) else self.K.scaled_to(w, h)
            frame = self._p('camera_frame') or tmsg.header.frame_id
            try:
                tf = self.tf_buffer.lookup_transform(frame, self.suspects_frame, Time())
                R, t = transform_to_rt(tf)
                p_opt = self.R_frame_opt.T @ apply_rt(R, t, s['position'])
                uv = project(p_opt, K)
                if uv is not None and 0 <= uv[0] < w and 0 <= uv[1] < h:
                    r_px = K.fx * self._p('roi_radius_m') / p_opt[2]
                    m = measure_roi(temps, ambient, uv[0], uv[1], r_px)
                    if m is not None:
                        return m, temps
                why = '목표가 화면 밖'
            except TransformException as e:
                why = f'TF 실패 ({e})'
        if not self._p('allow_frame_max'):
            raise InspectionError(f'#{sid} 측정 불가: {why}. 카메라가 목표를 보게 한 뒤 다시 시도하세요')
        self.get_logger().warn(f'#{sid}: {why}. 화면 최댓값으로 측정합니다 (판정은 inconclusive)')
        m = measure_frame_max(temps, ambient, radius_px=max(w, h) / 40)
        if m is None:
            raise InspectionError('유효한 열화상 픽셀이 없습니다')
        return m, temps

    def _images(self, temps, m):
        """저장용 RGB, 열화상 컬러(측정 원 표시)."""
        rgb = None
        if 'rgb' in self.latest:
            msg = self.latest['rgb']
            rgb = to_bgr8(imgmsg_to_numpy(msg), msg.encoding).copy()
        th = colorize_temperature(temps, self._p('color_min_c'), self._p('color_max_c'))
        cv2.circle(th, (int(m.u), int(m.v)), int(m.radius_px), (255, 255, 255), 2)
        cv2.putText(th, f'peak {m.peak_c:.1f}C  dT {m.peak_dt_k:+.1f}K',
                    (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        if rgb is not None:
            if rgb.shape[:2] != th.shape[:2]:
                rgb = cv2.resize(rgb, (th.shape[1], th.shape[0]))
            cv2.circle(rgb, (int(m.u), int(m.v)), int(m.radius_px), (0, 255, 255), 2)
        return rgb, th

    def _save(self, d, phase, rgb, th, temps):
        if rgb is not None:
            write_image(os.path.join(d, f'{phase}_rgb.png'), rgb)
        write_image(os.path.join(d, f'{phase}_thermal.png'), th)
        if self._p('save_raw_thermal'):
            np.save(os.path.join(d, f'{phase}_thermal_c.npy'), temps)

    # ---------------------------------------------------------------- 캡처
    def capture(self, phase, sid):
        try:
            return self._capture(phase, sid)
        except InspectionError as e:
            return False, str(e)
        except Exception as e:  # noqa: BLE001  (디스크 오류 등으로 노드가 죽지 않게)
            self.get_logger().error(f'{phase} 처리 중 오류: {e!r}')
            return False, f'{phase} 처리 중 오류: {e!r}'

    def _capture(self, phase, sid):
        tmsg, fstamp = self._fresh_thermal()
        if phase == 'before':
            sid = self._pick_before_target(sid)
            if sid is None:
                raise InspectionError('목표 의심 지점이 없습니다 (id 를 지정하세요)')
        else:
            sid = self._pick_after_target(sid)
            self.session.check_finish(sid, fstamp)     # 파일 쓰기 전에 순서 확인
        if sid not in self.suspects:
            raise InspectionError(f'#{sid} 는 의심 지점 목록에 없습니다 (현재: {sorted(self.suspects)})')

        m, temps = self._measure(tmsg, sid)
        rgb, th = self._images(temps, m)
        rec = {'time': round(fstamp, 3), 'measurement': m.to_dict()}
        position = self.suspects[sid].get('position')

        if phase == 'before':
            d = new_attempt_dir(self.session_dir, sid, time.strftime('%H%M%S'))
            self._save(d, 'before', rgb, th, temps)
            self.session.start(sid, m, fstamp, d, extra={'rec': rec, 'rgb': rgb, 'thermal': th},
                               smoke=sid in self.smoke_ids)
            self._publish_result({'suspect_id': sid, 'status': 'inspecting',
                                  'position': position, 'before': rec,
                                  'snapshot_dir': os.path.relpath(d, self.output_dir),
                                  'urls': self._urls(d, sorted(os.listdir(d)))})
            return True, (f'#{sid} 굴착 전 측정: 최고 {m.peak_c:.1f}°C, '
                          f'주변 대비 {m.peak_dt_k:+.1f} K ({m.method}) -> {d}')

        verdict, reason, p = self.session.finish(sid, m, fstamp)
        d = p.attempt_dir
        self._save(d, 'after', rgb, th, temps)
        report = {
            'suspect_id': sid, 'verdict': verdict, 'reason': reason,
            'frame_id': self.suspects_frame, 'position': position,
            'before': p.extra['rec'], 'after': rec,
            'temperature_rise_k': round(m.peak_c - p.before.peak_c, 2),
        }
        cmp_img = self._compare_image(p.extra, rgb, th, sid, verdict)
        write_image(os.path.join(d, 'compare.png'), cmp_img)
        report['files'] = sorted(set(os.listdir(d)) | {'report.json'})
        report['snapshot_dir'] = os.path.relpath(d, self.output_dir)
        report['urls'] = self._urls(d, report['files'])
        with open(os.path.join(d, 'report.json'), 'w', encoding='utf-8') as f:
            f.write(dumps_safe(report))
        with open(os.path.join(self.session_dir, 'reports.jsonl'), 'a', encoding='utf-8') as f:
            f.write(dumps_safe(report) + '\n')

        self.pub_cmp.publish(numpy_to_imgmsg(cmp_img, 'bgr8', tmsg.header))
        self._publish_result(report)
        if position is not None:
            self.verdicts[sid] = report
            self._publish_markers()
        return True, f'#{sid} 판정: {verdict} ({reason}) -> {d}'

    def _compare_image(self, before, rgb_a, th_a, sid, verdict):
        h, w = th_a.shape[:2]
        blank = np.zeros((h, w, 3), np.uint8)
        rgb_b = before['rgb'] if before['rgb'] is not None else blank
        rgb_a = rgb_a if rgb_a is not None else blank
        top = np.hstack([cv2.resize(rgb_b, (w, h)), cv2.resize(rgb_a, (w, h))])
        bot = np.hstack([cv2.resize(before['thermal'], (w, h)), th_a])
        img = np.vstack([top, bot])
        r, g, b = STATE_COLOR.get(verdict, DEFAULT_COLOR)
        col = (int(b * 255), int(g * 255), int(r * 255))
        cv2.putText(img, 'BEFORE', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(img, 'AFTER', (w + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(img, f'#{sid} {verdict.upper()}', (w + 10, 2 * h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
        return img

    def _urls(self, d, names):
        base = self._p('snapshot_url_base').rstrip('/')
        if not base:
            return None
        rel = os.path.relpath(d, self.output_dir).replace(os.sep, '/')
        return {n: f'{base}/{rel}/{n}' for n in names if n.endswith(('.png', '.json'))}

    def _publish_result(self, d):
        self.pub_res.publish(String(data=dumps_safe(d)))

    def _publish_markers(self):
        ma = MarkerArray()
        frame = self.suspects_frame
        for key, rep in self.verdicts.items():
            r, g, b = STATE_COLOR.get(rep['verdict'], DEFAULT_COLOR)
            m = Marker()
            m.header.frame_id = frame
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns, m.id = 'verdict', int(key)
            m.type, m.action = Marker.SPHERE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (
                float(v) for v in rep['position'])
            m.pose.position.z += 0.2
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.25
            m.color.r, m.color.g, m.color.b, m.color.a = float(r), float(g), float(b), 1.0
            ma.markers.append(m)
        self.pub_mk.publish(ma)


def main(args=None):
    run(InspectionNode, args)


if __name__ == '__main__':
    main()
