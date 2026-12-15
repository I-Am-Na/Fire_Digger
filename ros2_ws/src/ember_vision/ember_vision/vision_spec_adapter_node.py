"""ember_vision ↔ docs/INTERFACE_SPEC.md(2.1·2.3·2.4절) 경계 어댑터 노드.
역할: /hotspot/suspects·/mission/state 결합, 알고리즘 전환 및 /vision/capture_verify 2차 재검증을 처리한다.
      stage 판정(default_stage=auto): 노출 확정 온도 미만 열원(지중 잔불)·연기 → suspect, 이상 → confirmed.
연동: /ember/detected, /vision/capture_verify, /vision/set_algorithm, /vision/algorithm_status.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
import time

import cv2
import numpy as np

from .image_utils import dumps_safe, guarded, imgmsg_to_numpy, to_bgr8

SPEC_TO_INTERNAL_ALGO = {'opencv': 'threshold', 'yolo': 'yolo'}
STAGE_RANK = {'suspect': 0, 'confirmed': 1}
STAGE_MODES = ('auto', 'suspect', 'confirmed')
INTERNAL_TO_SPEC_ALGO = {'threshold': 'opencv', 'opencv': 'opencv', 'yolo': 'yolo'}


def utc_now_iso() -> str:
    """UTC ISO 8601 밀리초 타임스탬프를 반환한다."""
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z'


def spec_to_internal_algorithm(name: str) -> str | None:
    """INTERFACE_SPEC 알고리즘명(opencv|yolo)을 hotspot_detector 내부명으로 변환한다."""
    return SPEC_TO_INTERNAL_ALGO.get(str(name).strip().lower())


def internal_to_spec_algorithm(name: str) -> str:
    """hotspot_detector 내부 알고리즘명을 INTERFACE_SPEC Enum(opencv|yolo)으로 정규화한다."""
    return INTERNAL_TO_SPEC_ALGO.get(str(name).strip().lower(), 'opencv')


def estimate_confidence(max_dt_k: float, hits: int = 3) -> float:
    """OpenCV 탐지 결과(dT, 누적 프레임 수)를 0.0~1.0 신뢰도로 정규화한다."""
    dt_score = min(1.0, max(0.0, float(max_dt_k) / 80.0))
    hit_score = min(1.0, max(0.0, float(hits) / 5.0))
    return round(min(1.0, max(0.1, 0.7 * dt_score + 0.3 * hit_score)), 3)


class SpecAdapterCore:
    """ROS 비의존 상태 관리·중복 제거·/ember/detected 페이로드 빌더."""

    def __init__(
        self,
        merge_radius_m: float = 0.5,
        require_patrol: bool = True,
        default_stage: str = 'auto',
        expose_confirm_temp_c: float = 180.0,
        expose_confirm_dt_k: float = 120.0,
    ):
        self.merge_radius_m = float(merge_radius_m)
        self.require_patrol = bool(require_patrol)
        # auto: 온도로 판정 (지중 잔불 → suspect → 굴착, 노출 잔불 → confirmed → 즉시 업로드)
        # suspect / confirmed: 열화상 탐지 전체를 해당 stage 로 강제 (테스트·1차 호환용)
        self.default_stage = default_stage if default_stage in STAGE_MODES else 'auto'
        self.expose_confirm_temp_c = float(expose_confirm_temp_c)
        self.expose_confirm_dt_k = float(expose_confirm_dt_k)

        self.mission_id: str | None = None
        self.mission_state: str = 'IDLE'
        self.algorithm: str = 'opencv'
        self._reported_ids: dict[int, int] = {}      # 지점 id -> 보고한 stage 순위
        self._reported_positions: list[tuple[float, float, float, int]] = []
        self._pending_before: dict | None = None     # 직전 BEFORE_EXCAVATE 기록

    def on_mission_state(self, data: dict) -> bool:
        """/mission/state JSON 반영. 새 mission_id 진입 시 중복 제거 캐시를 초기화한다."""
        state = str(data.get('state') or 'IDLE')
        mid = data.get('mission_id')
        mid_str = str(mid) if isinstance(mid, str) and mid else None

        reset = False
        if mid_str is not None and mid_str != self.mission_id:
            self._reported_ids.clear()
            self._reported_positions.clear()
            self._pending_before = None
            self.mission_id = mid_str
            reset = True
        elif state == 'IDLE' and mid_str is None:
            self.mission_id = None
            self._pending_before = None

        self.mission_state = state
        return reset

    def set_algorithm(self, raw_payload: str) -> tuple[bool, str | None, dict | None]:
        """/vision/set_algorithm 페이로드를 해석해 (성공여부, 내부알고리즘명, 오류 status) 반환.

        요청이 올바르면 status 는 None 이다. 모델 로딩이 실패할 수 있으므로 전환 여부는
        on_detector_status 로 탐지기의 보고를 받은 뒤에만 확정한다.
        """
        requested = ''
        text = str(raw_payload).strip()
        if text.startswith('{'):
            try:
                obj = json.loads(text)
                requested = str(obj.get('algorithm', '')).strip().lower()
            except json.JSONDecodeError:
                requested = ''
        else:
            requested = text.lower()

        internal = spec_to_internal_algorithm(requested)
        if internal is None:
            return False, None, {
                'algorithm': self.algorithm,
                'ready': False,
                'message': f"Unsupported algorithm '{requested}' (allowed: opencv, yolo)",
            }
        return True, internal, None

    def on_detector_status(self, data: dict) -> dict:
        """탐지기가 실제로 쓰는 알고리즘을 반영하고 /vision/algorithm_status 내용을 만든다."""
        self.algorithm = internal_to_spec_algorithm(data.get('algorithm', ''))
        return {
            'algorithm': self.algorithm,
            'ready': bool(data.get('ready', False)),
            'message': str(data.get('message', '')),
        }

    def is_exposed_temp(self, max_temp_c: float, max_dt_k: float) -> bool:
        """노출 잔불 확정 기준(절대 온도 또는 주변 대비 온도차) 충족 여부. 굴착 후 재검증과 같은 기준."""
        return max_temp_c >= self.expose_confirm_temp_c or max_dt_k >= self.expose_confirm_dt_k

    def _stage(self, source: str, max_temp_c: float = 0.0, max_dt_k: float = 0.0) -> str:
        """탐지 지점의 보고 stage 를 정한다.

        - 연기만 보인 지점(열화상 근거 없음)은 항상 suspect.
        - auto: 노출 확정 기준 이상이면 confirmed, 미만(지중 잔불 55~95°C 등)이면 suspect.
        - suspect / confirmed: 열화상 탐지를 해당 stage 로 강제.
        """
        if source == 'smoke':
            return 'suspect'
        if self.default_stage == 'auto':
            return 'confirmed' if self.is_exposed_temp(max_temp_c, max_dt_k) else 'suspect'
        return self.default_stage

    def _is_duplicate_pos(self, x: float, y: float, z: float, rank: int) -> bool:
        r2 = self.merge_radius_m * self.merge_radius_m
        for px, py, pz, reported in self._reported_positions:
            if reported >= rank and (x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2 <= r2:
                return True
        return False

    def is_duplicate(self, item: dict) -> bool:
        """같거나 높은 stage 로 이미 보고한 ID 또는 merge_radius_m 이내 근접 좌표인지 검사한다."""
        rank = STAGE_RANK[item['stage']]
        if self._reported_ids.get(int(item['id']), -1) >= rank:
            return True
        return self._is_duplicate_pos(float(item['x']), float(item['y']), float(item['z']), rank)

    def collect_new_suspects(self, suspects_payload: dict) -> list[dict]:
        """보고 대상인 신규 열원 후보만 추려낸다 (cleared/candidate 상태 제외)."""
        if self.require_patrol:
            if self.mission_state != 'PATROL' or not self.mission_id:
                return []

        items = suspects_payload.get('suspects')
        if not isinstance(items, list):
            return []

        fresh = []
        for s in items:
            if not isinstance(s, dict):
                continue
            state = str(s.get('state', 'suspect'))
            if state not in ('suspect', 'confirmed'):
                continue
            sid = s.get('id')
            pos = s.get('position')
            if sid is None or not isinstance(pos, (list, tuple)) or len(pos) < 3:
                continue
            sid_int = int(sid)
            peak_c = float(s.get('last_peak_c', 0.0) or 0.0)
            dt_k = float(s.get('max_dt_k', 0.0) or 0.0)
            stage = self._stage(str(s.get('source', 'thermal')), peak_c, dt_k)
            rank = STAGE_RANK[stage]
            if self._reported_ids.get(sid_int, -1) >= rank:
                continue
            x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                continue
            if self._is_duplicate_pos(x, y, z, rank):
                self._reported_ids[sid_int] = rank
                continue
            fresh.append({
                'id': sid_int,
                'x': round(x, 3),
                'y': round(y, 3),
                'z': round(z, 3),
                'max_temp_c': round(peak_c, 2),
                'max_dt_k': dt_k,
                'hits': int(s.get('hits', 3)),
                'stage': stage,
                'score': s.get('score'),
                'algorithm': internal_to_spec_algorithm(s.get('algorithm') or self.algorithm),
            })
        return fresh

    def mark_reported(self, item: dict) -> None:
        """보고 완료된 열원을 캐시에 기록한다."""
        rank = STAGE_RANK[item['stage']]
        self._reported_ids[int(item['id'])] = rank
        self._reported_positions.append(
            (float(item['x']), float(item['y']), float(item['z']), rank))

    def build_detected_payload(
        self,
        item: dict,
        rgb_path: str | None,
        thermal_path: str | None,
        detected_at: str | None = None,
        before_rgb_path: str | None = None,
        before_thermal_path: str | None = None,
    ) -> dict:
        """INTERFACE_SPEC 2.3절 /ember/detected JSON 페이로드를 생성한다."""
        score = item.get('score')
        if score is None or item['algorithm'] != 'yolo':
            confidence = estimate_confidence(item.get('max_dt_k', 0.0), item.get('hits', 3))
        else:
            confidence = round(min(1.0, max(0.0, float(score))), 3)
        return {
            'mission_id': item.get('mission_id') or self.mission_id or 'standalone',
            'stage': item['stage'],
            'x': float(item['x']),
            'y': float(item['y']),
            'z': float(item['z']),
            'max_temp_c': float(item['max_temp_c']),
            'confidence': confidence,
            'algorithm': item['algorithm'],
            'rgb_path': rgb_path,
            'thermal_path': thermal_path,
            'before_rgb_path': before_rgb_path,
            'before_thermal_path': before_thermal_path,
            'detected_at': detected_at or utc_now_iso(),
        }

    def handle_capture_verify(
        self,
        mode: str,
        mission_id: str,
        suspect_xyz: tuple[float, float, float],
        max_temp_c: float,
        peak_dt_k: float,
        rgb_path: str,
        thermal_path: str,
        detected_at: str | None = None,
        frame_stamp: float | None = None,
        measurement_method: str = 'projected',
    ) -> tuple[bool, bool, str, dict | None]:
        """/vision/capture_verify 핵심 상태·판정 처리 (ROS 비의존).

        Returns:
            (success, verified, message, confirmed_detected_payload_or_None)
        """
        mode_u = str(mode).strip().upper()
        mid = str(mission_id).strip() or self.mission_id or 'standalone'
        sx, sy, sz = (round(float(suspect_xyz[0]), 3),
                      round(float(suspect_xyz[1]), 3),
                      round(float(suspect_xyz[2]), 3))
        temp_c = round(float(max_temp_c), 2)
        dt_k = float(peak_dt_k)

        if mode_u not in ('BEFORE_EXCAVATE', 'AFTER_EXCAVATE'):
            return False, False, f"Unsupported mode '{mode}' (expected BEFORE_EXCAVATE or AFTER_EXCAVATE)", None

        if measurement_method != 'projected':
            return (
                False,
                False,
                f'Target ROI projection required (got method={measurement_method})',
                None,
            )

        if mode_u == 'BEFORE_EXCAVATE':
            self._pending_before = {
                'mission_id': mid,
                'suspect_xyz': (sx, sy, sz),
                'max_temp_c': temp_c,
                'rgb_path': rgb_path,
                'thermal_path': thermal_path,
                'frame_stamp': frame_stamp,
            }
            return True, False, f'BEFORE_EXCAVATE captured ({temp_c:.1f}C)', None

        # AFTER_EXCAVATE: 굴착 전과 동일하거나 오래된 프레임 재사용 금지
        before = self._pending_before
        if before is not None and before.get('frame_stamp') is not None:
            if frame_stamp is None or frame_stamp <= before['frame_stamp']:
                return (
                    False,
                    False,
                    'Stale thermal frame: AFTER_EXCAVATE requires a newer frame than BEFORE_EXCAVATE',
                    None,
                )

        verified = self.is_exposed_temp(temp_c, dt_k)
        if not verified:
            before_t = before['max_temp_c'] if before else None
            delta_str = f', delta={temp_c - before_t:+.1f}C' if before_t is not None else ''
            return True, False, f'AFTER_EXCAVATE not exposed ({temp_c:.1f}C{delta_str})', None

        before_rgb = before['rgb_path'] if before else None
        before_thermal = before['thermal_path'] if before else None
        item = {
            'mission_id': mid,
            'stage': 'confirmed',
            'x': sx,
            'y': sy,
            'z': sz,
            'max_temp_c': temp_c,
            'max_dt_k': max(dt_k, 0.0),
            'hits': 5,
            'algorithm': self.algorithm,
            'score': None,
        }
        payload = self.build_detected_payload(
            item,
            rgb_path=rgb_path,
            thermal_path=thermal_path,
            detected_at=detected_at,
            before_rgb_path=before_rgb,
            before_thermal_path=before_thermal,
        )
        self._reported_positions.append((sx, sy, sz, STAGE_RANK['confirmed']))
        self._pending_before = None
        return True, True, f'AFTER_EXCAVATE confirmed ({temp_c:.1f}C)', payload


def _save_jpeg(path: str, img_bgr: np.ndarray) -> bool:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return bool(cv2.imwrite(path, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90]))


def _make_placeholder_bgr(label: str) -> np.ndarray:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, label, (24, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2, cv2.LINE_AA)
    return img


class VisionSpecAdapterNode:
    """런타임에만 rclpy를 import하여 ROS 없이도 모듈 테스트를 허용한다."""


def _create_ros_node_class():
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformException, TransformListener

    from .detection import estimate_ambient
    from .geometry import Intrinsics, apply_rt, optical_to_frame_rotation, project, transform_to_rt
    from .verification import measure_roi

    try:
        from ember_interfaces.srv import CaptureVerify
    except ImportError:
        CaptureVerify = None

    class _VisionSpecAdapterNode(Node):
        def __init__(self):
            super().__init__('vision_spec_adapter_node')
            dp = self.declare_parameter
            dp('suspects_topic', '/hotspot/suspects')
            dp('mission_state_topic', '/mission/state')
            dp('rgb_topic', '/camera/rgb')
            dp('thermal_color_topic', '/camera/thermal_fake')
            dp('thermal_raw_topic', '/thermal/image_raw')
            dp('camera_info_topic', '/camera/camera_info')
            dp('detected_topic', '/ember/detected')
            dp('set_algorithm_topic', '/vision/set_algorithm')
            dp('internal_algorithm_topic', '/hotspot/set_algorithm')
            dp('internal_status_topic', '/hotspot/algorithm_status')
            dp('algorithm_status_topic', '/vision/algorithm_status')
            dp('capture_verify_service', '/vision/capture_verify')
            dp('snapshot_dir', '/tmp/fire_digger_snapshots')
            dp('merge_radius_m', 0.5)
            dp('require_patrol', True)
            dp('default_stage', 'auto')              # auto | suspect | confirmed
            dp('target_frame', 'map')
            dp('camera_frame', '')
            dp('camera_frame_convention', 'optical')
            dp('roi_radius_m', 0.3)
            dp('expose_confirm_temp_c', 180.0)
            dp('expose_confirm_dt_k', 120.0)
            dp('max_frame_age_s', 2.0)

            g = lambda n: self.get_parameter(n).value  # noqa: E731
            self.snapshot_dir = os.path.expanduser(str(g('snapshot_dir')))
            os.makedirs(self.snapshot_dir, exist_ok=True)
            self.target_frame = str(g('target_frame'))
            self.camera_frame = str(g('camera_frame'))
            self.r_opt_to_frame = optical_to_frame_rotation(str(g('camera_frame_convention')))
            self.roi_radius_m = float(g('roi_radius_m'))
            self.max_frame_age_s = float(g('max_frame_age_s'))

            self.core = SpecAdapterCore(
                merge_radius_m=float(g('merge_radius_m')),
                require_patrol=bool(g('require_patrol')),
                default_stage=str(g('default_stage')),
                expose_confirm_temp_c=float(g('expose_confirm_temp_c')),
                expose_confirm_dt_k=float(g('expose_confirm_dt_k')),
            )
            self._latest_rgb = None
            self._latest_thermal = None
            self._latest_thermal_raw = None
            self._latest_thermal_raw_stamp: float | None = None
            self._latest_thermal_raw_rx_t: float | None = None
            self._intrinsics = None

            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)

            reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
            latched = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )

            self.pub_detected = self.create_publisher(String, g('detected_topic'), reliable)
            self.pub_internal_algo = self.create_publisher(String, g('internal_algorithm_topic'), reliable)
            self.pub_algo_status = self.create_publisher(String, g('algorithm_status_topic'), latched)

            self.create_subscription(String, g('mission_state_topic'), self._on_mission_state, latched)
            self.create_subscription(String, g('suspects_topic'), self._on_suspects, reliable)
            self.create_subscription(String, g('set_algorithm_topic'), self._on_set_algorithm, reliable)
            self.create_subscription(Image, g('rgb_topic'), self._on_rgb, qos_profile_sensor_data)
            self.create_subscription(Image, g('thermal_color_topic'), self._on_thermal, reliable)
            self.create_subscription(Image, g('thermal_raw_topic'), self._on_thermal_raw, reliable)
            self.create_subscription(CameraInfo, g('camera_info_topic'), self._on_camera_info, qos_profile_sensor_data)

            # 탐지기가 latched 로 보내므로 실행 순서와 관계없이 현재 상태를 받는다
            self.create_subscription(String, g('internal_status_topic'), self._on_detector_status,
                                     latched)

            self._verify_srv = None
            if CaptureVerify is not None:
                self._verify_srv = self.create_service(
                    CaptureVerify, g('capture_verify_service'), self._on_capture_verify
                )
                self.get_logger().info(f"CaptureVerify 서비스 준비: {g('capture_verify_service')}")
            else:
                self.get_logger().info(
                    'ember_interfaces 미설치 환경 → /vision/capture_verify 서비스 비활성 (1차 MVP 모드)'
                )

            self.get_logger().info(
                f"vision_spec_adapter 시작: {g('suspects_topic')} -> {g('detected_topic')} "
                f"(snapshot_dir={self.snapshot_dir}, require_patrol={g('require_patrol')}, "
                f"default_stage={g('default_stage')})"
            )

        def _on_rgb(self, msg):
            self._latest_rgb = msg

        def _on_thermal(self, msg):
            self._latest_thermal = msg

        def _on_thermal_raw(self, msg):
            self._latest_thermal_raw = msg
            st = msg.header.stamp
            stamp_s = float(st.sec) + float(st.nanosec) * 1e-9
            now_mono = time.monotonic()
            self._latest_thermal_raw_stamp = stamp_s if stamp_s > 0.0 else now_mono
            self._latest_thermal_raw_rx_t = now_mono

        @guarded
        def _on_camera_info(self, msg):
            if msg.k[0] > 0.0 and msg.k[4] > 0.0:
                self._intrinsics = Intrinsics.from_camera_info(msg)

        @guarded
        def _on_mission_state(self, msg):
            try:
                data = json.loads(msg.data)
            except json.JSONDecodeError as e:
                self.get_logger().warn(f'/mission/state JSON 파싱 실패: {e}')
                return
            if not isinstance(data, dict):
                return
            reset = self.core.on_mission_state(data)
            if reset:
                self.get_logger().info(
                    f"신규 미션 진입({self.core.mission_id}) → 열원 중복 제거 캐시 초기화"
                )

        @guarded
        def _on_set_algorithm(self, msg):
            ok, internal, status = self.core.set_algorithm(msg.data)
            if ok:
                self.pub_internal_algo.publish(String(data=internal))
                self.get_logger().info(f'알고리즘 전환 요청: {internal}')
                return
            self.get_logger().warn(status['message'])
            self.pub_algo_status.publish(String(data=dumps_safe(status)))

        @guarded
        def _on_detector_status(self, msg):
            try:
                data = json.loads(msg.data)
            except json.JSONDecodeError:
                return
            if not isinstance(data, dict):
                return
            status = self.core.on_detector_status(data)
            self.pub_algo_status.publish(String(data=dumps_safe(status)))
            self.get_logger().info(f'알고리즘 상태: {status}')

        def _capture_snapshots(self, mission_id: str, tag: int | str) -> tuple[str, str] | None:
            ts = int(time.time() * 1000)
            prefix = os.path.join(self.snapshot_dir, f'{mission_id}_{ts}_{tag}')
            rgb_path = f'{prefix}_rgb.jpg'
            thermal_path = f'{prefix}_thermal.jpg'

            if self._latest_rgb is not None:
                rgb_bgr = to_bgr8(imgmsg_to_numpy(self._latest_rgb), self._latest_rgb.encoding)
            else:
                rgb_bgr = _make_placeholder_bgr('RGB UNAVAILABLE')

            if self._latest_thermal is not None:
                th_bgr = to_bgr8(imgmsg_to_numpy(self._latest_thermal), self._latest_thermal.encoding)
            else:
                th_bgr = _make_placeholder_bgr('THERMAL UNAVAILABLE')

            try:
                ok_rgb = _save_jpeg(rgb_path, rgb_bgr)
                ok_th = _save_jpeg(thermal_path, th_bgr)
            except OSError as exc:
                self.get_logger().error(f'스냅샷 저장 예외 ({prefix}): {exc}')
                return None

            if not (ok_rgb and ok_th):
                self.get_logger().error(
                    f'스냅샷 저장 실패 (rgb={ok_rgb}, thermal={ok_th}): {prefix}'
                )
                return None
            return rgb_path, thermal_path

        @guarded
        def _on_suspects(self, msg):
            try:
                data = json.loads(msg.data)
            except json.JSONDecodeError:
                return
            if not isinstance(data, dict):
                return
            fresh_items = self.core.collect_new_suspects(data)
            if not fresh_items:
                return
            mission_id = self.core.mission_id or 'standalone'
            for item in fresh_items:
                if self.core.is_duplicate(item):
                    continue
                saved = self._capture_snapshots(mission_id, item['id'])
                if saved is None:
                    continue
                rgb_path, thermal_path = saved
                payload = self.core.build_detected_payload(item, rgb_path, thermal_path)
                self.pub_detected.publish(String(data=dumps_safe(payload)))
                self.core.mark_reported(item)
                self.get_logger().info(
                    f"/ember/detected 발행: mission={payload['mission_id']} "
                    f"pos=({payload['x']}, {payload['y']}, {payload['z']}) "
                    f"temp={payload['max_temp_c']}°C stage={payload['stage']}"
                )

        def _measure_suspect_temp(self, suspect_xyz: tuple[float, float, float]):
            """최신 /thermal/image_raw에서 suspect_xyz 투영 ROI 최고 온도를 측정 (오래된 프레임·투영 실패 거부)."""
            raw_msg = self._latest_thermal_raw
            frame_stamp = self._latest_thermal_raw_stamp
            rx_t = self._latest_thermal_raw_rx_t
            if raw_msg is None or frame_stamp is None or rx_t is None:
                return None, None, 'No /thermal/image_raw frame received'
            if self.max_frame_age_s > 0.0 and (time.monotonic() - rx_t) > self.max_frame_age_s:
                return None, None, f'Thermal frame stale (age>{self.max_frame_age_s:.1f}s)'

            temps = imgmsg_to_numpy(raw_msg).astype(np.float32, copy=False)
            ambient_c = estimate_ambient(temps)

            cam_frame = self.camera_frame or raw_msg.header.frame_id
            if not cam_frame or self._intrinsics is None:
                return None, frame_stamp, 'Camera intrinsics or camera frame unavailable for projection'

            try:
                tf = self.tf_buffer.lookup_transform(cam_frame, self.target_frame, Time())
                r_cam, t_cam = transform_to_rt(tf)
                pt_frame = apply_rt(r_cam, t_cam, np.asarray(suspect_xyz, dtype=float))
                pt_opt = self.r_opt_to_frame.T @ pt_frame
                if float(pt_opt[2]) <= 0.05:
                    return None, frame_stamp, 'Suspect point is behind camera'
                intr = self._intrinsics.scaled_to(temps.shape[1], temps.shape[0])
                uv = project(pt_opt, intr)
                if uv is None:
                    return None, frame_stamp, 'Suspect point is outside camera FOV'
                u, v = uv
                r_px = max(8.0, self.roi_radius_m * intr.fx / float(pt_opt[2]))
                m = measure_roi(temps, ambient_c, u, v, r_px, method='projected')
                if m is None:
                    return None, frame_stamp, 'Projected ROI has no valid thermal pixels'
                return m, frame_stamp, ''
            except TransformException as exc:
                self.get_logger().warn(f'CaptureVerify TF 조회 실패({self.target_frame}->{cam_frame}): {exc}')
                return None, frame_stamp, f'TF lookup failed ({self.target_frame}->{cam_frame})'

        def _on_capture_verify(self, req, resp):
            mode_u = str(req.mode).strip().upper()
            mission_id = str(req.mission_id).strip() or self.core.mission_id or 'standalone'
            suspect_xyz = (float(req.suspect_point.x), float(req.suspect_point.y), float(req.suspect_point.z))

            if mode_u not in ('BEFORE_EXCAVATE', 'AFTER_EXCAVATE'):
                resp.success = False
                resp.verified = False
                resp.max_temp_c = 0.0
                resp.rgb_path = ''
                resp.thermal_path = ''
                resp.message = f"Unsupported mode '{req.mode}'"
                return resp

            meas, frame_stamp, note = self._measure_suspect_temp(suspect_xyz)
            if meas is None:
                resp.success = False
                resp.verified = False
                resp.max_temp_c = 0.0
                resp.rgb_path = ''
                resp.thermal_path = ''
                resp.message = note
                self.get_logger().warn(f'/vision/capture_verify 실패: {note}')
                return resp

            # AFTER_EXCAVATE 시 굴착 전과 동일/오래된 프레임이면 스냅샷 저장 전에 즉시 거부
            if mode_u == 'AFTER_EXCAVATE':
                before = self.core._pending_before
                if before is not None and before.get('frame_stamp') is not None:
                    if frame_stamp is None or frame_stamp <= before['frame_stamp']:
                        resp.success = False
                        resp.verified = False
                        resp.max_temp_c = 0.0
                        resp.rgb_path = ''
                        resp.thermal_path = ''
                        resp.message = 'Stale thermal frame: AFTER_EXCAVATE requires a newer frame than BEFORE_EXCAVATE'
                        self.get_logger().warn(f'/vision/capture_verify 거부: {resp.message}')
                        return resp

            tag = 'before' if mode_u == 'BEFORE_EXCAVATE' else 'after'
            saved = self._capture_snapshots(mission_id, tag)
            if saved is None:
                resp.success = False
                resp.verified = False
                resp.max_temp_c = float(meas.peak_c)
                resp.rgb_path = ''
                resp.thermal_path = ''
                resp.message = 'Failed to save verification snapshots'
                return resp
            rgb_path, thermal_path = saved

            ok, verified, msg, confirmed_payload = self.core.handle_capture_verify(
                mode=mode_u,
                mission_id=mission_id,
                suspect_xyz=suspect_xyz,
                max_temp_c=meas.peak_c,
                peak_dt_k=meas.peak_dt_k,
                rgb_path=rgb_path,
                thermal_path=thermal_path,
                frame_stamp=frame_stamp,
                measurement_method=meas.method,
            )
            resp.success = ok
            resp.verified = verified
            resp.max_temp_c = float(meas.peak_c)
            resp.rgb_path = rgb_path
            resp.thermal_path = thermal_path
            resp.message = f'{msg} ({note})' if note else msg

            if confirmed_payload is not None:
                self.pub_detected.publish(String(data=dumps_safe(confirmed_payload)))
                self.get_logger().info(
                    f"/ember/detected(confirmed) 발행: mission={confirmed_payload['mission_id']} "
                    f"pos=({confirmed_payload['x']}, {confirmed_payload['y']}, {confirmed_payload['z']}) "
                    f"temp={confirmed_payload['max_temp_c']}°C"
                )
            else:
                self.get_logger().info(f'/vision/capture_verify [{mode_u}]: {resp.message}')
            return resp

    return _VisionSpecAdapterNode


def main(args=None):
    from .ros_main import run

    run(_create_ros_node_class(), args)


if __name__ == '__main__':
    main()
