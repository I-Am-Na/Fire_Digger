"""ember_vision ↔ docs/INTERFACE_SPEC.md(2.1·2.3절) 경계 어댑터 노드.

/hotspot/suspects와 /mission/state를 결합해 PATROL 중 신규 열원을 /ember/detected(JSON)로
발행하고 스냅샷(/tmp/fire_digger_snapshots)을 저장한다. /vision/set_algorithm 은
/hotspot/set_algorithm 으로 넘기고, 실제 전환 결과(/hotspot/algorithm_status)를 받아
/vision/algorithm_status 로 알린다. RGB 연기만 보인 지점은 stage=suspect 로 보고한다.

설계 의도:
- 기존 hotspot_detector_node·eval_node·단위 테스트를 수정해 깨뜨리지 않고, 외부 인터페이스
  경계(스펙 JSON·미션별 캐시 초기화·스냅샷 저장·알고리즘명 매핑)만 별도 어댑터 노드로 분리한다.
- 2차에서 탐지 알고리즘(OpenCV/YOLO)이나 내부 구현이 바뀌어도 상위 브리지·미션 계약을 그대로 유지한다.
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

    def __init__(self, merge_radius_m: float = 0.5, require_patrol: bool = True,
                 default_stage: str = 'confirmed'):
        self.merge_radius_m = float(merge_radius_m)
        self.require_patrol = bool(require_patrol)
        self.default_stage = default_stage if default_stage in ('suspect', 'confirmed') else 'confirmed'

        self.mission_id: str | None = None
        self.mission_state: str = 'IDLE'
        self.algorithm: str = 'opencv'
        self._reported_ids: dict[int, int] = {}      # 지점 id -> 보고한 stage 순위
        self._reported_positions: list[tuple[float, float, float, int]] = []

    def on_mission_state(self, data: dict) -> bool:
        """/mission/state JSON 반영. 새 mission_id 진입 시 중복 제거 캐시를 초기화한다."""
        state = str(data.get('state') or 'IDLE')
        mid = data.get('mission_id')
        mid_str = str(mid) if isinstance(mid, str) and mid else None

        reset = False
        if mid_str is not None and mid_str != self.mission_id:
            self._reported_ids.clear()
            self._reported_positions.clear()
            self.mission_id = mid_str
            reset = True
        elif state == 'IDLE' and mid_str is None:
            self.mission_id = None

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

    def _stage(self, source: str) -> str:
        """열화상 근거 없이 연기만 보인 지점은 suspect 로 보고한다."""
        return 'suspect' if source == 'smoke' else self.default_stage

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
            stage = self._stage(str(s.get('source', 'thermal')))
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
                'max_temp_c': round(float(s.get('last_peak_c', 0.0)), 2),
                'max_dt_k': float(s.get('max_dt_k', 0.0)),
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
    ) -> dict:
        """INTERFACE_SPEC 2.3절 /ember/detected JSON 페이로드를 생성한다."""
        score = item.get('score')
        if score is None or item['algorithm'] != 'yolo':
            confidence = estimate_confidence(item.get('max_dt_k', 0.0), item.get('hits', 3))
        else:
            confidence = round(min(1.0, max(0.0, float(score))), 3)
        return {
            'mission_id': self.mission_id or 'standalone',
            'stage': item['stage'],
            'x': float(item['x']),
            'y': float(item['y']),
            'z': float(item['z']),
            'max_temp_c': float(item['max_temp_c']),
            'confidence': confidence,
            'algorithm': item['algorithm'],
            'rgb_path': rgb_path,
            'thermal_path': thermal_path,
            'before_rgb_path': None,
            'before_thermal_path': None,
            'detected_at': detected_at or utc_now_iso(),
        }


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
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    class _VisionSpecAdapterNode(Node):
        def __init__(self):
            super().__init__('vision_spec_adapter_node')
            dp = self.declare_parameter
            dp('suspects_topic', '/hotspot/suspects')
            dp('mission_state_topic', '/mission/state')
            dp('rgb_topic', '/camera/rgb')
            dp('thermal_color_topic', '/camera/thermal_fake')
            dp('detected_topic', '/ember/detected')
            dp('set_algorithm_topic', '/vision/set_algorithm')
            dp('internal_algorithm_topic', '/hotspot/set_algorithm')
            dp('internal_status_topic', '/hotspot/algorithm_status')
            dp('algorithm_status_topic', '/vision/algorithm_status')
            dp('snapshot_dir', '/tmp/fire_digger_snapshots')
            dp('merge_radius_m', 0.5)
            dp('require_patrol', True)
            dp('default_stage', 'confirmed')

            g = lambda n: self.get_parameter(n).value  # noqa: E731
            self.snapshot_dir = os.path.expanduser(str(g('snapshot_dir')))
            os.makedirs(self.snapshot_dir, exist_ok=True)
            self.core = SpecAdapterCore(
                merge_radius_m=float(g('merge_radius_m')),
                require_patrol=bool(g('require_patrol')),
                default_stage=str(g('default_stage')),
            )
            self._latest_rgb = None
            self._latest_thermal = None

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

            # 탐지기가 latched 로 보내므로 실행 순서와 관계없이 현재 상태를 받는다
            self.create_subscription(String, g('internal_status_topic'), self._on_detector_status,
                                     latched)
            self.get_logger().info(
                f"vision_spec_adapter 시작: {g('suspects_topic')} -> {g('detected_topic')} "
                f"(snapshot_dir={self.snapshot_dir}, require_patrol={g('require_patrol')})"
            )

        def _on_rgb(self, msg):
            self._latest_rgb = msg

        def _on_thermal(self, msg):
            self._latest_thermal = msg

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

        def _capture_snapshots(self, mission_id: str, suspect_id: int) -> tuple[str, str] | None:
            ts = int(time.time() * 1000)
            prefix = os.path.join(self.snapshot_dir, f'{mission_id}_{ts}_{suspect_id}')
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

    return _VisionSpecAdapterNode


def main(args=None):
    from .ros_main import run

    run(_create_ros_node_class(), args)


if __name__ == '__main__':
    main()
