"""api_bridge_node의 ROS 비의존 핵심 변환·직렬화·업로드 로직.

docs/INTERFACE_SPEC.md(2.3, 4.1~4.3절) 계약에 따라 ROS JSON ↔ FastAPI /ws/ros Envelope
변환, Quaternion→Yaw 변환, 확정 열원 스냅샷 멀티파트 업로드(POST /api/embers)를 수행한다.

설계 의도:
- rclpy 의존성을 분리해 ROS 2가 없는 개인 PC에서도 pytest로 변환 로직과 백엔드 업로드를 독립 검증한다.
"""
from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
from typing import Any

logger = logging.getLogger('ember_bridge.core')

VALID_FSM_STATES = {'IDLE', 'PATROL', 'APPROACH', 'EXCAVATE', 'VERIFY', 'SPRAY'}
VALID_END_REASONS = {'COMPLETED', 'STOPPED', 'FAILED'}
VALID_ALGORITHMS = {'opencv', 'yolo'}


def utc_now_iso() -> str:
    """UTC 기준 ISO 8601 밀리초 타임스탬프를 반환한다."""
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z'


def derive_ws_url(http_url: str, explicit_ws_url: str = '') -> str:
    """backend_http_url에서 /ws/ros WebSocket URL을 유도한다."""
    if explicit_ws_url and explicit_ws_url.strip():
        return explicit_ws_url.strip()
    base = http_url.strip().rstrip('/')
    if base.startswith('https://'):
        ws_base = 'wss://' + base[len('https://'):]
    elif base.startswith('http://'):
        ws_base = 'ws://' + base[len('http://'):]
    else:
        ws_base = 'ws://' + base
    return f'{ws_base}/ws/ros'


def build_ws_envelope(
    event_type: str,
    payload: dict[str, Any],
    timestamp: str | None = None,
) -> dict[str, Any]:
    """INTERFACE_SPEC 4.2절 표준 WebSocket Envelope을 생성한다."""
    return {
        'type': event_type,
        'timestamp': timestamp or utc_now_iso(),
        'payload': payload,
    }


class OutboundWsBuffer:
    """/ws/ros 송신 버퍼: 최신 robot_pose 합치기 + 신뢰 이벤트 전송 성공 확인 후 제거.

    - robot_pose는 최신 1건으로 덮어써 연결 단절 중에도 mission_state 종료 이벤트를 밀어내지 않는다.
    - mission_state 등 신뢰 이벤트는 ws.send() 성공 후 ack_sent() 호출 시에만 제거해 유실을 방지한다.
    - 재연결 시 최신 mission_state가 대기열에 없으면 자동 재전송한다.
    """

    def __init__(self, max_events: int = 500) -> None:
        self._max_events = max(10, int(max_events))
        self._events: deque[dict[str, Any]] = deque()
        self._latest_pose: dict[str, Any] | None = None
        self._latest_mission_state: dict[str, Any] | None = None

    def push(
        self,
        event_type: str,
        payload: dict[str, Any],
        timestamp: str | None = None,
    ) -> None:
        msg = build_ws_envelope(event_type, payload, timestamp=timestamp)
        if event_type == 'robot_pose':
            self._latest_pose = msg
            return
        if event_type == 'mission_state':
            self._latest_mission_state = msg
        if len(self._events) >= self._max_events:
            # 가장 오래된 비-mission_state 이벤트를 우선 제거해 종료 상태 유실을 막는다
            dropped = False
            for idx, existing in enumerate(self._events):
                if existing.get('type') != 'mission_state':
                    del self._events[idx]
                    dropped = True
                    break
            if not dropped:
                self._events.popleft()
        self._events.append(msg)

    def has_pending(self) -> bool:
        return bool(self._events) or self._latest_pose is not None

    def peek_next(self) -> tuple[str, dict[str, Any]] | None:
        if self._events:
            return 'event', self._events[0]
        if self._latest_pose is not None:
            return 'pose', self._latest_pose
        return None

    def ack_sent(self, kind: str, msg: dict[str, Any]) -> None:
        if kind == 'event' and self._events and self._events[0] is msg:
            self._events.popleft()
        elif kind == 'pose' and self._latest_pose is msg:
            self._latest_pose = None

    def on_reconnected(self) -> None:
        if self._latest_mission_state is None:
            return
        has_ms = any(e.get('type') == 'mission_state' for e in self._events)
        if not has_ms:
            self._events.append(self._latest_mission_state)


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    """ROS 쿼터니언(x, y, z, w)을 [-pi, pi] 범위의 yaw(rad)로 변환한다."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def format_robot_pose(
    x: float,
    y: float,
    qx: float,
    qy: float,
    qz: float,
    qw: float,
) -> dict[str, float] | None:
    """Odometry 위치·자세를 /ws/ros robot_pose 페이로드로 정규화한다."""
    vals = (float(x), float(y), float(qx), float(qy), float(qz), float(qw))
    if not all(math.isfinite(v) for v in vals):
        return None
    yaw = quaternion_to_yaw(vals[2], vals[3], vals[4], vals[5])
    if not math.isfinite(yaw):
        return None
    return {
        'x': round(vals[0], 4),
        'y': round(vals[1], 4),
        'yaw': round(yaw, 4),
    }


def parse_mission_state_for_ws(raw_json: str) -> dict[str, Any] | None:
    """/mission/state JSON 문자열을 /ws/ros mission_state 페이로드로 변환한다."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    state = data.get('state')
    if state not in VALID_FSM_STATES:
        return None

    mission_id = data.get('mission_id')
    if mission_id is not None and not isinstance(mission_id, str):
        mission_id = str(mission_id)

    reason = data.get('reason')
    if reason not in VALID_END_REASONS:
        reason = None

    try:
        current_wp = int(data.get('current_waypoint_index', 0))
        total_wp = int(data.get('total_waypoints', 0))
    except (TypeError, ValueError):
        return None

    return {
        'mission_id': mission_id,
        'state': state,
        'reason': reason,
        'current_waypoint_index': current_wp,
        'total_waypoints': total_wp,
    }


def parse_algorithm_status_for_ws(raw_json: str) -> dict[str, Any] | None:
    """/vision/algorithm_status JSON을 /ws/ros algorithm_changed 페이로드로 변환한다."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    algo = data.get('algorithm')
    if algo not in VALID_ALGORITHMS:
        return None
    return {
        'algorithm': algo,
        'ready': bool(data.get('ready', True)),
        'message': str(data.get('message', '')),
    }


def classify_ember_detected(raw_json: str) -> tuple[str, dict[str, Any] | None]:
    """/ember/detected JSON을 해석해 ('suspect'|'confirmed'|'ignore', payload)를 반환한다."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        return 'ignore', None
    if not isinstance(data, dict):
        return 'ignore', None

    stage = data.get('stage')
    mission_id = data.get('mission_id')
    if not isinstance(mission_id, str) or not mission_id:
        return 'ignore', None

    try:
        x = float(data['x'])
        y = float(data['y'])
        z = float(data['z'])
        max_temp_c = float(data['max_temp_c'])
        confidence = float(data.get('confidence', 1.0))
    except (KeyError, TypeError, ValueError):
        return 'ignore', None

    if not all(math.isfinite(v) for v in (x, y, z, max_temp_c, confidence)):
        return 'ignore', None

    if stage == 'suspect':
        return 'suspect', {
            'mission_id': mission_id,
            'x': x,
            'y': y,
            'z': z,
            'max_temp_c': max_temp_c,
            'confidence': confidence,
        }

    if stage == 'confirmed':
        rgb_path = data.get('rgb_path')
        thermal_path = data.get('thermal_path')
        if not isinstance(rgb_path, str) or not rgb_path or not isinstance(thermal_path, str) or not thermal_path:
            return 'ignore', None

        algo = data.get('algorithm', 'opencv')
        if algo not in VALID_ALGORITHMS:
            algo = 'opencv'

        return 'confirmed', {
            'mission_id': mission_id,
            'stage': 'confirmed',
            'x': x,
            'y': y,
            'z': z,
            'max_temp_c': max_temp_c,
            'confidence': confidence,
            'algorithm': algo,
            'detected_at': data.get('detected_at') or utc_now_iso(),
            'rgb_path': rgb_path,
            'thermal_path': thermal_path,
            'before_rgb_path': data.get('before_rgb_path'),
            'before_thermal_path': data.get('before_thermal_path'),
        }

    return 'ignore', None


def build_suspect_upload_spec(raw_json: str) -> dict[str, Any] | None:
    """/ember/detected (stage=='suspect') JSON에서 DB 영구 보관용 업로드 스펙을 추출한다."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get('stage') != 'suspect':
        return None
    mission_id = data.get('mission_id')
    if not isinstance(mission_id, str) or not mission_id:
        return None
    try:
        x = float(data['x'])
        y = float(data['y'])
        z = float(data['z'])
        max_temp_c = float(data['max_temp_c'])
        confidence = float(data.get('confidence', 1.0))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, z, max_temp_c, confidence)):
        return None

    algo = data.get('algorithm', 'opencv')
    if algo not in VALID_ALGORITHMS:
        algo = 'opencv'

    return {
        'mission_id': mission_id,
        'stage': 'suspect',
        'x': x,
        'y': y,
        'z': z,
        'max_temp_c': max_temp_c,
        'confidence': confidence,
        'algorithm': algo,
        'detected_at': data.get('detected_at') or utc_now_iso(),
        'rgb_path': data.get('rgb_path') if isinstance(data.get('rgb_path'), str) else None,
        'thermal_path': data.get('thermal_path') if isinstance(data.get('thermal_path'), str) else None,
        'before_rgb_path': None,
        'before_thermal_path': None,
    }


def build_suppression_upload_spec(raw_json: str) -> dict[str, Any] | None:
    """/ember/suppression JSON을 검증해 POST /api/embers/suppression 업로드 스펙으로 만든다."""
    try:
        data = json.loads(raw_json)
        x, y, z = float(data['x']), float(data['y']), float(data['z'])
        attempts = int(data['attempts'])
        mission_id, status = data['mission_id'], data['status']
        max_temp = data.get('max_temp_c')
        max_temp = None if max_temp is None else float(max_temp)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    if not isinstance(mission_id, str) or not mission_id or status not in ('SUPPRESSED', 'MANUAL_REQUIRED'):
        return None
    if not all(math.isfinite(v) for v in (x, y, z)):
        return None
    return {
        'kind': 'suppression', 'mission_id': mission_id, 'status': status,
        'x': x, 'y': y, 'z': z, 'attempts': attempts, 'max_temp_c': max_temp,
        'rgb_path': data.get('rgb_path') or None, 'thermal_path': data.get('thermal_path') or None,
        'updated_at': data.get('updated_at') or utc_now_iso(),
    }


async def upload_suppression(
    http_base_url: str,
    spec: dict[str, Any],
    *,
    timeout_sec: float = 10.0,
    retries: int = 3,
    client: Any = None,
) -> tuple[bool, dict[str, Any] | str]:
    """진압 결과와 스냅샷을 업로드한다. 같은 열원을 갱신하는 요청이라 실패하면 다시 보내도 안전하다."""
    import httpx

    form = {k: str(spec[k]) for k in ('mission_id', 'status', 'x', 'y', 'z', 'attempts', 'updated_at')}
    if spec.get('max_temp_c') is not None:
        form['max_temp_c'] = str(spec['max_temp_c'])
    files = {}
    try:
        for field, key in (('rgb_file', 'rgb_path'), ('thermal_file', 'thermal_path')):
            path = Path(spec[key]) if spec.get(key) else None
            if path is not None and path.is_file():
                files[field] = (path.name, path.read_bytes(), 'image/jpeg')
    except OSError as exc:
        return False, f'Failed to read snapshot file: {exc}'

    url = f"{http_base_url.rstrip('/')}/api/embers/suppression"
    http_client = client or httpx.AsyncClient(timeout=timeout_sec)
    last_err = ''
    attempts = max(1, int(retries))
    try:
        for attempt in range(1, attempts + 1):
            try:
                resp = await http_client.post(url, data=form, files=files or None)
                if resp.status_code == 200:
                    return True, resp.json()
                last_err = f'HTTP {resp.status_code}: {resp.text}'
                # 404 는 확정 열원 업로드가 아직 처리되지 않은 경우일 수 있다
                if resp.status_code not in (404, 502, 503, 504):
                    break
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
            if attempt < attempts:
                await asyncio.sleep(min(2.0 * attempt, 5.0))
    finally:
        if client is None:
            await http_client.aclose()
    return False, last_err


def translate_ws_to_ros(envelope: dict[str, Any]) -> tuple[str, str] | None:
    """Backend → PC B (/ws/ros) 이벤트를 (대상 ROS 토픽 키, JSON 문자열)로 변환한다.

    반환 토픽 키: 'mission_command' | 'set_algorithm'
    """
    if not isinstance(envelope, dict):
        return None
    event_type = envelope.get('type')
    payload = envelope.get('payload')
    if not isinstance(event_type, str) or not isinstance(payload, dict):
        return None

    if event_type == 'mission_start':
        mission_id = payload.get('mission_id')
        waypoints = payload.get('waypoints')
        if not isinstance(mission_id, str) or not mission_id or not isinstance(waypoints, list):
            return None
        normalized_wps = []
        for wp in waypoints:
            if not isinstance(wp, dict) or 'x' not in wp or 'y' not in wp:
                return None
            yaw_val = wp.get('yaw')
            normalized_wps.append({
                'x': float(wp['x']),
                'y': float(wp['y']),
                'yaw': None if yaw_val is None else float(yaw_val),
            })
        cmd = {
            'mission_id': mission_id,
            'command': 'START',
            'waypoints': normalized_wps,
        }
        return 'mission_command', json.dumps(cmd, ensure_ascii=False)

    if event_type == 'mission_stop':
        mission_id = payload.get('mission_id')
        if not isinstance(mission_id, str) or not mission_id:
            return None
        cmd = {
            'mission_id': mission_id,
            'command': 'STOP',
            'waypoints': [],
        }
        return 'mission_command', json.dumps(cmd, ensure_ascii=False)

    if event_type == 'set_algorithm':
        algo = payload.get('algorithm')
        if algo not in VALID_ALGORITHMS:
            return None
        return 'set_algorithm', json.dumps({'algorithm': algo}, ensure_ascii=False)

    return None


async def upload_confirmed_ember(
    http_base_url: str,
    spec: dict[str, Any],
    *,
    timeout_sec: float = 10.0,
    retries: int = 3,
    client: Any = None,
) -> tuple[bool, dict[str, Any] | str]:
    """열원(confirmed 또는 suspect) 메타데이터와 로컬 JPEG 스냅샷을 POST /api/embers로 업로드한다."""
    import httpx

    stage = str(spec.get('stage') or 'confirmed')
    if stage not in ('suspect', 'confirmed'):
        stage = 'confirmed'

    rgb_path_val = spec.get('rgb_path')
    thermal_path_val = spec.get('thermal_path')
    rgb_file = Path(rgb_path_val) if isinstance(rgb_path_val, str) and rgb_path_val else None
    thermal_file = Path(thermal_path_val) if isinstance(thermal_path_val, str) and thermal_path_val else None

    if stage == 'confirmed':
        if rgb_file is None or thermal_file is None or not rgb_file.is_file() or not thermal_file.is_file():
            return (
                False,
                f'Snapshot file missing: rgb={bool(rgb_file and rgb_file.is_file())}, '
                f'thermal={bool(thermal_file and thermal_file.is_file())}',
            )

    try:
        rgb_bytes: bytes | None = rgb_file.read_bytes() if (rgb_file is not None and rgb_file.is_file()) else None
        thermal_bytes: bytes | None = (
            thermal_file.read_bytes() if (thermal_file is not None and thermal_file.is_file()) else None
        )

        before_rgb_bytes: bytes | None = None
        before_thermal_bytes: bytes | None = None
        if spec.get('before_rgb_path'):
            p = Path(spec['before_rgb_path'])
            if p.is_file():
                before_rgb_bytes = p.read_bytes()
        if spec.get('before_thermal_path'):
            p = Path(spec['before_thermal_path'])
            if p.is_file():
                before_thermal_bytes = p.read_bytes()
    except OSError as exc:
        return False, f'Failed to read snapshot file: {exc}'

    form_data = {
        'mission_id': str(spec['mission_id']),
        'stage': stage,
        'x': str(spec['x']),
        'y': str(spec['y']),
        'z': str(spec['z']),
        'max_temp_c': str(spec['max_temp_c']),
        'confidence': str(spec['confidence']),
        'algorithm': str(spec['algorithm']),
        'detected_at': str(spec['detected_at']),
    }

    files: dict[str, tuple[str, bytes, str]] = {}
    if rgb_bytes is not None and rgb_file is not None:
        files['rgb_file'] = (rgb_file.name, rgb_bytes, 'image/jpeg')
    if thermal_bytes is not None and thermal_file is not None:
        files['thermal_file'] = (thermal_file.name, thermal_bytes, 'image/jpeg')
    if before_rgb_bytes is not None:
        files['before_rgb_file'] = (Path(spec['before_rgb_path']).name, before_rgb_bytes, 'image/jpeg')
    if before_thermal_bytes is not None:
        files['before_thermal_file'] = (
            Path(spec['before_thermal_path']).name,
            before_thermal_bytes,
            'image/jpeg',
        )

    url = f"{http_base_url.rstrip('/')}/api/embers"
    attempts = max(1, int(retries))
    last_err = ''

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=timeout_sec)
    try:
        for attempt in range(1, attempts + 1):
            try:
                resp = await http_client.post(url, data=form_data, files=files)
                if resp.status_code == 201:
                    return True, resp.json()
                last_err = f'HTTP {resp.status_code}: {resp.text}'
                # 서버 도달 후 4xx/500 등은 재시도 시 중복 저장 위험이 있어 502/503/504만 재시도
                if resp.status_code not in (502, 503, 504):
                    return False, last_err
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                # 요청이 서버에 도달하기 전 연결 실패만 안전하게 재시도
                last_err = str(exc)
            except Exception as exc:  # noqa: BLE001
                # 응답 유실(ReadTimeout 등) 시 중복 저장 방지를 위해 재시도하지 않음
                return False, str(exc)

            if attempt < attempts:
                await asyncio.sleep(min(2.0 * attempt, 5.0))
    finally:
        if owns_client:
            await http_client.aclose()

    return False, last_err
