"""ember_bridge 핵심 변환 로직 및 실제 FastAPI 백엔드 업로드 연동 테스트.

ROS 2(rclpy) 없이 bridge_core.py의 WS/ROS 변환, Quaternion→Yaw, /ember/detected 분류,
그리고 web/backend FastAPI POST /api/embers 실연동 업로드를 검증한다.
"""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import sys

import httpx

_PKG_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = Path(__file__).resolve().parents[4] / 'web' / 'backend'
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from ember_bridge.bridge_core import (  # noqa: E402
    OutboundWsBuffer,
    build_ws_envelope,
    classify_ember_detected,
    derive_ws_url,
    format_robot_pose,
    parse_algorithm_status_for_ws,
    parse_mission_state_for_ws,
    quaternion_to_yaw,
    translate_ws_to_ros,
    upload_confirmed_ember,
)


def test_derive_ws_url():
    assert derive_ws_url('http://192.168.0.20:8000') == 'ws://192.168.0.20:8000/ws/ros'
    assert derive_ws_url('https://example.local:8443/') == 'wss://example.local:8443/ws/ros'
    assert derive_ws_url('http://127.0.0.1:8000', 'ws://custom:9000/ws/ros') == 'ws://custom:9000/ws/ros'


def test_quaternion_and_robot_pose():
    assert math.isclose(quaternion_to_yaw(0.0, 0.0, 0.0, 1.0), 0.0, abs_tol=1e-6)
    s = math.sin(math.pi / 4.0)
    c = math.cos(math.pi / 4.0)
    assert math.isclose(quaternion_to_yaw(0.0, 0.0, s, c), math.pi / 2.0, abs_tol=1e-6)

    pose = format_robot_pose(1.25, -3.5, 0.0, 0.0, s, c)
    assert pose == {'x': 1.25, 'y': -3.5, 'yaw': round(math.pi / 2.0, 4)}
    assert format_robot_pose(float('nan'), 0.0, 0.0, 0.0, 0.0, 1.0) is None


def test_parse_mission_state_and_algorithm_status():
    raw = json.dumps({
        'mission_id': 'm_20261211_120000_abcd',
        'state': 'IDLE',
        'reason': 'COMPLETED',
        'current_waypoint_index': 3,
        'total_waypoints': 3,
        'updated_at': '2026-12-11T12:00:00.000Z',
    })
    parsed = parse_mission_state_for_ws(raw)
    assert parsed == {
        'mission_id': 'm_20261211_120000_abcd',
        'state': 'IDLE',
        'reason': 'COMPLETED',
        'current_waypoint_index': 3,
        'total_waypoints': 3,
    }
    assert parse_mission_state_for_ws('{"state": "INVALID"}') is None

    algo = parse_algorithm_status_for_ws('{"algorithm": "yolo", "ready": true, "message": "ok"}')
    assert algo == {'algorithm': 'yolo', 'ready': True, 'message': 'ok'}
    assert parse_algorithm_status_for_ws('{"algorithm": "threshold"}') is None


def test_classify_ember_detected():
    suspect_raw = json.dumps({
        'mission_id': 'm_001',
        'stage': 'suspect',
        'x': 2.0,
        'y': -1.0,
        'z': 0.1,
        'max_temp_c': 75.5,
        'confidence': 0.82,
    })
    kind, data = classify_ember_detected(suspect_raw)
    assert kind == 'suspect'
    assert data == {
        'mission_id': 'm_001',
        'x': 2.0,
        'y': -1.0,
        'z': 0.1,
        'max_temp_c': 75.5,
        'confidence': 0.82,
    }

    confirmed_raw = json.dumps({
        'mission_id': 'm_001',
        'stage': 'confirmed',
        'x': 3.5,
        'y': 1.2,
        'z': 0.05,
        'max_temp_c': 312.4,
        'confidence': 0.95,
        'algorithm': 'opencv',
        'rgb_path': '/tmp/a_rgb.jpg',
        'thermal_path': '/tmp/a_thermal.jpg',
        'before_rgb_path': None,
        'before_thermal_path': None,
        'detected_at': '2026-12-11T12:00:00.000Z',
    })
    kind, data = classify_ember_detected(confirmed_raw)
    assert kind == 'confirmed'
    assert data is not None
    assert data['rgb_path'] == '/tmp/a_rgb.jpg'
    assert data['algorithm'] == 'opencv'

    # confirmed인데 스냅샷 경로 누락 시 무시
    bad_confirmed = json.dumps({
        'mission_id': 'm_001',
        'stage': 'confirmed',
        'x': 1.0,
        'y': 1.0,
        'z': 0.0,
        'max_temp_c': 200.0,
    })
    assert classify_ember_detected(bad_confirmed) == ('ignore', None)


def test_translate_ws_to_ros():
    start_env = build_ws_envelope('mission_start', {
        'mission_id': 'm_001',
        'waypoints': [{'x': 1.0, 'y': 2.0, 'yaw': None}, {'x': 3.0, 'y': -1.0, 'yaw': 1.57}],
    })
    res = translate_ws_to_ros(start_env)
    assert res is not None
    target, payload_str = res
    assert target == 'mission_command'
    assert json.loads(payload_str) == {
        'mission_id': 'm_001',
        'command': 'START',
        'waypoints': [{'x': 1.0, 'y': 2.0, 'yaw': None}, {'x': 3.0, 'y': -1.0, 'yaw': 1.57}],
    }

    stop_env = build_ws_envelope('mission_stop', {'mission_id': 'm_001'})
    target, payload_str = translate_ws_to_ros(stop_env)
    assert target == 'mission_command'
    assert json.loads(payload_str) == {'mission_id': 'm_001', 'command': 'STOP', 'waypoints': []}

    algo_env = build_ws_envelope('set_algorithm', {'algorithm': 'yolo'})
    target, payload_str = translate_ws_to_ros(algo_env)
    assert target == 'set_algorithm'
    assert json.loads(payload_str) == {'algorithm': 'yolo'}


def test_upload_confirmed_ember_against_real_fastapi_backend(tmp_path: Path):
    """실제 web/backend FastAPI 앱에 POST /api/embers 멀티파트 업로드를 E2E 검증한다."""
    if str(_BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(_BACKEND_DIR))
    import database as backend_db  # noqa: E402
    from main import create_app  # noqa: E402

    db_path = tmp_path / 'test_bridge.db'
    snap_dir = tmp_path / 'snapshots'
    backend_db.init_db(db_path)
    backend_db.create_mission(
        mission_id='m_bridge_e2e',
        waypoints=[{'x': 1.0, 'y': 2.0, 'yaw': None}],
        created_at='2026-12-11T12:00:00.000Z',
        db_path=db_path,
    )

    rgb_src = tmp_path / 'src_rgb.jpg'
    th_src = tmp_path / 'src_thermal.jpg'
    rgb_src.write_bytes(b'\xff\xd8\xff\xe0dummy-rgb-jpeg')
    th_src.write_bytes(b'\xff\xd8\xff\xe0dummy-thermal-jpeg')

    app = create_app(db_path=db_path, snapshots_dir=snap_dir)
    spec = {
        'mission_id': 'm_bridge_e2e',
        'x': 4.25,
        'y': -2.1,
        'z': 0.15,
        'max_temp_c': 320.5,
        'confidence': 0.91,
        'algorithm': 'opencv',
        'detected_at': '2026-12-11T12:01:00.000Z',
        'rgb_path': str(rgb_src),
        'thermal_path': str(th_src),
        'before_rgb_path': None,
        'before_thermal_path': None,
    }

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
            return await upload_confirmed_ember('http://testserver', spec, client=client)

    ok, result = asyncio.run(_run())
    assert ok is True
    assert isinstance(result, dict)
    assert result['mission_id'] == 'm_bridge_e2e'
    assert result['x'] == 4.25
    assert result['rgb_url'].startswith('/static/snapshots/m_bridge_e2e_')
    assert result['thermal_url'].startswith('/static/snapshots/m_bridge_e2e_')


def test_outbound_ws_buffer_preserves_mission_state_across_poses_and_failures():
    buf = OutboundWsBuffer(max_events=20)
    buf.push('mission_state', {
        'mission_id': 'm_999',
        'state': 'IDLE',
        'reason': 'COMPLETED',
        'current_waypoint_index': 2,
        'total_waypoints': 2,
    })
    # 300개 위치 메시지가 밀려와도 mission_state 종료 이벤트가 제거되지 않음
    for i in range(300):
        buf.push('robot_pose', {'x': float(i), 'y': 0.0, 'yaw': 0.0})

    # 신뢰 이벤트(mission_state)가 위치보다 먼저 선택됨
    nxt = buf.peek_next()
    assert nxt is not None
    kind, msg = nxt
    assert kind == 'event'
    assert msg['type'] == 'mission_state'
    assert msg['payload']['reason'] == 'COMPLETED'

    # ws.send() 실패(ack_sent 미호출) 시 동일 메시지가 그대로 유지됨
    retry_nxt = buf.peek_next()
    assert retry_nxt is not None
    assert retry_nxt[1] is msg

    # 전송 성공 확인 후 제거 → 최신 위치(299.0)만 남음
    buf.ack_sent(kind, msg)
    pose_nxt = buf.peek_next()
    assert pose_nxt is not None
    assert pose_nxt[0] == 'pose'
    assert pose_nxt[1]['payload']['x'] == 299.0
    buf.ack_sent(*pose_nxt)
    assert buf.peek_next() is None

    # 재연결 시 최신 mission_state 자동 재전송
    buf.on_reconnected()
    re_nxt = buf.peek_next()
    assert re_nxt is not None
    assert re_nxt[1]['type'] == 'mission_state'
    assert re_nxt[1]['payload']['reason'] == 'COMPLETED'


def test_upload_suspect_ember_and_promote_against_real_fastapi_backend(tmp_path: Path):
    """브리지에서 suspect 업로드(스냅샷 없음/있음) 후 confirmed 승격까지 E2E 검증한다."""
    if str(_BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(_BACKEND_DIR))
    import database as backend_db  # noqa: E402
    from ember_bridge.bridge_core import build_suspect_upload_spec  # noqa: E402
    from main import create_app  # noqa: E402

    db_path = tmp_path / 'bridge_suspect.db'
    snap_dir = tmp_path / 'snapshots'
    maps_dir = tmp_path / 'maps'
    app = create_app(db_path=db_path, snapshots_dir=snap_dir, maps_dir=maps_dir)
    backend_db.init_db(db_path)
    backend_db.create_mission('m_bridge_sus', [{'x': 1.0, 'y': 0.0, 'yaw': None}], '2026-12-16T01:00:00.000Z', db_path=db_path)

    suspect_spec = build_suspect_upload_spec(json.dumps({
        'mission_id': 'm_bridge_sus',
        'stage': 'suspect',
        'x': 3.0,
        'y': -2.0,
        'z': 0.1,
        'max_temp_c': 61.5,
        'confidence': 0.77,
        'algorithm': 'yolo',
    }))
    assert suspect_spec is not None and suspect_spec['stage'] == 'suspect'

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
            return await upload_confirmed_ember('http://testserver', suspect_spec, client=client)

    ok, result = asyncio.run(_run())
    assert ok is True
    assert isinstance(result, dict)
    assert result['stage'] == 'suspect'
    assert result['mission_id'] == 'm_bridge_sus'


def test_suppression_upload_spec():
    from ember_bridge.bridge_core import build_suppression_upload_spec
    raw = '{"mission_id": "m", "status": "SUPPRESSED", "x": 1, "y": 2, "z": 0, "attempts": 1}'
    assert build_suppression_upload_spec(raw)['kind'] == 'suppression'
    assert build_suppression_upload_spec(raw.replace('SUPPRESSED', 'OTHER')) is None
    assert build_suppression_upload_spec('{}') is None
