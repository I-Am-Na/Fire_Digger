"""Fire_Digger 1차 MVP Backend(REST 7종, WS 2종, SQLite, Heartbeat) 자동 검증 테스트.

FastAPI TestClient를 사용해 docs/INTERFACE_SPEC.md의 모든 1차 계약,
에러 가드(400/404/409/422/503), 스냅샷 저장, Heartbeat 타임아웃을 검증한다.
"""

from __future__ import annotations

import asyncio
import io
import sqlite3
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import create_app
from ws_manager import ConnectionManager


def _make_jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path):
    db_path = tmp_path / "fire_digger.db"
    snapshots_dir = tmp_path / "snapshots"
    app = create_app(
        db_path=db_path,
        snapshots_dir=snapshots_dir,
        maps_dir=tmp_path / "maps",
        heartbeat_timeout_sec=10.0,
        heartbeat_check_interval_sec=0.5,
    )
    with TestClient(app) as tc:
        yield tc


@pytest.fixture()
def fast_hb_client(tmp_path: Path):
    db_path = tmp_path / "fire_digger_hb.db"
    snapshots_dir = tmp_path / "snapshots_hb"
    app = create_app(
        db_path=db_path,
        snapshots_dir=snapshots_dir,
        heartbeat_timeout_sec=0.35,
        heartbeat_check_interval_sec=0.1,
    )
    with TestClient(app) as tc:
        yield tc


def test_db_schema_and_foreign_keys(client: TestClient):
    db_path: Path = client.app.state.db_path
    assert db_path.is_file()

    conn = sqlite3.connect(str(db_path))
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    indexes = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
    }
    conn.close()

    assert "missions" in tables
    assert "embers" in tables
    assert "idx_embers_mission_id" in indexes
    assert "idx_missions_created_at" in indexes


def test_map_meta_and_static_serving(client: TestClient):
    res = client.get("/api/map")
    assert res.status_code == 200
    meta = res.json()
    assert meta == {
        "image_url": "/static/maps/topview_map.png",
        "width_px": 1000,
        "height_px": 1000,
        "resolution": 0.05,
        "origin_x": -25.0,
        "origin_y": -25.0,
    }

    img_res = client.get(meta["image_url"])
    assert img_res.status_code == 200
    assert img_res.headers["content-type"].startswith("image/png")


def test_system_status_and_mission_guards(client: TestClient):
    # Initial status (ROS disconnected)
    status_res = client.get("/api/system/status")
    assert status_res.status_code == 200
    body = status_res.json()
    assert body["ros_connected"] is False
    assert body["active_mission_id"] is None
    assert body["fsm_state"] == "IDLE"

    # 400: empty waypoints
    res_400 = client.post("/api/missions", json={"waypoints": []})
    assert res_400.status_code == 400

    # 503: ROS disconnected
    res_503 = client.post(
        "/api/missions",
        json={"waypoints": [{"x": 5.0, "y": 2.0, "yaw": None}]},
    )
    assert res_503.status_code == 503

    # 404: stop non-existent mission
    res_404 = client.post("/api/missions/m_nonexistent/stop")
    assert res_404.status_code == 404


def test_full_mission_ember_and_ws_flow(client: TestClient):
    waypoints = [
        {"x": 5.0, "y": 2.0, "yaw": None},
        {"x": 12.0, "y": -3.0, "yaw": 1.57},
    ]

    with client.websocket_connect("/ws/client") as ws_client:
        with client.websocket_connect("/ws/ros") as ws_ros:
            # 1) ros_status -> true
            msg = ws_client.receive_json()
            assert msg["type"] == "ros_status"
            assert msg["payload"] == {"ros_connected": True}

            # 2) robot_pose relay + system/status reflection
            ws_ros.send_json(
                {
                    "type": "robot_pose",
                    "timestamp": "2026-12-10T12:45:00.000Z",
                    "payload": {"x": 1.5, "y": -0.5, "yaw": 0.25},
                }
            )
            pose_msg = ws_client.receive_json()
            assert pose_msg["type"] == "robot_pose"
            assert pose_msg["payload"] == {"x": 1.5, "y": -0.5, "yaw": 0.25}

            # 3) POST /api/missions -> 201 + mission_start on /ws/ros
            create_res = client.post("/api/missions", json={"waypoints": waypoints})
            assert create_res.status_code == 201
            mission = create_res.json()
            mission_id = mission["id"]
            assert mission["status"] == "RUNNING"
            assert mission["ended_at"] is None
            assert mission["waypoints"] == waypoints

            ros_cmd = ws_ros.receive_json()
            assert ros_cmd["type"] == "mission_start"
            assert ros_cmd["payload"]["mission_id"] == mission_id
            assert ros_cmd["payload"]["waypoints"] == waypoints

            # 4) 409 guard while mission is RUNNING
            dup_res = client.post("/api/missions", json={"waypoints": waypoints})
            assert dup_res.status_code == 409

            # 5) mission_state PATROL -> client relay + system/status recovery
            ws_ros.send_json(
                {
                    "type": "mission_state",
                    "timestamp": "2026-12-10T12:45:02.000Z",
                    "payload": {
                        "mission_id": mission_id,
                        "state": "PATROL",
                        "reason": None,
                        "current_waypoint_index": 1,
                        "total_waypoints": 2,
                    },
                }
            )
            state_msg = ws_client.receive_json()
            assert state_msg["type"] == "mission_state"
            assert state_msg["payload"]["state"] == "PATROL"
            assert state_msg["payload"]["current_waypoint_index"] == 1

            sys_status = client.get("/api/system/status").json()
            assert sys_status["ros_connected"] is True
            assert sys_status["active_mission_id"] == mission_id
            assert sys_status["fsm_state"] == "PATROL"
            assert sys_status["current_waypoint_index"] == 1
            assert sys_status["robot_pose"] == {"x": 1.5, "y": -0.5, "yaw": 0.25}
            assert sys_status["active_waypoints"] == waypoints

            # 6) POST /api/embers -> 404 on bad mission_id
            rgb_bytes = _make_jpeg_bytes((200, 80, 40))
            thermal_bytes = _make_jpeg_bytes((255, 220, 30))
            bad_ember = client.post(
                "/api/embers",
                data={
                    "mission_id": "m_unknown",
                    "x": "1.0",
                    "y": "2.0",
                    "z": "0.1",
                    "max_temp_c": "300.0",
                },
                files={
                    "rgb_file": ("rgb.jpg", rgb_bytes, "image/jpeg"),
                    "thermal_file": ("thermal.jpg", thermal_bytes, "image/jpeg"),
                },
            )
            assert bad_ember.status_code == 404

            # 7) POST /api/embers -> 201 + snapshot files + ember_confirmed WS push
            ember_res = client.post(
                "/api/embers",
                data={
                    "mission_id": mission_id,
                    "x": "12.45",
                    "y": "-3.20",
                    "z": "0.12",
                    "max_temp_c": "318.4",
                    "confidence": "0.94",
                    "algorithm": "opencv",
                },
                files={
                    "rgb_file": ("rgb.jpg", rgb_bytes, "image/jpeg"),
                    "thermal_file": ("thermal.jpg", thermal_bytes, "image/jpeg"),
                },
            )
            assert ember_res.status_code == 201
            ember = ember_res.json()
            ember_id = ember["id"]
            assert ember["mission_id"] == mission_id
            assert ember["rgb_url"] == f"/static/snapshots/{mission_id}_{ember_id}_rgb.jpg"
            assert ember["thermal_url"] == f"/static/snapshots/{mission_id}_{ember_id}_thermal.jpg"
            assert ember["before_rgb_url"] is None
            assert ember["before_thermal_url"] is None

            snapshots_dir: Path = client.app.state.snapshots_dir
            assert (snapshots_dir / f"{mission_id}_{ember_id}_rgb.jpg").is_file()
            assert (snapshots_dir / f"{mission_id}_{ember_id}_thermal.jpg").is_file()

            # Verify custom snapshots_dir is served via /static/snapshots/...
            rgb_get = client.get(ember["rgb_url"])
            assert rgb_get.status_code == 200
            assert rgb_get.headers["content-type"].startswith("image/jpeg")

            # Verify non-finite form float is rejected with 422
            bad_inf = client.post(
                "/api/embers",
                data={
                    "mission_id": mission_id,
                    "x": "1e400",
                    "y": "0.0",
                    "z": "0.1",
                    "max_temp_c": "300.0",
                },
                files={
                    "rgb_file": ("rgb.jpg", rgb_bytes, "image/jpeg"),
                    "thermal_file": ("thermal.jpg", thermal_bytes, "image/jpeg"),
                },
            )
            assert bad_inf.status_code == 422

            ember_ws = ws_client.receive_json()
            assert ember_ws["type"] == "ember_confirmed"
            assert ember_ws["payload"] == ember

            # 8) POST /api/missions/{id}/stop -> 200 + mission_stop on /ws/ros
            stop_res = client.post(f"/api/missions/{mission_id}/stop")
            assert stop_res.status_code == 200
            assert stop_res.json() == {"mission_id": mission_id, "requested": True}

            stop_cmd = ws_ros.receive_json()
            assert stop_cmd["type"] == "mission_stop"
            assert stop_cmd["payload"] == {"mission_id": mission_id}

            # 9) mission_state IDLE + STOPPED -> DB updated + active state cleared
            ws_ros.send_json(
                {
                    "type": "mission_state",
                    "timestamp": "2026-12-10T12:46:00.000Z",
                    "payload": {
                        "mission_id": mission_id,
                        "state": "IDLE",
                        "reason": "STOPPED",
                        "current_waypoint_index": 1,
                        "total_waypoints": 2,
                    },
                }
            )
            end_msg = ws_client.receive_json()
            assert end_msg["type"] == "mission_state"
            assert end_msg["payload"]["state"] == "IDLE"
            assert end_msg["payload"]["reason"] == "STOPPED"

            # 409 when stopping already ended mission
            stop_again = client.post(f"/api/missions/{mission_id}/stop")
            assert stop_again.status_code == 409

            # 10) GET /api/missions & GET /api/missions/{id}/embers
            list_res = client.get("/api/missions")
            assert list_res.status_code == 200
            missions_list = list_res.json()["missions"]
            assert len(missions_list) == 1
            assert missions_list[0]["id"] == mission_id
            assert missions_list[0]["status"] == "STOPPED"
            assert missions_list[0]["ember_count"] == 1
            assert missions_list[0]["ended_at"] is not None

            embers_res = client.get(f"/api/missions/{mission_id}/embers")
            assert embers_res.status_code == 200
            assert embers_res.json()["embers"] == [ember]

        # After /ws/ros disconnects -> ros_status false
        disc_msg = ws_client.receive_json()
        assert disc_msg["type"] == "ros_status"
        assert disc_msg["payload"] == {"ros_connected": False}


def test_non_finite_waypoint_rejected(client: TestClient):
    res = client.post(
        "/api/missions",
        content='{"waypoints":[{"x":1e400,"y":0}]}',
        headers={"Content-Type": "application/json"},
    )
    assert res.status_code == 422


def test_deeply_nested_validation_error_returns_422(client: TestClient):
    nested = "[" * 500 + "1" + "]" * 500
    res = client.post(
        "/api/missions",
        content=f'{{"waypoints":[{{"x":{nested},"y":0}}]}}',
        headers={"Content-Type": "application/json"},
    )
    assert res.status_code == 422


def test_broadcast_closes_timed_out_client():
    class _SlowWebSocket:
        def __init__(self) -> None:
            self.closed_code: int | None = None

        async def send_json(self, _data) -> None:
            await asyncio.sleep(0.5)

        async def close(self, code: int = 1000) -> None:
            self.closed_code = code

    async def _run() -> None:
        manager = ConnectionManager(client_send_timeout_sec=0.05)
        slow_ws = _SlowWebSocket()
        manager._clients.add(slow_ws)  # type: ignore[arg-type]
        await manager.broadcast_clients("robot_pose", {"x": 0.0, "y": 0.0, "yaw": 0.0})
        assert slow_ws not in manager._clients
        assert slow_ws.closed_code == 1011

    asyncio.run(_run())


def test_heartbeat_timeout_and_recovery(fast_hb_client: TestClient):
    client = fast_hb_client
    with client.websocket_connect("/ws/client") as ws_client:
        with client.websocket_connect("/ws/ros") as ws_ros:
            assert ws_client.receive_json()["payload"] == {"ros_connected": True}

            # Wait past 0.35s test heartbeat timeout without sending heartbeat
            time.sleep(0.55)
            timeout_msg = ws_client.receive_json()
            assert timeout_msg["type"] == "ros_status"
            assert timeout_msg["payload"] == {"ros_connected": False}
            assert client.get("/api/system/status").json()["ros_connected"] is False

            # Send heartbeat -> should recover ros_connected=True
            ws_ros.send_json(
                {
                    "type": "heartbeat",
                    "timestamp": "2026-12-10T12:47:00.000Z",
                    "payload": {"node": "api_bridge_node", "sim_time_sec": 12.34},
                }
            )
            rec_msg = ws_client.receive_json()
            assert rec_msg["type"] == "ros_status"
            assert rec_msg["payload"] == {"ros_connected": True}
            assert client.get("/api/system/status").json()["ros_connected"] is True


def test_stale_running_mission_auto_closed_on_ros_idle(tmp_path: Path):
    import database

    db_path = tmp_path / "fire_digger_stale.db"
    snapshots_dir = tmp_path / "snapshots_stale"
    database.init_db(db_path)
    database.create_mission(
        mission_id="m_stale_0001",
        waypoints=[{"x": 1.0, "y": 2.0, "yaw": None}],
        created_at="2026-12-11T13:04:22.101Z",
        db_path=db_path,
    )

    app = create_app(db_path=db_path, snapshots_dir=snapshots_dir)
    with TestClient(app) as tc:
        # 서버 재시작 직후에는 DB의 RUNNING 미션이 복구되어 있음
        assert tc.get("/api/system/status").json()["active_mission_id"] == "m_stale_0001"

        with tc.websocket_connect("/ws/client") as ws_client:
            with tc.websocket_connect("/ws/ros") as ws_ros:
                assert ws_client.receive_json()["type"] == "ros_status"

                # ROS mission_manager가 초기 IDLE(mission_id=None, reason=None) 발행
                ws_ros.send_json(
                    {
                        "type": "mission_state",
                        "timestamp": "2026-12-15T08:00:00.000Z",
                        "payload": {
                            "mission_id": None,
                            "state": "IDLE",
                            "reason": None,
                            "current_waypoint_index": 0,
                            "total_waypoints": 0,
                        },
                    }
                )
                msg = ws_client.receive_json()
                assert msg["type"] == "mission_state"
                assert msg["payload"]["state"] == "IDLE"
                assert msg["payload"]["mission_id"] == "m_stale_0001"
                assert msg["payload"]["reason"] == "STOPPED"

                # DB에서도 STOPPED 처리되고 새 미션 생성(201)이 가능해야 함
                status_body = tc.get("/api/system/status").json()
                assert status_body["active_mission_id"] is None
                assert status_body["fsm_state"] == "IDLE"

                res = tc.post(
                    "/api/missions",
                    json={"waypoints": [{"x": 3.0, "y": 4.0, "yaw": None}]},
                )
                assert res.status_code == 201
