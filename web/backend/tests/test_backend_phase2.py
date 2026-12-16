"""Fire_Digger Backend 2차 API·WebSocket 통합 테스트.
역할: TSP 최단 경로, ㄹ자 커버리지 + 기탐색 구역 제외/초기화, 알고리즘 전환 중계,
      탑뷰 맵 업로드 및 /ws/client 실시간 map_updated 브로드캐스트를 검증한다.
연동: web/backend/main.py, path_planner.py, ws_manager.py (pytest).
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from main import create_app  # noqa: E402


def _make_client(tmp_path: Path) -> TestClient:
    app = create_app(
        db_path=tmp_path / "test_phase2.db",
        snapshots_dir=tmp_path / "snapshots",
        maps_dir=tmp_path / "maps",
    )
    return TestClient(app)


def test_optimize_tsp_reduces_distance_and_supports_return(tmp_path: Path):
    with _make_client(tmp_path) as client:
        res = client.post(
            "/api/path/optimize-tsp",
            json={
                "start": {"x": 0.0, "y": 0.0},
                "points": [
                    {"x": 10.0, "y": 0.0},
                    {"x": 2.0, "y": 0.0},
                    {"x": 6.0, "y": 0.0},
                ],
                "return_to_start": False,
            },
        )
        assert res.status_code == 200
        body = res.json()
        xs = [wp["x"] for wp in body["waypoints"]]
        assert xs == [2.0, 6.0, 10.0]
        assert body["total_distance_m"] == 10.0

        res_ret = client.post(
            "/api/path/optimize-tsp",
            json={
                "start": {"x": 0.0, "y": 0.0},
                "points": [{"x": 3.0, "y": 4.0}],
                "return_to_start": True,
            },
        )
        assert res_ret.status_code == 200
        assert len(res_ret.json()["waypoints"]) == 2
        assert res_ret.json()["total_distance_m"] == 10.0


def test_coverage_boustrophedon_and_visited_exclusion(tmp_path: Path):
    with _make_client(tmp_path) as client:
        # 1) 기본 ㄹ자 경로 생성 (0~4m × 0~4m, 간격 2m → 3개 레인, 6개 웨이포인트)
        res_all = client.post(
            "/api/path/generate-coverage",
            json={
                "min_x": 0.0,
                "min_y": 0.0,
                "max_x": 4.0,
                "max_y": 4.0,
                "lane_spacing_m": 2.0,
                "start": {"x": 0.0, "y": 0.0},
                "exclude_visited": False,
            },
        )
        assert res_all.status_code == 200
        wps_all = res_all.json()["waypoints"]
        assert len(wps_all) == 6
        assert (wps_all[0]["x"], wps_all[0]["y"]) == (0.0, 0.0)
        assert (wps_all[1]["x"], wps_all[1]["y"]) == (4.0, 0.0)
        # 두 번째 레인은 오른쪽→왼쪽으로 ㄹ자 반전
        assert (wps_all[2]["x"], wps_all[2]["y"]) == (4.0, 2.0)
        assert (wps_all[3]["x"], wps_all[3]["y"]) == (0.0, 2.0)

        # 2) ROS 주행 중 첫 번째 레인(y=0, x=0..4) 방문 누적
        with client.websocket_connect("/ws/client") as cli_ws, client.websocket_connect("/ws/ros") as ros_ws:
            # ros_status(True) 수신 소비
            assert cli_ws.receive_json()["payload"]["ros_connected"] is True
            ros_ws.send_json(
                {
                    "type": "mission_state",
                    "timestamp": "2026-12-15T00:00:00.000Z",
                    "payload": {
                        "mission_id": "m_cov_1",
                        "state": "PATROL",
                        "reason": None,
                        "current_waypoint_index": 0,
                        "total_waypoints": 2,
                    },
                }
            )
            cli_ws.receive_json()

            for x in (0.0, 1.0, 2.0, 3.0, 4.0):
                ros_ws.send_json(
                    {
                        "type": "robot_pose",
                        "timestamp": "2026-12-15T00:00:01.000Z",
                        "payload": {"x": x, "y": 0.0, "yaw": 0.0},
                    }
                )
                cli_ws.receive_json()

            visited = client.get("/api/path/visited").json()["points"]
            assert len(visited) == 5

            # 3) exclude_visited=True로 다시 생성 → y=0 레인은 제외되어 4개 웨이포인트만 남음
            res_excl = client.post(
                "/api/path/generate-coverage",
                json={
                    "min_x": 0.0,
                    "min_y": 0.0,
                    "max_x": 4.0,
                    "max_y": 4.0,
                    "lane_spacing_m": 2.0,
                    "start": {"x": 0.0, "y": 0.0},
                    "exclude_visited": True,
                },
            )
            assert res_excl.status_code == 200
            wps_excl = res_excl.json()["waypoints"]
            assert len(wps_excl) == 4
            assert all(wp["y"] > 0.5 for wp in wps_excl)

            # 4) DELETE /api/path/visited → 기록 초기화 + WS visited_cleared 수신
            res_del = client.delete("/api/path/visited")
            assert res_del.status_code == 200
            assert res_del.json()["points"] == []
            cleared_evt = cli_ws.receive_json()
            assert cleared_evt["type"] == "visited_cleared"


def _make_png_bytes(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (30, 40, 32)).save(buf, format="PNG")
    return buf.getvalue()


def test_vision_algorithm_switch_and_map_upload_push(tmp_path: Path):
    with _make_client(tmp_path) as client:
        # ROS 미연결 시 503
        res_503 = client.post("/api/vision/algorithm", json={"algorithm": "yolo"})
        assert res_503.status_code == 503

        # 손상된 PNG / 해상도 불일치 업로드는 기존 맵을 덮어쓰지 않고 422 거부
        bad_png_res = client.post(
            "/api/map",
            data={
                "width_px": "400",
                "height_px": "400",
                "resolution": "0.05",
                "origin_x": "-10.0",
                "origin_y": "-10.0",
            },
            files={"image_file": ("bad.png", b"not-a-valid-png", "image/png")},
        )
        assert bad_png_res.status_code == 422

        mismatch_res = client.post(
            "/api/map",
            data={
                "width_px": "400",
                "height_px": "400",
                "resolution": "0.05",
                "origin_x": "-10.0",
                "origin_y": "-10.0",
            },
            files={"image_file": ("wrong_size.png", _make_png_bytes(64, 64), "image/png")},
        )
        assert mismatch_res.status_code == 422

        with client.websocket_connect("/ws/client") as cli_ws, client.websocket_connect("/ws/ros") as ros_ws:
            assert cli_ws.receive_json()["payload"]["ros_connected"] is True  # ros_status

            # 알고리즘 전환 요청 → 202 + /ws/ros로 set_algorithm 전달
            res_202 = client.post("/api/vision/algorithm", json={"algorithm": "yolo"})
            assert res_202.status_code == 202
            assert res_202.json() == {"algorithm": "yolo", "status": "PENDING"}
            ros_cmd = ros_ws.receive_json()
            assert ros_cmd["type"] == "set_algorithm"
            assert ros_cmd["payload"] == {"algorithm": "yolo"}

            # 유효한 PNG 탑뷰 맵 업로드 → 200 + 버전별 파일 저장 + /ws/client로 map_updated 푸시
            valid_png = _make_png_bytes(400, 400)
            res_map = client.post(
                "/api/map",
                data={
                    "width_px": "400",
                    "height_px": "400",
                    "resolution": "0.05",
                    "origin_x": "-10.0",
                    "origin_y": "-10.0",
                },
                files={"image_file": ("topview_map.png", valid_png, "image/png")},
            )
            assert res_map.status_code == 200
            map_body = res_map.json()
            assert map_body["width_px"] == 400
            assert map_body["origin_x"] == -10.0
            assert map_body["image_url"].startswith("/static/maps/topview_map_")
            assert map_body["image_url"].endswith(".png")

            evt = cli_ws.receive_json()
            assert evt["type"] == "map_updated"
            assert evt["payload"]["image_url"] == map_body["image_url"]

            get_meta = client.get("/api/map").json()
            assert get_meta["origin_x"] == -10.0
            assert get_meta["image_url"] == map_body["image_url"]


def test_coverage_rejects_huge_coords_and_excessive_lanes(tmp_path: Path):
    with _make_client(tmp_path) as client:
        # 1e16 + 0.2 == 1e16 부동소수점 정체 방지 (span_y > 0)
        res_huge = client.post(
            "/api/path/generate-coverage",
            json={
                "min_x": 0.0,
                "max_x": 10.0,
                "min_y": 1e16,
                "max_y": 1e16 + 4.0,
                "lane_spacing_m": 0.2,
            },
        )
        assert res_huge.status_code == 422

        # 레인 수 상한 초과 거부 (500m / 0.5m = 1001 > 200)
        res_many = client.post(
            "/api/path/generate-coverage",
            json={
                "min_x": 0.0,
                "max_x": 10.0,
                "min_y": 0.0,
                "max_y": 500.0,
                "lane_spacing_m": 0.5,
            },
        )
        assert res_many.status_code == 422


def test_suspect_ember_persisted_and_promoted_to_confirmed(tmp_path: Path):
    """의심(suspect) 구역 DB 저장 → 미확정 유지 + 동일 지점 confirmed 승격(중복 없음) 검증."""
    import database as db_mod

    with _make_client(tmp_path) as client:
        with client.websocket_connect("/ws/client") as cli_ws, client.websocket_connect("/ws/ros") as ros_ws:
            assert cli_ws.receive_json()["payload"]["ros_connected"] is True  # ros_status
            m_res = client.post("/api/missions", json={"waypoints": [{"x": 1.0, "y": 2.0, "yaw": None}]})
            assert m_res.status_code == 201
            mission_id = m_res.json()["id"]
            _ = ros_ws.receive_json()  # mission_start

            # 1) 스냅샷 없는 suspect 저장 (재발화 방지용 재확인 기록)
            s1 = client.post(
                "/api/embers",
                data={
                    "mission_id": mission_id,
                    "stage": "suspect",
                    "x": 2.0,
                    "y": 3.0,
                    "z": 0.1,
                    "max_temp_c": 52.0,
                    "confidence": 0.72,
                    "algorithm": "yolo",
                },
            )
            assert s1.status_code == 201
            b1 = s1.json()
            assert b1["stage"] == "suspect"
            assert b1["rgb_url"] == ""
            assert b1["thermal_url"] == ""
            ev1 = cli_ws.receive_json()
            assert ev1["type"] == "ember_recorded"
            assert ev1["payload"]["id"] == b1["id"]

            # 2) 다른 지점에 스냅샷 있는 suspect 저장 후 같은 지점 confirmed 승격 확인
            s2 = client.post(
                "/api/embers",
                data={
                    "mission_id": mission_id,
                    "stage": "suspect",
                    "x": 6.0,
                    "y": 1.0,
                    "z": 0.2,
                    "max_temp_c": 68.0,
                    "confidence": 0.80,
                    "algorithm": "yolo",
                },
                files={
                    "rgb_file": ("before_r.jpg", b"FAKE_SUSPECT_RGB", "image/jpeg"),
                    "thermal_file": ("before_t.jpg", b"FAKE_SUSPECT_TH", "image/jpeg"),
                },
            )
            assert s2.status_code == 201
            b2 = s2.json()
            assert b2["stage"] == "suspect"
            assert b2["rgb_url"].endswith("_rgb.jpg")
            _ = cli_ws.receive_json()  # ember_recorded

            # 같은 지점(0.2m 오차) confirmed 업로드 → 동일 ID 승격 + 기존 suspect 스냅샷이 before_*로 보존
            c2 = client.post(
                "/api/embers",
                data={
                    "mission_id": mission_id,
                    "stage": "confirmed",
                    "x": 6.15,
                    "y": 1.10,
                    "z": 0.2,
                    "max_temp_c": 295.0,
                    "confidence": 0.96,
                    "algorithm": "yolo",
                },
                files={
                    "rgb_file": ("after_r.jpg", b"FAKE_CONF_RGB", "image/jpeg"),
                    "thermal_file": ("after_t.jpg", b"FAKE_CONF_TH", "image/jpeg"),
                },
            )
            assert c2.status_code == 201
            bc2 = c2.json()
            assert bc2["id"] == b2["id"]
            assert bc2["stage"] == "confirmed"
            assert bc2["max_temp_c"] == 295.0
            assert bc2["before_rgb_url"] is not None
            assert bc2["before_thermal_url"] is not None
            ev2 = cli_ws.receive_json()
            assert ev2["type"] == "ember_confirmed"
            assert ev2["payload"]["id"] == b2["id"]

            # 미션 열원 조회 시 총 2건 (1건 suspect 유지 + 1건 confirmed 승격)
            listed = client.get(f"/api/missions/{mission_id}/embers").json()["embers"]
            assert len(listed) == 2
            stages_by_id = {e["id"]: e["stage"] for e in listed}
            assert stages_by_id == {b1["id"]: "suspect", b2["id"]: "confirmed"}

            # confirmed인데 스냅샷 누락 시 여전히 422 거부 (기존 계약 유지)
            bad_conf = client.post(
                "/api/embers",
                data={
                    "mission_id": mission_id,
                    "stage": "confirmed",
                    "x": 9.0,
                    "y": 9.0,
                    "z": 0.0,
                    "max_temp_c": 240.0,
                },
            )
            assert bad_conf.status_code == 422

    # 기존 DB(stage 컬럼 없는 레거시 스키마) 자동 마이그레이션 검증
    legacy_db = tmp_path / "legacy.db"
    import sqlite3
    with sqlite3.connect(str(legacy_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE missions (id TEXT PRIMARY KEY, status TEXT NOT NULL, waypoints_json TEXT NOT NULL, created_at TEXT NOT NULL, ended_at TEXT);
            CREATE TABLE embers (id INTEGER PRIMARY KEY AUTOINCREMENT, mission_id TEXT NOT NULL, x REAL NOT NULL, y REAL NOT NULL, z REAL NOT NULL, max_temp_c REAL NOT NULL, confidence REAL NOT NULL DEFAULT 1.0, algorithm TEXT NOT NULL DEFAULT 'opencv', rgb_url TEXT NOT NULL, thermal_url TEXT NOT NULL, before_rgb_url TEXT, before_thermal_url TEXT, detected_at TEXT NOT NULL);
            INSERT INTO missions VALUES ('m_old', 'COMPLETED', '[]', '2026-12-10T00:00:00Z', '2026-12-10T00:05:00Z');
            INSERT INTO embers (mission_id, x, y, z, max_temp_c, rgb_url, thermal_url, detected_at) VALUES ('m_old', 1.0, 2.0, 0.0, 250.0, '/a.jpg', '/b.jpg', '2026-12-10T00:01:00Z');
            """
        )
    db_mod.init_db(legacy_db)
    migrated = db_mod.list_embers_by_mission("m_old", db_path=legacy_db)
    assert len(migrated) == 1 and migrated[0]["stage"] == "confirmed"


def test_promotion_cache_buster_rollback_and_late_suspect_dedup(tmp_path: Path):
    """승격 캐시 버스터, 롤백 시 원본 보존, 지연 suspect 고아/중복 WS 방지, SQLite WAL을 검증한다."""
    import sqlite3
    import database as db_mod

    with _make_client(tmp_path) as client:
        # 1) SQLite WAL 및 busy_timeout 검증
        with db_mod.get_connection(client.app.state.db_path) as conn:
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
            assert str(journal_mode).lower() == "wal"
            assert int(busy_timeout) >= 5000

        with client.websocket_connect("/ws/client") as cli_ws, client.websocket_connect("/ws/ros") as ros_ws:
            assert cli_ws.receive_json()["payload"]["ros_connected"] is True
            m_res = client.post("/api/missions", json={"waypoints": [{"x": 1.0, "y": 1.0, "yaw": None}]})
            mission_id = m_res.json()["id"]
            _ = ros_ws.receive_json()

            # 2) suspect 저장 → 승격 시 rgb_url/thermal_url에 ?v= 캐시 버스터가 붙어 이전 URL과 구분됨
            s_res = client.post(
                "/api/embers",
                data={
                    "mission_id": mission_id,
                    "stage": "suspect",
                    "x": 3.0,
                    "y": 4.0,
                    "z": 0.1,
                    "max_temp_c": 65.0,
                },
                files={
                    "rgb_file": ("s_rgb.jpg", b"SUSPECT_RGB_ORIG", "image/jpeg"),
                    "thermal_file": ("s_th.jpg", b"SUSPECT_TH_ORIG", "image/jpeg"),
                },
            )
            assert s_res.status_code == 201
            s_body = s_res.json()
            assert cli_ws.receive_json()["type"] == "ember_recorded"

            # 3) 승격 트랜잭션 실패 시 기존 suspect 원본 스냅샷이 삭제되지 않고 복원되는지 검증
            db_path = client.app.state.db_path
            snap_dir = client.app.state.snapshots_dir
            orig_rgb_path = snap_dir / f"{mission_id}_{s_body['id']}_rgb.jpg"
            orig_th_path = snap_dir / f"{mission_id}_{s_body['id']}_thermal.jpg"
            assert orig_rgb_path.read_bytes() == b"SUSPECT_RGB_ORIG"

            # 잘못된 algorithm CHECK 제약 위반을 유도해 UPDATE 단계에서 DB 롤백 발생
            try:
                db_mod.create_ember_with_snapshots(
                    mission_id=mission_id,
                    stage="confirmed",
                    x=3.1,
                    y=4.0,
                    z=0.1,
                    max_temp_c=310.0,
                    confidence=0.95,
                    algorithm="invalid_algo_for_rollback",
                    detected_at="2026-12-16T00:00:00.000Z",
                    rgb_bytes=b"CORRUPT_AFTER_RGB",
                    thermal_bytes=b"CORRUPT_AFTER_TH",
                    db_path=db_path,
                    snapshots_dir=snap_dir,
                )
                assert False, "Expected sqlite3.IntegrityError"
            except sqlite3.IntegrityError:
                pass

            # 롤백 후 원본 파일이 보존되고 before_* 잔여 파일은 정리되어야 함
            assert orig_rgb_path.is_file() and orig_rgb_path.read_bytes() == b"SUSPECT_RGB_ORIG"
            assert orig_th_path.is_file() and orig_th_path.read_bytes() == b"SUSPECT_TH_ORIG"
            assert not (snap_dir / f"{mission_id}_{s_body['id']}_before_rgb.jpg").exists()

            # 4) 정상 승격 시 ?v= 캐시 버스터 및 BEFORE/AFTER 내용 분리 확인
            c_res = client.post(
                "/api/embers",
                data={
                    "mission_id": mission_id,
                    "stage": "confirmed",
                    "x": 3.1,
                    "y": 4.0,
                    "z": 0.1,
                    "max_temp_c": 310.0,
                },
                files={
                    "rgb_file": ("c_rgb.jpg", b"AFTER_RGB_NEW", "image/jpeg"),
                    "thermal_file": ("c_th.jpg", b"AFTER_TH_NEW", "image/jpeg"),
                },
            )
            assert c_res.status_code == 201
            c_body = c_res.json()
            assert c_body["id"] == s_body["id"]
            assert "?v=" in c_body["rgb_url"] and c_body["rgb_url"] != s_body["rgb_url"]
            assert "?v=" in c_body["thermal_url"] and c_body["thermal_url"] != s_body["thermal_url"]
            assert client.get(c_body["rgb_url"]).content == b"AFTER_RGB_NEW"
            assert client.get(c_body["before_rgb_url"]).content == b"SUSPECT_RGB_ORIG"
            assert cli_ws.receive_json()["type"] == "ember_confirmed"

            # 5) confirmed 이후 0.65m 떨어진 지연 suspect 도착 → 고아 미생성 + 중복 WS 미발행
            late_s = client.post(
                "/api/embers",
                data={
                    "mission_id": mission_id,
                    "stage": "suspect",
                    "x": 3.75,
                    "y": 4.0,
                    "z": 0.1,
                    "max_temp_c": 70.0,
                },
            )
            assert late_s.status_code == 201
            assert late_s.json()["id"] == c_body["id"]
            assert late_s.json()["stage"] == "confirmed"

            # 중복 WS가 큐에 쌓이지 않았는지 다음 이벤트(visited_cleared)로 확인
            client.delete("/api/path/visited")
            next_evt = cli_ws.receive_json()
            assert next_evt["type"] == "visited_cleared"

            listed = client.get(f"/api/missions/{mission_id}/embers").json()["embers"]
            assert len(listed) == 1


def test_reset_missions_database_guards_and_cleanup(tmp_path: Path):
    """DELETE /api/missions가 RUNNING 중 409 차단하고, IDLE 시 DB·스냅샷·시퀀스를 초기화하는지 검증."""
    with _make_client(tmp_path) as client:
        with client.websocket_connect("/ws/client") as cli_ws, client.websocket_connect("/ws/ros") as ros_ws:
            assert cli_ws.receive_json()["payload"]["ros_connected"] is True
            m_res = client.post("/api/missions", json={"waypoints": [{"x": 1.0, "y": 2.0, "yaw": None}]})
            mission_id = m_res.json()["id"]
            _ = ros_ws.receive_json()

            e_res = client.post(
                "/api/embers",
                data={"mission_id": mission_id, "x": 1.0, "y": 2.0, "z": 0.1, "max_temp_c": 260.0},
                files={
                    "rgb_file": ("r.jpg", b"RGB_DATA", "image/jpeg"),
                    "thermal_file": ("t.jpg", b"TH_DATA", "image/jpeg"),
                },
            )
            assert e_res.status_code == 201
            assert cli_ws.receive_json()["type"] == "ember_confirmed"

            # RUNNING 중에는 409 Conflict로 차단
            blocked = client.delete("/api/missions")
            assert blocked.status_code == 409

            # 미션 종료 후 DELETE /api/missions → DB·스냅샷 초기화 + WS db_reset
            ros_ws.send_json(
                {
                    "type": "mission_state",
                    "timestamp": "2026-12-16T06:00:00.000Z",
                    "payload": {
                        "mission_id": mission_id,
                        "state": "IDLE",
                        "reason": "COMPLETED",
                        "current_waypoint_index": 1,
                        "total_waypoints": 1,
                    },
                }
            )
            assert cli_ws.receive_json()["type"] == "mission_state"

            reset_res = client.delete("/api/missions")
            assert reset_res.status_code == 200
            assert reset_res.json() == {
                "deleted_missions": 1,
                "deleted_embers": 1,
                "deleted_snapshots": 2,
            }
            ws_evt = cli_ws.receive_json()
            assert ws_evt["type"] == "db_reset"
            assert ws_evt["payload"]["deleted_missions"] == 1
            assert client.get("/api/missions").json()["missions"] == []
            assert list(client.app.state.snapshots_dir.glob("*.jpg")) == []

            # 시퀀스 초기화 확인: 새 미션의 첫 열원 ID가 1부터 다시 시작
            m2 = client.post("/api/missions", json={"waypoints": [{"x": 2.0, "y": 2.0, "yaw": None}]}).json()
            _ = ros_ws.receive_json()
            e2 = client.post(
                "/api/embers",
                data={"mission_id": m2["id"], "x": 2.0, "y": 2.0, "z": 0.1, "max_temp_c": 270.0},
                files={
                    "rgb_file": ("r2.jpg", b"RGB2", "image/jpeg"),
                    "thermal_file": ("t2.jpg", b"TH2", "image/jpeg"),
                },
            ).json()
            assert e2["id"] == 1
