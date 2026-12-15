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
