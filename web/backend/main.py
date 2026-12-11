"""Fire_Digger FastAPI 관제 백엔드 엔트리포인트 (REST 7종 + WebSocket 2종).

docs/INTERFACE_SPEC.md(4·5·6절)에 따라 SQLite DB·로컬 스냅샷·임시 탑뷰 맵을
초기화하고, /ws/ros(PC B 브리지)와 /ws/client(프론트엔드) 실시간 중계를 제공한다.
"""

from __future__ import annotations

import logging
import math
import secrets
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_BACKEND_DIR = Path(__file__).resolve().parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import database
from config import (
    DB_PATH,
    HEARTBEAT_CHECK_INTERVAL_SEC,
    HEARTBEAT_TIMEOUT_SEC,
    SNAPSHOTS_DIR,
    STATIC_DIR,
    ensure_directories,
    load_map_meta,
    utc_now_iso,
)
from map_assets import ensure_placeholder_map
from schemas import (
    EmberListResponse,
    EmberResponse,
    MapMeta,
    MissionCreateRequest,
    MissionListResponse,
    MissionResponse,
    MissionStopResponse,
    SystemStatusResponse,
    VisionAlgorithm,
)
from ws_manager import ConnectionManager

logger = logging.getLogger("fire_digger.api")


_MAX_SANITIZE_DEPTH = 32


def _sanitize_json_value(value: Any, *, max_depth: int = _MAX_SANITIZE_DEPTH) -> Any:
    """비유한 float(NaN/inf)가 포함된 검증 에러 상세를 JSON 직렬화 가능하게 정규화한다."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if not isinstance(value, (dict, list, tuple)):
        return value

    root: Any = {} if isinstance(value, dict) else []
    stack: list[tuple[Any, Any, int]] = [(value, root, 0)]
    while stack:
        src, dst, depth = stack.pop()
        if isinstance(src, dict):
            for k, v in src.items():
                if isinstance(v, float) and not math.isfinite(v):
                    dst[k] = str(v)
                elif isinstance(v, (dict, list, tuple)):
                    if depth >= max_depth:
                        dst[k] = "<nested value truncated>"
                    else:
                        child: Any = {} if isinstance(v, dict) else []
                        dst[k] = child
                        stack.append((v, child, depth + 1))
                else:
                    dst[k] = v
        else:
            for v in src:
                if isinstance(v, float) and not math.isfinite(v):
                    dst.append(str(v))
                elif isinstance(v, (dict, list, tuple)):
                    if depth >= max_depth:
                        dst.append("<nested value truncated>")
                    else:
                        child = {} if isinstance(v, dict) else []
                        dst.append(child)
                        stack.append((v, child, depth + 1))
                else:
                    dst.append(v)
    return root


def _generate_mission_id() -> str:
    """m_YYYYMMDD_HHMMSS_<4hex> 형식의 고유 미션 ID를 생성한다."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = secrets.token_hex(2)
    return f"m_{stamp}_{suffix}"


def create_app(
    *,
    db_path: Path | None = None,
    snapshots_dir: Path | None = None,
    heartbeat_timeout_sec: float = HEARTBEAT_TIMEOUT_SEC,
    heartbeat_check_interval_sec: float = HEARTBEAT_CHECK_INTERVAL_SEC,
) -> FastAPI:
    """설정 가능한 FastAPI 앱 인스턴스를 생성한다 (운영·테스트 공용)."""
    target_db = db_path or DB_PATH
    target_snapshots = snapshots_dir or SNAPSHOTS_DIR
    ensure_directories(target_db)
    target_snapshots.mkdir(parents=True, exist_ok=True)
    ensure_placeholder_map()

    manager = ConnectionManager(
        heartbeat_timeout_sec=heartbeat_timeout_sec,
        heartbeat_check_interval_sec=heartbeat_check_interval_sec,
        db_path=target_db,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        database.init_db(target_db)
        ensure_placeholder_map()
        manager.sync_from_db()
        manager.start_heartbeat_monitor()
        try:
            yield
        finally:
            await manager.stop_heartbeat_monitor()

    app = FastAPI(
        title="Fire_Digger Backend API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.state.manager = manager
    app.state.db_path = target_db
    app.state.snapshots_dir = target_snapshots

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        safe_errors = _sanitize_json_value(exc.errors())
        return JSONResponse(
            status_code=422,
            content={"detail": jsonable_encoder(safe_errors)},
        )

    app.mount(
        "/static/snapshots",
        StaticFiles(directory=str(target_snapshots)),
        name="snapshots",
    )
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # ------------------------------------------------------------------
    # Phase 1 REST API (7 endpoints)
    # ------------------------------------------------------------------

    @app.get("/api/system/status", response_model=SystemStatusResponse)
    async def get_system_status() -> dict:
        """새로고침 시 초기 시스템 상태(ROS 연결·미션·포즈·웨이포인트)를 반환한다."""
        return manager.get_system_status()

    @app.get("/api/map", response_model=MapMeta)
    async def get_map_meta() -> dict:
        """2D 탑뷰 맵 이미지 URL과 World↔픽셀 변환 메타데이터를 반환한다."""
        return load_map_meta()

    @app.post(
        "/api/missions",
        response_model=MissionResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def create_mission(body: MissionCreateRequest) -> dict:
        """신규 순찰 미션을 생성하고 /ws/ros로 mission_start 명령을 전송한다."""
        if not body.waypoints:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="waypoints must not be empty",
            )

        running = database.get_running_mission(target_db)
        if running is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Mission '{running['id']}' is already RUNNING",
            )

        if not manager.ros_connected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ROS bridge (/ws/ros) is not connected",
            )

        mission_id = _generate_mission_id()
        created_at = utc_now_iso()
        waypoints_dicts = [wp.model_dump() for wp in body.waypoints]

        mission = database.create_mission(
            mission_id=mission_id,
            waypoints=waypoints_dicts,
            created_at=created_at,
            db_path=target_db,
        )

        sent = await manager.send_to_ros(
            "mission_start",
            {
                "mission_id": mission_id,
                "waypoints": waypoints_dicts,
            },
        )
        if not sent:
            database.delete_mission(mission_id, db_path=target_db)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Failed to dispatch mission_start to ROS bridge",
            )

        manager.active_mission_id = mission_id
        manager.active_waypoints = waypoints_dicts
        manager.current_waypoint_index = 0
        return mission

    @app.post(
        "/api/missions/{mission_id}/stop",
        response_model=MissionStopResponse,
        status_code=status.HTTP_200_OK,
    )
    async def stop_mission(mission_id: str) -> dict:
        """진행 중인 미션에 대해 /ws/ros로 mission_stop 명령을 전송한다."""
        mission = database.get_mission(mission_id, db_path=target_db)
        if mission is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Mission '{mission_id}' not found",
            )

        if mission["status"] != "RUNNING":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Mission '{mission_id}' is already {mission['status']}",
            )

        if not manager.ros_connected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ROS bridge (/ws/ros) is not connected",
            )

        sent = await manager.send_to_ros("mission_stop", {"mission_id": mission_id})
        if not sent:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Failed to dispatch mission_stop to ROS bridge",
            )

        return {"mission_id": mission_id, "requested": True}

    @app.get("/api/missions", response_model=MissionListResponse)
    async def get_missions(
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        """최신순(created_at DESC) 미션 목록과 열원 탐지 개수를 반환한다."""
        missions = database.list_missions(limit=limit, offset=offset, db_path=target_db)
        return {"missions": missions}

    @app.get("/api/missions/{mission_id}/embers", response_model=EmberListResponse)
    async def get_mission_embers(mission_id: str) -> dict:
        """특정 미션에 속한 확정 열원 목록을 반환한다."""
        mission = database.get_mission(mission_id, db_path=target_db)
        if mission is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Mission '{mission_id}' not found",
            )
        embers = database.list_embers_by_mission(mission_id, db_path=target_db)
        return {"embers": embers}

    @app.post(
        "/api/embers",
        response_model=EmberResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_ember(
        mission_id: str = Form(...),
        x: float = Form(...),
        y: float = Form(...),
        z: float = Form(...),
        max_temp_c: float = Form(...),
        confidence: float = Form(1.0),
        algorithm: VisionAlgorithm = Form("opencv"),
        detected_at: Optional[str] = Form(None),
        rgb_file: UploadFile = File(...),
        thermal_file: UploadFile = File(...),
        before_rgb_file: Optional[UploadFile] = File(None),
        before_thermal_file: Optional[UploadFile] = File(None),
    ) -> dict:
        """확정 열원 좌표·온도와 스냅샷을 저장하고 /ws/client에 ember_confirmed를 푸시한다."""
        numeric_fields = {
            "x": x,
            "y": y,
            "z": z,
            "max_temp_c": max_temp_c,
            "confidence": confidence,
        }
        for field_name, field_val in numeric_fields.items():
            if not math.isfinite(field_val):
                raise HTTPException(
                    status_code=422,
                    detail=f"Field '{field_name}' must be a finite number",
                )

        mission = database.get_mission(mission_id, db_path=target_db)
        if mission is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Mission '{mission_id}' not found",
            )

        rgb_bytes = await rgb_file.read()
        thermal_bytes = await thermal_file.read()
        before_rgb_bytes = await before_rgb_file.read() if before_rgb_file is not None else None
        before_thermal_bytes = (
            await before_thermal_file.read() if before_thermal_file is not None else None
        )

        ember = database.create_ember_with_snapshots(
            mission_id=mission_id,
            x=x,
            y=y,
            z=z,
            max_temp_c=max_temp_c,
            confidence=confidence,
            algorithm=algorithm,
            detected_at=detected_at or utc_now_iso(),
            rgb_bytes=rgb_bytes,
            thermal_bytes=thermal_bytes,
            before_rgb_bytes=before_rgb_bytes,
            before_thermal_bytes=before_thermal_bytes,
            db_path=target_db,
            snapshots_dir=target_snapshots,
        )

        await manager.broadcast_clients("ember_confirmed", ember)
        return ember

    # ------------------------------------------------------------------
    # WebSocket Brokers (2 endpoints)
    # ------------------------------------------------------------------

    @app.websocket("/ws/ros")
    async def ws_ros(websocket: WebSocket) -> None:
        """PC B api_bridge_node와 양방향 통신하는 ROS 브리지 WebSocket 엔드포인트."""
        await manager.connect_ros(websocket)
        try:
            while True:
                data = await websocket.receive_json()
                if isinstance(data, dict):
                    await manager.handle_ros_message(data)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.warning("Error on /ws/ros: %s", exc)
        finally:
            await manager.disconnect_ros(websocket)

    @app.websocket("/ws/client")
    async def ws_client(websocket: WebSocket) -> None:
        """프론트엔드 대시보드에 실시간 이벤트를 브로드캐스트하는 WebSocket 엔드포인트."""
        await manager.connect_client(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            manager.disconnect_client(websocket)

    return app


app = create_app()
