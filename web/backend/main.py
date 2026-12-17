"""Fire_Digger FastAPI 관제 백엔드 엔트리포인트 (REST 1·2차 + WebSocket 2종).
역할: SQLite DB·로컬 스냅샷·탑뷰 맵·경로 계획(TSP/ㄹ자/기탐색 제외)·알고리즘 전환을 제공한다.
연동: /ws/ros(api_bridge_node), /ws/client(React), /api/*, docs/INTERFACE_SPEC.md.
"""

from __future__ import annotations

import io
import json
import logging
import math
import secrets
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from PIL import Image, UnidentifiedImageError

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
    MAPS_DIR,
    SNAPSHOTS_DIR,
    STATIC_DIR,
    ensure_directories,
    load_map_meta,
    utc_now_iso,
)
from map_assets import ensure_placeholder_map
from path_planner import generate_boustrophedon_coverage, optimize_tsp
from schemas import (
    CoverageGenerateRequest,
    DatabaseResetResponse,
    EmberListResponse,
    EmberResponse,
    EmberStage,
    SuppressionStatus,
    MapMeta,
    MissionCreateRequest,
    MissionListResponse,
    MissionResponse,
    MissionStopResponse,
    PathPlanResponse,
    SystemStatusResponse,
    TspOptimizeRequest,
    VisionAlgorithm,
    VisionAlgorithmPendingResponse,
    VisionAlgorithmRequest,
    VisitedPointsResponse,
)
from ws_manager import ConnectionManager

def _configure_logging() -> None:
    """fire_digger.* 로거가 uvicorn 환경에서도 타임스탬프·레벨과 함께 INFO 이상을 출력하도록 설정한다."""
    pkg_logger = logging.getLogger("fire_digger")
    if not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        pkg_logger.addHandler(handler)
    if pkg_logger.level == logging.NOTSET:
        pkg_logger.setLevel(logging.INFO)
    pkg_logger.propagate = False


_configure_logging()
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
    maps_dir: Path | None = None,
    heartbeat_timeout_sec: float = HEARTBEAT_TIMEOUT_SEC,
    heartbeat_check_interval_sec: float = HEARTBEAT_CHECK_INTERVAL_SEC,
) -> FastAPI:
    """설정 가능한 FastAPI 앱 인스턴스를 생성한다 (운영·테스트 공용)."""
    target_db = db_path or DB_PATH
    target_snapshots = snapshots_dir or SNAPSHOTS_DIR
    target_maps = maps_dir or MAPS_DIR
    target_map_image = target_maps / "topview_map.png"
    target_map_meta = target_maps / "map_meta.json"
    ensure_directories(target_db)
    target_snapshots.mkdir(parents=True, exist_ok=True)
    target_maps.mkdir(parents=True, exist_ok=True)
    ensure_placeholder_map(image_path=target_map_image, meta_path=target_map_meta)

    manager = ConnectionManager(
        heartbeat_timeout_sec=heartbeat_timeout_sec,
        heartbeat_check_interval_sec=heartbeat_check_interval_sec,
        db_path=target_db,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        database.init_db(target_db)
        ensure_placeholder_map(image_path=target_map_image, meta_path=target_map_meta)
        manager.sync_from_db()
        manager.start_heartbeat_monitor()
        try:
            yield
        finally:
            await manager.stop_heartbeat_monitor()

    app = FastAPI(
        title="Fire_Digger Backend API",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.state.manager = manager
    app.state.db_path = target_db
    app.state.snapshots_dir = target_snapshots
    app.state.maps_dir = target_maps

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
    app.mount(
        "/static/maps",
        StaticFiles(directory=str(target_maps)),
        name="maps",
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
        return load_map_meta(target_map_meta)

    @app.post("/api/map", response_model=MapMeta, status_code=status.HTTP_200_OK)
    async def upload_map(
        image_file: UploadFile = File(...),
        width_px: int = Form(...),
        height_px: int = Form(...),
        resolution: float = Form(...),
        origin_x: float = Form(...),
        origin_y: float = Form(...),
    ) -> dict:
        """Isaac Sim 등에서 생성한 새 탑뷰 맵 PNG·메타를 저장하고 /ws/client로 map_updated를 푸시한다."""
        if width_px <= 0 or height_px <= 0:
            raise HTTPException(status_code=422, detail="width_px and height_px must be positive")
        if not (math.isfinite(resolution) and resolution > 0.0):
            raise HTTPException(status_code=422, detail="resolution must be a positive finite number")
        if not (math.isfinite(origin_x) and math.isfinite(origin_y)):
            raise HTTPException(status_code=422, detail="origin_x and origin_y must be finite numbers")

        img_bytes = await image_file.read()
        if not img_bytes:
            raise HTTPException(status_code=400, detail="image_file must not be empty")

        try:
            with Image.open(io.BytesIO(img_bytes)) as img:
                img.load()
                if img.format != "PNG":
                    raise HTTPException(status_code=422, detail=f"image_file must be a valid PNG (got {img.format})")
                actual_w, actual_h = img.size
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid PNG image: {exc}") from exc

        if actual_w != width_px or actual_h != height_px:
            raise HTTPException(
                status_code=422,
                detail=f"PNG dimensions ({actual_w}x{actual_h}) do not match width_px/height_px ({width_px}x{height_px})",
            )

        version_ts = int(time.time() * 1000)
        versioned_name = f"topview_map_{version_ts}_{secrets.token_hex(2)}.png"
        versioned_path = target_maps / versioned_name
        meta = {
            "image_url": f"/static/maps/{versioned_name}",
            "width_px": int(width_px),
            "height_px": int(height_px),
            "resolution": float(resolution),
            "origin_x": float(origin_x),
            "origin_y": float(origin_y),
        }
        target_maps.mkdir(parents=True, exist_ok=True)
        # 버전별 이미지 파일을 먼저 안전하게 기록한 뒤, 마지막에 map_meta.json만 원자적으로 교체
        tmp_img = versioned_path.with_suffix(".png.tmp")
        tmp_img.write_bytes(img_bytes)
        tmp_img.replace(versioned_path)

        tmp_meta = target_map_meta.with_suffix(".json.tmp")
        tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_meta.replace(target_map_meta)

        await manager.broadcast_clients("map_updated", meta)
        logger.info(
            "Top-view map updated: %s (%dx%d, res=%.4fm/px, origin=(%.2f, %.2f))",
            versioned_name,
            width_px,
            height_px,
            resolution,
            origin_x,
            origin_y,
        )
        return meta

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
        manager._restored_from_db = False
        logger.info("Mission created and dispatched: id=%s waypoints=%d", mission_id, len(waypoints_dicts))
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

        logger.info("Mission stop dispatched: id=%s", mission_id)
        return {"mission_id": mission_id, "requested": True}

    @app.get("/api/missions", response_model=MissionListResponse)
    async def get_missions(
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict:
        """최신순(created_at DESC) 미션 목록과 열원 탐지 개수를 반환한다."""
        missions = database.list_missions(limit=limit, offset=offset, db_path=target_db)
        return {"missions": missions}

    @app.delete("/api/missions", response_model=DatabaseResetResponse)
    async def reset_missions_db() -> dict:
        """진행 중 미션이 없을 때 DB(missions·embers)와 로컬 스냅샷 이미지를 전체 초기화한다."""
        running = database.get_running_mission(target_db)
        if running is not None or manager.active_mission_id is not None:
            active_id = running["id"] if running is not None else manager.active_mission_id
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Cannot reset DB while mission '{active_id}' is RUNNING",
            )
        summary = database.reset_database(db_path=target_db, snapshots_dir=target_snapshots)
        await manager.broadcast_clients("db_reset", summary)
        logger.info("DB reset requested via DELETE /api/missions: %s", summary)
        return summary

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
        stage: EmberStage = Form("confirmed"),
        confidence: float = Form(1.0),
        algorithm: VisionAlgorithm = Form("opencv"),
        detected_at: Optional[str] = Form(None),
        rgb_file: Optional[UploadFile] = File(None),
        thermal_file: Optional[UploadFile] = File(None),
        before_rgb_file: Optional[UploadFile] = File(None),
        before_thermal_file: Optional[UploadFile] = File(None),
    ) -> dict:
        """열원(confirmed/suspect) 좌표·온도·스냅샷을 저장하고 /ws/client에 푸시한다."""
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

        if stage == "confirmed" and (rgb_file is None or thermal_file is None):
            raise HTTPException(
                status_code=422,
                detail="rgb_file and thermal_file are required when stage is 'confirmed'",
            )

        mission = database.get_mission(mission_id, db_path=target_db)
        if mission is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Mission '{mission_id}' not found",
            )

        rgb_bytes = await rgb_file.read() if rgb_file is not None else None
        thermal_bytes = await thermal_file.read() if thermal_file is not None else None
        before_rgb_bytes = await before_rgb_file.read() if before_rgb_file is not None else None
        before_thermal_bytes = (
            await before_thermal_file.read() if before_thermal_file is not None else None
        )

        ember, should_broadcast = database.create_ember_with_snapshots(
            mission_id=mission_id,
            stage=stage,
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
            return_meta=True,
        )

        if should_broadcast:
            ws_event = "ember_confirmed" if ember.get("stage", "confirmed") == "confirmed" else "ember_recorded"
            await manager.broadcast_clients(ws_event, ember)
            logger.info(
                "Ember saved & broadcast (%s): id=%s mission=%s stage=%s pos=(%.2f, %.2f, %.2f) temp=%.1fC",
                ws_event,
                ember["id"],
                mission_id,
                ember.get("stage"),
                ember["x"],
                ember["y"],
                ember["z"],
                ember["max_temp_c"],
            )
        else:
            logger.info(
                "Ember deduplicated (skip WS broadcast): req_stage=%s existing_id=%s existing_stage=%s mission=%s",
                stage,
                ember["id"],
                ember.get("stage"),
                mission_id,
            )
        return ember

    @app.post("/api/embers/suppression", response_model=EmberResponse)
    async def upload_suppression(
        mission_id: str = Form(...),
        x: float = Form(...),
        y: float = Form(...),
        z: float = Form(...),
        status_: SuppressionStatus = Form(..., alias="status"),
        attempts: int = Form(...),
        max_temp_c: Optional[float] = Form(None),
        updated_at: Optional[str] = Form(None),
        rgb_file: Optional[UploadFile] = File(None),
        thermal_file: Optional[UploadFile] = File(None),
    ) -> dict:
        """확정 열원의 진압 결과·스냅샷을 저장하고 /ws/client에 ember_suppression을 푸시한다."""
        if not all(math.isfinite(v) for v in (x, y, z)) or (max_temp_c is not None and not math.isfinite(max_temp_c)):
            raise HTTPException(status_code=422, detail="Numeric fields must be finite")
        ember = database.record_suppression(
            mission_id=mission_id,
            x=x,
            y=y,
            status=status_,
            attempts=attempts,
            max_temp_c=max_temp_c,
            updated_at=updated_at or utc_now_iso(),
            rgb_bytes=await rgb_file.read() if rgb_file is not None else None,
            thermal_bytes=await thermal_file.read() if thermal_file is not None else None,
            db_path=target_db,
            snapshots_dir=target_snapshots,
        )
        if ember is None:
            raise HTTPException(status_code=404, detail="No confirmed ember near the given position")
        await manager.broadcast_clients("ember_suppression", ember)
        logger.info("Suppression %s: ember id=%s mission=%s attempts=%d",
                    status_, ember["id"], mission_id, attempts)
        return ember

    # ------------------------------------------------------------------
    # Phase 2 REST API (Path Planning, Visited Mask, Vision Algorithm)
    # ------------------------------------------------------------------

    @app.post("/api/path/optimize-tsp", response_model=PathPlanResponse)
    async def optimize_tsp_path(body: TspOptimizeRequest) -> dict:
        """다중 지점 TSP 최단 순회 경로를 계산한다."""
        if not body.points:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="points must not be empty",
            )
        waypoints, total_dist = optimize_tsp(
            start=(float(body.start.x), float(body.start.y)),
            points=[(float(p.x), float(p.y)) for p in body.points],
            return_to_start=bool(body.return_to_start),
        )
        return {"waypoints": waypoints, "total_distance_m": total_dist}

    @app.post("/api/path/generate-coverage", response_model=PathPlanResponse)
    async def generate_coverage_path(body: CoverageGenerateRequest) -> dict:
        """사각형 영역에 대한 ㄹ자(Boustrophedon) 커버리지 경로를 생성한다 (기탐색 제외 옵션 지원)."""
        visited = (
            [(p["x"], p["y"]) for p in manager.visited_points]
            if body.exclude_visited
            else None
        )
        start_pt = (float(body.start.x), float(body.start.y)) if body.start is not None else None
        try:
            waypoints, total_dist = generate_boustrophedon_coverage(
                min_x=float(body.min_x),
                min_y=float(body.min_y),
                max_x=float(body.max_x),
                max_y=float(body.max_y),
                lane_spacing_m=float(body.lane_spacing_m),
                start=start_pt,
                visited_points=visited,
                visited_radius_m=float(body.visited_radius_m) if body.visited_radius_m is not None else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"waypoints": waypoints, "total_distance_m": total_dist}

    @app.get("/api/path/visited", response_model=VisitedPointsResponse)
    async def get_visited_points() -> dict:
        """주행 중 누적된 기탐색 좌표 목록을 반환한다."""
        return {"points": manager.visited_points}

    @app.delete("/api/path/visited", response_model=VisitedPointsResponse)
    async def clear_visited_points() -> dict:
        """누적된 기탐색 좌표를 초기화하고 /ws/client에 알린다."""
        manager.clear_visited_points()
        await manager.broadcast_clients("visited_cleared", {"cleared": True})
        return {"points": []}

    @app.post(
        "/api/vision/algorithm",
        response_model=VisionAlgorithmPendingResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def set_vision_algorithm(body: VisionAlgorithmRequest) -> dict:
        """PC B 탐지 알고리즘(opencv|yolo) 런타임 전환 명령을 /ws/ros로 전달한다."""
        if not manager.ros_connected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ROS bridge (/ws/ros) is not connected",
            )
        sent = await manager.send_to_ros("set_algorithm", {"algorithm": body.algorithm})
        if not sent:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Failed to dispatch set_algorithm to ROS bridge",
            )
        manager.algorithm_ready = False
        logger.info("Vision algorithm switch dispatched: algorithm=%s", body.algorithm)
        return {"algorithm": body.algorithm, "status": "PENDING"}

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
        except Exception as exc:
            logger.warning("Error on /ws/client: %s", exc)
        finally:
            manager.disconnect_client(websocket)

    return app


app = create_app()
