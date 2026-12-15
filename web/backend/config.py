"""Fire_Digger Backend 전역 경로, 상수, 시간 포맷 및 맵 메타 로더.

docs/INTERFACE_SPEC.md의 DB(web/backend/data/fire_digger.db), 로컬 정적 디렉터리
(static/snapshots, static/maps), Heartbeat 타임아웃(6초) 규약을 중앙 관리한다.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = Path(os.getenv("FIRE_DIGGER_DB_PATH", str(DATA_DIR / "fire_digger.db")))

STATIC_DIR = BASE_DIR / "static"
SNAPSHOTS_DIR = STATIC_DIR / "snapshots"
MAPS_DIR = STATIC_DIR / "maps"
MAP_IMAGE_PATH = MAPS_DIR / "topview_map.png"
MAP_META_PATH = MAPS_DIR / "map_meta.json"

HEARTBEAT_TIMEOUT_SEC = float(os.getenv("ROS_HEARTBEAT_TIMEOUT_SEC", "6.0"))
HEARTBEAT_CHECK_INTERVAL_SEC = float(os.getenv("ROS_HEARTBEAT_CHECK_INTERVAL_SEC", "1.0"))

DEFAULT_MAP_META: dict[str, Any] = {
    "image_url": "/static/maps/topview_map.png",
    "width_px": 1000,
    "height_px": 1000,
    "resolution": 0.05,
    "origin_x": -25.0,
    "origin_y": -25.0,
}


def utc_now_iso() -> str:
    """UTC 기준 ISO 8601 밀리초 타임스탬프 문자열을 반환한다."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def ensure_directories(db_path: Path | None = None) -> None:
    """DB 및 정적 파일 저장소 디렉터리를 자동 생성한다."""
    target_db = db_path or DB_PATH
    target_db.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    MAPS_DIR.mkdir(parents=True, exist_ok=True)


def load_map_meta(meta_path: Path = MAP_META_PATH) -> dict[str, Any]:
    """map_meta.json이 존재하면 로드하고, 없으면 기본 메타를 반환한다."""
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "image_url": str(data.get("image_url", DEFAULT_MAP_META["image_url"])),
            "width_px": int(data.get("width_px", DEFAULT_MAP_META["width_px"])),
            "height_px": int(data.get("height_px", DEFAULT_MAP_META["height_px"])),
            "resolution": float(data.get("resolution", DEFAULT_MAP_META["resolution"])),
            "origin_x": float(data.get("origin_x", DEFAULT_MAP_META["origin_x"])),
            "origin_y": float(data.get("origin_y", DEFAULT_MAP_META["origin_y"])),
        }
    return dict(DEFAULT_MAP_META)
