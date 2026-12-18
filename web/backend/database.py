"""SQLite 데이터베이스 초기화 및 missions / embers CRUD 계층.

docs/INTERFACE_SPEC.md 6.1절 DDL 규약(PRAGMA foreign_keys = ON, 인덱스 포함)을
준수하며, 스냅샷 파일 저장은 로컬 디렉터리(static/snapshots)에 위임하고 URL만 기록한다.
"""

from __future__ import annotations

import json
import logging
import math
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from config import DB_PATH, SNAPSHOTS_DIR, ensure_directories

logger = logging.getLogger("fire_digger.db")

SUSPECT_DEDUP_RADIUS_M = 0.5
SUSPECT_PROMOTE_RADIUS_M = 0.8
SQLITE_BUSY_TIMEOUT_MS = 5000

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS missions (
    id              TEXT PRIMARY KEY,
    status          TEXT NOT NULL CHECK (status IN ('RUNNING', 'COMPLETED', 'STOPPED', 'FAILED')),
    waypoints_json  TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    ended_at        TEXT
);

CREATE TABLE IF NOT EXISTS embers (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id          TEXT NOT NULL,
    stage               TEXT NOT NULL DEFAULT 'confirmed' CHECK (stage IN ('suspect', 'confirmed')),
    x                   REAL NOT NULL,
    y                   REAL NOT NULL,
    z                   REAL NOT NULL,
    max_temp_c          REAL NOT NULL,
    confidence          REAL NOT NULL DEFAULT 1.0,
    algorithm           TEXT NOT NULL DEFAULT 'opencv' CHECK (algorithm IN ('opencv', 'yolo')),
    rgb_url             TEXT NOT NULL DEFAULT '',
    thermal_url         TEXT NOT NULL DEFAULT '',
    before_rgb_url      TEXT,
    before_thermal_url  TEXT,
    detected_at         TEXT NOT NULL,
    suppression_status      TEXT,
    suppression_attempts    INTEGER,
    suppressed_rgb_url      TEXT,
    suppressed_thermal_url  TEXT,
    suppressed_temp_c       REAL,
    suppressed_at           TEXT,
    FOREIGN KEY (mission_id) REFERENCES missions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_embers_mission_id ON embers(mission_id);
CREATE INDEX IF NOT EXISTS idx_missions_created_at ON missions(created_at DESC);
"""


SUPPRESSION_COLUMNS = {
    "suppression_status": "TEXT",
    "suppression_attempts": "INTEGER",
    "suppressed_rgb_url": "TEXT",
    "suppressed_thermal_url": "TEXT",
    "suppressed_temp_c": "REAL",
    "suppressed_at": "TEXT",
}


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """외래키 제약 및 busy_timeout이 활성화된 SQLite 커넥션을 반환한다."""
    target = db_path or DB_PATH
    conn = sqlite3.connect(
        str(target),
        timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS};")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path | None = None) -> None:
    """DB 디렉터리 생성 후 WAL 활성화, 테이블·인덱스 초기화 및 stage 컬럼 마이그레이션을 수행한다."""
    target = db_path or DB_PATH
    ensure_directories(target)
    with get_connection(target) as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(SCHEMA_SQL)
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(embers)").fetchall()}
        if "stage" not in cols:
            conn.execute(
                "ALTER TABLE embers ADD COLUMN stage TEXT NOT NULL DEFAULT 'confirmed'"
            )
        for name, sql_type in SUPPRESSION_COLUMNS.items():
            if name not in cols:
                conn.execute(f"ALTER TABLE embers ADD COLUMN {name} {sql_type}")
        conn.commit()


def _row_to_mission(row: sqlite3.Row) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": row["id"],
        "status": row["status"],
        "waypoints": json.loads(row["waypoints_json"]),
        "created_at": row["created_at"],
        "ended_at": row["ended_at"],
    }
    if "ember_count" in row.keys():
        data["ember_count"] = int(row["ember_count"])
    return data


def _row_to_ember(row: sqlite3.Row) -> dict[str, Any]:
    keys = row.keys()
    return {
        "id": int(row["id"]),
        "mission_id": row["mission_id"],
        "stage": row["stage"] if "stage" in keys else "confirmed",
        "x": float(row["x"]),
        "y": float(row["y"]),
        "z": float(row["z"]),
        "max_temp_c": float(row["max_temp_c"]),
        "confidence": float(row["confidence"]),
        "algorithm": row["algorithm"],
        "rgb_url": row["rgb_url"],
        "thermal_url": row["thermal_url"],
        "before_rgb_url": row["before_rgb_url"],
        "before_thermal_url": row["before_thermal_url"],
        "detected_at": row["detected_at"],
        **{name: row[name] if name in keys else None for name in SUPPRESSION_COLUMNS},
    }


def create_mission(
    mission_id: str,
    waypoints: list[dict[str, Any]],
    created_at: str,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """신규 미션을 RUNNING 상태로 삽입한다."""
    waypoints_json = json.dumps(waypoints, ensure_ascii=False)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO missions (id, status, waypoints_json, created_at, ended_at)
            VALUES (?, 'RUNNING', ?, ?, NULL)
            """,
            (mission_id, waypoints_json, created_at),
        )
        conn.commit()
    return {
        "id": mission_id,
        "status": "RUNNING",
        "waypoints": waypoints,
        "created_at": created_at,
        "ended_at": None,
    }


def delete_mission(mission_id: str, db_path: Path | None = None) -> None:
    """전송 실패 롤백 시 미션 레코드를 삭제한다."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM missions WHERE id = ?", (mission_id,))
        conn.commit()


def reset_database(
    db_path: Path | None = None,
    snapshots_dir: Path | None = None,
) -> dict[str, int]:
    """모든 missions·embers 레코드와 로컬 스냅샷 이미지를 초기화하고 삭제 건수를 반환한다."""
    target_snap_dir = snapshots_dir or SNAPSHOTS_DIR
    with get_connection(db_path) as conn:
        embers_count = int(conn.execute("SELECT COUNT(*) FROM embers").fetchone()[0])
        missions_count = int(conn.execute("SELECT COUNT(*) FROM missions").fetchone()[0])
        conn.execute("DELETE FROM embers")
        conn.execute("DELETE FROM missions")
        has_seq = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'"
        ).fetchone()
        if has_seq:
            conn.execute("DELETE FROM sqlite_sequence WHERE name = 'embers'")
        conn.commit()

    deleted_snapshots = 0
    if target_snap_dir.is_dir():
        for snap in target_snap_dir.iterdir():
            if snap.is_file() and snap.suffix.lower() in (".jpg", ".jpeg", ".png"):
                try:
                    snap.unlink()
                    deleted_snapshots += 1
                except OSError as exc:
                    logger.warning("Failed to remove snapshot %s during DB reset: %s", snap, exc)

    logger.info(
        "Database reset completed: deleted_missions=%d deleted_embers=%d deleted_snapshots=%d",
        missions_count,
        embers_count,
        deleted_snapshots,
    )
    return {
        "deleted_missions": missions_count,
        "deleted_embers": embers_count,
        "deleted_snapshots": deleted_snapshots,
    }


def get_mission(mission_id: str, db_path: Path | None = None) -> Optional[dict[str, Any]]:
    """단일 미션을 조회한다."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, status, waypoints_json, created_at, ended_at FROM missions WHERE id = ?",
            (mission_id,),
        ).fetchone()
    return _row_to_mission(row) if row else None


def get_running_mission(db_path: Path | None = None) -> Optional[dict[str, Any]]:
    """현재 RUNNING 상태인 미션이 있으면 가장 최신 레코드를 반환한다."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, status, waypoints_json, created_at, ended_at
            FROM missions
            WHERE status = 'RUNNING'
            ORDER BY created_at DESC
            LIMIT 1
            """
        ).fetchone()
    return _row_to_mission(row) if row else None


def update_mission_ended(
    mission_id: str,
    status: str,
    ended_at: str,
    db_path: Path | None = None,
) -> bool:
    """종료된 미션의 status와 ended_at을 갱신한다."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE missions
            SET status = ?, ended_at = ?
            WHERE id = ? AND status = 'RUNNING'
            """,
            (status, ended_at, mission_id),
        )
        conn.commit()
        return cur.rowcount > 0


def list_missions(
    limit: int = 20,
    offset: int = 0,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """최신순(created_at DESC)으로 미션 목록과 각 미션의 확정 열원 수를 조회한다."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                m.id,
                m.status,
                m.waypoints_json,
                m.created_at,
                m.ended_at,
                COUNT(e.id) AS ember_count
            FROM missions m
            LEFT JOIN embers e ON e.mission_id = m.id
            GROUP BY m.id
            ORDER BY m.created_at DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
    return [_row_to_mission(r) for r in rows]


def list_embers_by_mission(
    mission_id: str,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """특정 미션에 속한 열원(확정·의심) 목록을 ID 오름차순으로 조회한다."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM embers
            WHERE mission_id = ?
            ORDER BY id ASC
            """,
            (mission_id,),
        ).fetchall()
    return [_row_to_ember(r) for r in rows]


def _find_nearby_ember(
    conn: sqlite3.Connection,
    mission_id: str,
    x: float,
    y: float,
    radius_m: float,
    *,
    stage_filter: str | None = None,
) -> Optional[sqlite3.Row]:
    if stage_filter is not None:
        rows = conn.execute(
            """
            SELECT *
            FROM embers
            WHERE mission_id = ? AND stage = ?
            ORDER BY id ASC
            """,
            (mission_id, stage_filter),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT *
            FROM embers
            WHERE mission_id = ?
            ORDER BY id ASC
            """,
            (mission_id,),
        ).fetchall()

    best_row: Optional[sqlite3.Row] = None
    best_dist = radius_m
    for row in rows:
        dist = math.hypot(float(row["x"]) - x, float(row["y"]) - y)
        if dist <= best_dist:
            best_dist = dist
            best_row = row
    return best_row


def _snapshot_filename_from_url(url: str) -> str:
    """스냅샷 URL(캐시 버스터 쿼리 포함 가능)에서 로컬 파일명만 추출한다."""
    return Path(urlparse(url).path).name


def _write_snapshot_safe(
    path: Path,
    data: bytes,
    created_files: list[Path],
    overwritten_backups: dict[Path, bytes],
) -> None:
    """스냅샷을 원자적으로 기록하며, 롤백 시 원본 복원/신규 삭제가 가능하도록 추적한다."""
    if path.exists():
        if path not in overwritten_backups and path not in created_files:
            overwritten_backups[path] = path.read_bytes()
    else:
        if path not in created_files:
            created_files.append(path)

    tmp_path = path.with_name(f"{path.name}.tmp.{secrets.token_hex(4)}")
    try:
        tmp_path.write_bytes(data)
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def create_ember_with_snapshots(
    *,
    mission_id: str,
    x: float,
    y: float,
    z: float,
    max_temp_c: float,
    confidence: float,
    algorithm: str,
    detected_at: str,
    stage: str = "confirmed",
    rgb_bytes: bytes | None = None,
    thermal_bytes: bytes | None = None,
    before_rgb_bytes: bytes | None = None,
    before_thermal_bytes: bytes | None = None,
    db_path: Path | None = None,
    snapshots_dir: Path | None = None,
    return_meta: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], bool]:
    """embers 행을 삽입(또는 근접 suspect를 confirmed로 승격)하고 JPEG 스냅샷을 저장한다.

    return_meta=True이면 (ember_dict, should_broadcast) 튜플을 반환한다.
    """
    norm_stage = stage if stage in ("suspect", "confirmed") else "confirmed"
    target_snap_dir = snapshots_dir or SNAPSHOTS_DIR
    target_snap_dir.mkdir(parents=True, exist_ok=True)
    created_files: list[Path] = []
    overwritten_backups: dict[Path, bytes] = {}

    def _finish(record: dict[str, Any], should_broadcast: bool):
        return (record, should_broadcast) if return_meta else record

    conn = get_connection(db_path)
    try:
        # 1) suspect 중복 저장 방지:
        #    - 이미 승격 반경(0.8m) 내에 confirmed가 있으면 지연 도착한 suspect로 간주해 고아 생성을 막고 재사용(WS 재송신 안 함)
        #    - 반경 0.5m 이내 기존 suspect가 있으면 스냅샷/온도/신뢰도만 보강
        if norm_stage == "suspect":
            existing_confirmed = _find_nearby_ember(
                conn, mission_id, x, y, SUSPECT_PROMOTE_RADIUS_M, stage_filter="confirmed"
            )
            if existing_confirmed is not None:
                return _finish(_row_to_ember(existing_confirmed), False)

            existing = _find_nearby_ember(
                conn, mission_id, x, y, SUSPECT_DEDUP_RADIUS_M, stage_filter="suspect"
            )
            if existing is not None:
                ember_id = int(existing["id"])
                old_rgb_url = existing["rgb_url"] or ""
                old_thermal_url = existing["thermal_url"] or ""
                rgb_url = old_rgb_url
                thermal_url = old_thermal_url
                if not rgb_url and rgb_bytes:
                    rgb_name = f"{mission_id}_{ember_id}_rgb.jpg"
                    rgb_path = target_snap_dir / rgb_name
                    _write_snapshot_safe(rgb_path, rgb_bytes, created_files, overwritten_backups)
                    rgb_url = f"/static/snapshots/{rgb_name}"
                if not thermal_url and thermal_bytes:
                    thermal_name = f"{mission_id}_{ember_id}_thermal.jpg"
                    thermal_path = target_snap_dir / thermal_name
                    _write_snapshot_safe(thermal_path, thermal_bytes, created_files, overwritten_backups)
                    thermal_url = f"/static/snapshots/{thermal_name}"
                old_temp = float(existing["max_temp_c"])
                old_conf = float(existing["confidence"])
                new_temp = max(old_temp, float(max_temp_c))
                new_conf = max(old_conf, float(confidence))
                changed = (
                    rgb_url != old_rgb_url
                    or thermal_url != old_thermal_url
                    or new_temp > old_temp
                    or new_conf > old_conf
                )
                if not changed:
                    return _finish(_row_to_ember(existing), False)
                conn.execute(
                    """
                    UPDATE embers
                    SET max_temp_c = ?, confidence = ?, rgb_url = ?, thermal_url = ?
                    WHERE id = ?
                    """,
                    (new_temp, new_conf, rgb_url, thermal_url, ember_id),
                )
                conn.commit()
                updated = conn.execute(
                    """
                    SELECT *
                    FROM embers WHERE id = ?
                    """,
                    (ember_id,),
                ).fetchone()
                return _finish(_row_to_ember(updated), True)

        # 2) confirmed 승격(Upsert): 반경 0.8m 이내 기존 suspect가 있으면 동일 ID로 승격
        promote_row: Optional[sqlite3.Row] = None
        if norm_stage == "confirmed":
            promote_row = _find_nearby_ember(
                conn, mission_id, x, y, SUSPECT_PROMOTE_RADIUS_M, stage_filter="suspect"
            )

        is_promotion = promote_row is not None
        if promote_row is not None:
            ember_id = int(promote_row["id"])
            before_rgb_url: Optional[str] = promote_row["before_rgb_url"]
            before_thermal_url: Optional[str] = promote_row["before_thermal_url"]
            # 기존 suspect 시점 스냅샷을 굴착 전(before) 이미지로 자동 보존 (명시적 before_*가 없을 때)
            if before_rgb_bytes is None and not before_rgb_url and promote_row["rgb_url"]:
                prev_rgb_path = target_snap_dir / _snapshot_filename_from_url(promote_row["rgb_url"])
                if prev_rgb_path.is_file():
                    before_rgb_bytes = prev_rgb_path.read_bytes()
            if before_thermal_bytes is None and not before_thermal_url and promote_row["thermal_url"]:
                prev_th_path = target_snap_dir / _snapshot_filename_from_url(promote_row["thermal_url"])
                if prev_th_path.is_file():
                    before_thermal_bytes = prev_th_path.read_bytes()
        else:
            cur = conn.execute(
                """
                INSERT INTO embers (
                    mission_id, stage, x, y, z, max_temp_c, confidence, algorithm,
                    rgb_url, thermal_url, before_rgb_url, before_thermal_url, detected_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', '', NULL, NULL, ?)
                """,
                (mission_id, norm_stage, x, y, z, max_temp_c, confidence, algorithm, detected_at),
            )
            ember_id = int(cur.lastrowid)
            before_rgb_url = None
            before_thermal_url = None

        cache_buster = f"?v={int(time.time() * 1000)}" if is_promotion else ""
        rgb_url = ""
        thermal_url = ""
        if rgb_bytes is not None:
            rgb_name = f"{mission_id}_{ember_id}_rgb.jpg"
            rgb_path = target_snap_dir / rgb_name
            _write_snapshot_safe(rgb_path, rgb_bytes, created_files, overwritten_backups)
            rgb_url = f"/static/snapshots/{rgb_name}{cache_buster}"

        if thermal_bytes is not None:
            thermal_name = f"{mission_id}_{ember_id}_thermal.jpg"
            thermal_path = target_snap_dir / thermal_name
            _write_snapshot_safe(thermal_path, thermal_bytes, created_files, overwritten_backups)
            thermal_url = f"/static/snapshots/{thermal_name}{cache_buster}"

        if before_rgb_bytes is not None:
            before_rgb_name = f"{mission_id}_{ember_id}_before_rgb.jpg"
            before_rgb_path = target_snap_dir / before_rgb_name
            _write_snapshot_safe(before_rgb_path, before_rgb_bytes, created_files, overwritten_backups)
            before_rgb_url = f"/static/snapshots/{before_rgb_name}"

        if before_thermal_bytes is not None:
            before_thermal_name = f"{mission_id}_{ember_id}_before_thermal.jpg"
            before_thermal_path = target_snap_dir / before_thermal_name
            _write_snapshot_safe(before_thermal_path, before_thermal_bytes, created_files, overwritten_backups)
            before_thermal_url = f"/static/snapshots/{before_thermal_name}"

        conn.execute(
            """
            UPDATE embers
            SET stage = ?, x = ?, y = ?, z = ?, max_temp_c = ?, confidence = ?, algorithm = ?,
                rgb_url = ?, thermal_url = ?, before_rgb_url = ?, before_thermal_url = ?, detected_at = ?
            WHERE id = ?
            """,
            (
                norm_stage, x, y, z, max_temp_c, confidence, algorithm,
                rgb_url, thermal_url, before_rgb_url, before_thermal_url, detected_at,
                ember_id,
            ),
        )
        conn.commit()

        record = {
            "id": ember_id,
            "mission_id": mission_id,
            "stage": norm_stage,
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "max_temp_c": float(max_temp_c),
            "confidence": float(confidence),
            "algorithm": algorithm,
            "rgb_url": rgb_url,
            "thermal_url": thermal_url,
            "before_rgb_url": before_rgb_url,
            "before_thermal_url": before_thermal_url,
            "detected_at": detected_at,
        }
        saved = conn.execute("SELECT * FROM embers WHERE id = ?", (ember_id,)).fetchone()
        record.update({name: saved[name] for name in SUPPRESSION_COLUMNS})
        return _finish(record, True)
    except Exception as exc:
        logger.exception(
            "Rolling back ember DB/snapshot transaction (mission=%s, stage=%s, created=%d, backups=%d): %s",
            mission_id,
            norm_stage,
            len(created_files),
            len(overwritten_backups),
            exc,
        )
        conn.rollback()
        for path in created_files:
            path.unlink(missing_ok=True)
        for path, orig_bytes in overwritten_backups.items():
            try:
                path.write_bytes(orig_bytes)
            except OSError as restore_exc:
                logger.error("Failed to restore snapshot backup %s: %s", path, restore_exc)
        raise
    finally:
        conn.close()


def record_suppression(
    *,
    mission_id: str,
    x: float,
    y: float,
    status: str,
    attempts: int,
    updated_at: str,
    max_temp_c: float | None = None,
    rgb_bytes: bytes | None = None,
    thermal_bytes: bytes | None = None,
    db_path: Path | None = None,
    snapshots_dir: Path | None = None,
) -> Optional[dict[str, Any]]:
    """가장 가까운 확정 열원에 진압 결과와 스냅샷을 기록한다. 대상이 없으면 None."""
    target_snap_dir = snapshots_dir or SNAPSHOTS_DIR
    target_snap_dir.mkdir(parents=True, exist_ok=True)
    created_files: list[Path] = []
    backups: dict[Path, bytes] = {}
    conn = get_connection(db_path)
    try:
        row = _find_nearby_ember(conn, mission_id, x, y, SUSPECT_PROMOTE_RADIUS_M, stage_filter="confirmed")
        if row is None:
            return None
        ember_id = int(row["id"])
        urls = {}
        for kind, data in (("rgb", rgb_bytes), ("thermal", thermal_bytes)):
            if data is None:
                urls[kind] = None
                continue
            name = f"{mission_id}_{ember_id}_suppressed_{kind}.jpg"
            _write_snapshot_safe(target_snap_dir / name, data, created_files, backups)
            urls[kind] = f"/static/snapshots/{name}?v={int(time.time() * 1000)}"
        conn.execute(
            """
            UPDATE embers
            SET suppression_status = ?, suppression_attempts = ?, suppressed_rgb_url = ?,
                suppressed_thermal_url = ?, suppressed_temp_c = ?, suppressed_at = ?
            WHERE id = ?
            """,
            (status, attempts, urls["rgb"], urls["thermal"], max_temp_c, updated_at, ember_id),
        )
        conn.commit()
        return _row_to_ember(conn.execute("SELECT * FROM embers WHERE id = ?", (ember_id,)).fetchone())
    except Exception:
        conn.rollback()
        for path in created_files:
            path.unlink(missing_ok=True)
        for path, original in backups.items():
            path.write_bytes(original)
        raise
    finally:
        conn.close()
