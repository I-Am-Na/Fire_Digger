"""진압 결과 DB 기록·마이그레이션 시험.
연동: database.record_suppression, init_db.
"""
import sqlite3

import database


def test_record_suppression_and_migration(tmp_path):
    db = tmp_path / "t.db"
    old = sqlite3.connect(db)          # 진압 컬럼이 없던 DB
    old.execute("CREATE TABLE embers (id INTEGER PRIMARY KEY AUTOINCREMENT, mission_id TEXT NOT NULL,"
                " stage TEXT NOT NULL DEFAULT 'confirmed', x REAL, y REAL, z REAL, max_temp_c REAL,"
                " confidence REAL, algorithm TEXT, rgb_url TEXT, thermal_url TEXT, before_rgb_url TEXT,"
                " before_thermal_url TEXT, detected_at TEXT)")
    old.commit()
    old.close()
    database.init_db(db)
    database.create_mission("m", [], "2026-01-01T00:00:00Z", db_path=db)
    ember = database.create_ember_with_snapshots(
        mission_id="m", x=1.0, y=2.0, z=0.0, max_temp_c=300, confidence=1, algorithm="opencv",
        detected_at="2026-01-01T00:00:00Z", db_path=db, snapshots_dir=tmp_path)
    assert ember["suppression_status"] is None

    args = dict(mission_id="m", status="SUPPRESSED", attempts=1, updated_at="2026-01-01T00:01:00Z",
                db_path=db, snapshots_dir=tmp_path)
    saved = database.record_suppression(x=1.1, y=2.0, rgb_bytes=b"jpg", max_temp_c=25.0, **args)
    assert saved["id"] == ember["id"] and saved["suppression_status"] == "SUPPRESSED"
    assert (tmp_path / f"m_{ember['id']}_suppressed_rgb.jpg").read_bytes() == b"jpg"
    assert database.list_embers_by_mission("m", db_path=db)[0]["suppressed_temp_c"] == 25.0
    assert database.record_suppression(x=9.0, y=9.0, **args) is None
