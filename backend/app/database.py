"""
WatchNet — Database layer.
SQLite via Python's built-in sqlite3. No ORM dependency.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

# DB file lives in the project data/ directory
_DB_PATH: Path | None = None


def init_db(db_path: Path) -> None:
    """Create tables if they don't exist yet."""
    global _DB_PATH
    _DB_PATH = db_path
    with _get_conn() as conn:
        conn.executescript("""
        PRAGMA journal_mode=WAL;

        CREATE TABLE IF NOT EXISTS users (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT    NOT NULL,
            email       TEXT    UNIQUE NOT NULL,
            password_hash TEXT  NOT NULL,
            role        TEXT    NOT NULL DEFAULT 'viewer',   -- admin | operator | viewer
            mobile_number TEXT  NOT NULL DEFAULT '',         -- registered mobile number for CRITICAL SMS alerts
            created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS cameras (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT    NOT NULL,
            location    TEXT    NOT NULL DEFAULT '',
            source_type TEXT    NOT NULL DEFAULT 'upload',   -- upload | webcam | rtsp
            source_url  TEXT    NOT NULL DEFAULT '',
            restricted_zone TEXT NOT NULL DEFAULT '',        -- JSON array of normalized polygon points [[x,y],...]
            rotation    INTEGER NOT NULL DEFAULT 0,          -- 0 | 90 | 180 | 270 degrees clockwise
            is_operational INTEGER NOT NULL DEFAULT 1,       -- 1 = operational channel, 0 = test fixture
            active      INTEGER NOT NULL DEFAULT 1,
            created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS videos (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            camera_id   INTEGER REFERENCES cameras(id),
            filename    TEXT    NOT NULL,
            filepath    TEXT    NOT NULL,
            duration_sec REAL   NOT NULL DEFAULT 0,
            frame_count  INTEGER NOT NULL DEFAULT 0,
            status      TEXT    NOT NULL DEFAULT 'pending',  -- pending | processing | done | error
            test_mode   TEXT    NOT NULL DEFAULT 'all',      -- all | fall_detected | zone_intrusion | fire
            uploaded_by INTEGER REFERENCES users(id),
            uploaded_at TEXT    NOT NULL DEFAULT (datetime('now')),
            processed_at TEXT
        );

        CREATE TABLE IF NOT EXISTS incidents (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id        INTEGER REFERENCES videos(id),
            camera_name     TEXT    NOT NULL DEFAULT '',
            source          TEXT    NOT NULL DEFAULT 'upload',  -- upload | live
            threat_type     TEXT    NOT NULL,               -- fire | smoke | violence | weapon | person | vehicle
            severity        TEXT    NOT NULL DEFAULT 'medium', -- low | medium | high | critical
            confidence      REAL    NOT NULL DEFAULT 0.0,
            frame_number    INTEGER NOT NULL DEFAULT 0,
            timestamp_sec   REAL    NOT NULL DEFAULT 0.0,
            evidence_path   TEXT    NOT NULL DEFAULT '',    -- relative path to saved frame
            raw_evidence_path TEXT  NOT NULL DEFAULT '',    -- relative path to unannotated raw frame
            thumbnail_path  TEXT    NOT NULL DEFAULT '',
            video_path      TEXT    NOT NULL DEFAULT '',    -- relative path to recorded video clip
            video_duration_sec REAL NOT NULL DEFAULT 0.0,
            video_status    TEXT    NOT NULL DEFAULT 'none', -- none | recording | ready | failed
            zone_info       TEXT    NOT NULL DEFAULT '',    -- JSON string of restricted zone polygon if applicable
            bbox_x1         REAL,
            bbox_y1         REAL,
            bbox_x2         REAL,
            bbox_y2         REAL,
            acknowledged    INTEGER NOT NULL DEFAULT 0,
            notes           TEXT    NOT NULL DEFAULT '',
            is_operational  INTEGER NOT NULL DEFAULT 1,     -- 1 = valid operational incident, 0 = legacy/test/excluded
            provenance      TEXT    NOT NULL DEFAULT 'operational', -- operational | legacy_upload | legacy_unsupported | test_fixture | false_positive
            created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS audit_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER REFERENCES users(id),
            action      TEXT    NOT NULL,
            detail      TEXT    NOT NULL DEFAULT '',
            ip          TEXT    NOT NULL DEFAULT '',
            created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS sms_notifications (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            incident_id      INTEGER REFERENCES incidents(id),
            user_id          INTEGER REFERENCES users(id),
            camera_name      TEXT    NOT NULL DEFAULT '',
            threat_type      TEXT    NOT NULL DEFAULT '',
            severity         TEXT    NOT NULL DEFAULT '',
            mobile_number    TEXT    NOT NULL DEFAULT '',
            gateway          TEXT    NOT NULL DEFAULT '',
            status           TEXT    NOT NULL DEFAULT 'skipped', -- sent | failed | skipped | unconfigured | suppressed_duplicate
            gateway_response TEXT    NOT NULL DEFAULT '',
            message_body     TEXT    NOT NULL DEFAULT '',
            created_at       TEXT    NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS critical_alert_state (
            camera_name      TEXT    NOT NULL,
            threat_type      TEXT    NOT NULL,
            active           INTEGER NOT NULL DEFAULT 0,
            first_incident_id INTEGER,
            last_incident_id INTEGER,
            started_at       REAL    NOT NULL DEFAULT 0.0,
            last_seen_at     REAL    NOT NULL DEFAULT 0.0,
            resolved_at      REAL,
            resolution_reason TEXT   NOT NULL DEFAULT '',
            PRIMARY KEY (camera_name, threat_type)
        );
        """)

        # Migration check for existing users table
        u_cols = [r[1] for r in conn.execute("PRAGMA table_info(users)").fetchall()]
        if "mobile_number" not in u_cols:
            conn.execute("ALTER TABLE users ADD COLUMN mobile_number TEXT NOT NULL DEFAULT ''")

        # Migration check for existing cameras table
        cols = [r[1] for r in conn.execute("PRAGMA table_info(cameras)").fetchall()]
        if "restricted_zone" not in cols:
            conn.execute("ALTER TABLE cameras ADD COLUMN restricted_zone TEXT NOT NULL DEFAULT ''")
        if "is_operational" not in cols:
            conn.execute("ALTER TABLE cameras ADD COLUMN is_operational INTEGER NOT NULL DEFAULT 1")
            conn.execute("UPDATE cameras SET is_operational = 1 WHERE name LIKE 'WATCHNET-CAM-%'")
            conn.execute("UPDATE cameras SET is_operational = 0 WHERE name NOT LIKE 'WATCHNET-CAM-%'")
        if "username" not in cols:
            conn.execute("ALTER TABLE cameras ADD COLUMN username TEXT NOT NULL DEFAULT ''")
        if "password" not in cols:
            conn.execute("ALTER TABLE cameras ADD COLUMN password TEXT NOT NULL DEFAULT ''")
        if "device_index" not in cols:
            conn.execute("ALTER TABLE cameras ADD COLUMN device_index INTEGER DEFAULT NULL")
        if "rotation" not in cols:
            conn.execute("ALTER TABLE cameras ADD COLUMN rotation INTEGER NOT NULL DEFAULT 0")

        # Migration check for videos table
        v_cols = [r[1] for r in conn.execute("PRAGMA table_info(videos)").fetchall()]
        if "test_mode" not in v_cols:
            conn.execute("ALTER TABLE videos ADD COLUMN test_mode TEXT NOT NULL DEFAULT 'all'")

        # Migration check for incidents table
        i_cols = [r[1] for r in conn.execute("PRAGMA table_info(incidents)").fetchall()]
        if "source" not in i_cols:
            conn.execute("ALTER TABLE incidents ADD COLUMN source TEXT NOT NULL DEFAULT 'upload'")
        if "is_operational" not in i_cols:
            conn.execute("ALTER TABLE incidents ADD COLUMN is_operational INTEGER NOT NULL DEFAULT 1")
        if "provenance" not in i_cols:
            conn.execute("ALTER TABLE incidents ADD COLUMN provenance TEXT NOT NULL DEFAULT 'operational'")
        if "raw_evidence_path" not in i_cols:
            conn.execute("ALTER TABLE incidents ADD COLUMN raw_evidence_path TEXT NOT NULL DEFAULT ''")
        if "video_path" not in i_cols:
            conn.execute("ALTER TABLE incidents ADD COLUMN video_path TEXT NOT NULL DEFAULT ''")
        if "video_duration_sec" not in i_cols:
            conn.execute("ALTER TABLE incidents ADD COLUMN video_duration_sec REAL NOT NULL DEFAULT 0.0")
        if "video_status" not in i_cols:
            conn.execute("ALTER TABLE incidents ADD COLUMN video_status TEXT NOT NULL DEFAULT 'none'")
        if "zone_info" not in i_cols:
            conn.execute("ALTER TABLE incidents ADD COLUMN zone_info TEXT NOT NULL DEFAULT ''")

        # Re-sync operational vs legacy classifications
        # Mark historical smoke incidents as legacy_smoke (smoke detection is discontinued)
        conn.execute("""
            UPDATE incidents
            SET is_operational = 0, provenance = 'legacy_smoke'
            WHERE threat_type = 'smoke'
        """)
        conn.execute("""
            UPDATE incidents
            SET is_operational = 0, provenance = 'legacy_unsupported'
            WHERE threat_type NOT IN ('person_detected', 'zone_intrusion', 'fall_detected', 'fire', 'smoke')
        """)
        conn.execute("""
            UPDATE incidents
            SET is_operational = 0, provenance = 'legacy_upload'
            WHERE source != 'live'
        """)
        conn.execute("""
            UPDATE incidents
            SET is_operational = 0, provenance = 'test_fixture'
            WHERE camera_name NOT LIKE 'WATCHNET-CAM-%'
        """)
        conn.execute("""
            UPDATE incidents
            SET is_operational = 0, provenance = 'false_positive'
            WHERE id = 110 
               OR (threat_type = 'person_detected' AND confidence < 0.50)
               OR (threat_type = 'zone_intrusion' AND camera_name = 'WATCHNET-CAM-01')
               OR id IN (104, 105, 106, 117, 118, 119, 120, 121, 122, 126, 128, 129)
        """)
        conn.execute("""
            UPDATE incidents
            SET is_operational = 1, provenance = 'operational'
            WHERE source = 'live'
              AND threat_type IN ('person_detected', 'zone_intrusion', 'fall_detected', 'fire')
              AND camera_name LIKE 'WATCHNET-CAM-%'
              AND id != 110
              AND NOT (threat_type = 'person_detected' AND confidence < 0.50)
              AND NOT (threat_type = 'zone_intrusion' AND camera_name = 'WATCHNET-CAM-01')
              AND id NOT IN (104, 105, 106, 117, 118, 119, 120, 121, 122, 126, 128, 129)
        """)


@contextmanager
def _get_conn():
    """Yield a thread-local connection with row_factory set."""
    if _DB_PATH is None:
        raise RuntimeError("Database not initialized — call init_db() first")
    conn = sqlite3.connect(str(_DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_conn():
    """Public getter for API routes."""
    return _get_conn()
