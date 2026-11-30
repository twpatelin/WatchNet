"""
WatchNet — Comprehensive Verification Suite for:
  1. User registration (with & without Indian/E.164 mobile number), login, mobile update
  2. CRITICAL-only SMS policy (NORMAL / WARNING / high / medium / low NEVER send SMS)
  3. Registered-only recipient check (unregistered mobile -> no SMS)
  4. Duplicate SMS suppression while ongoing + reset after clear frames or incident ack
  5. Gateway failure isolation (SMS outage never crashes or stalls threat detection)
  6. Secret isolation (API keys never exposed in /api/notifications/sms/status)
  7. End-to-end _process_frame_ai -> SQLite DB -> SMS dispatch integration (with mocked HTTP)
  8. Existing AI Threat Engine & model integrity verification

Uses an isolated temporary SQLite DB (`data/watchnet.db` is never modified).
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(BACKEND_DIR))

from backend.app.config import get_settings
from backend.app.database import init_db, get_conn
from backend.app.main import app
from backend.app.auth import create_token, decode_token
from backend.app.api.auth import (
    RegisterRequest,
    LoginRequest,
    MobileUpdateRequest,
    register,
    login,
    update_my_mobile,
    get_me,
)
from backend.app.api.incidents import get_stats, acknowledge, AckRequest
from backend.app.api.notifications import sms_status, test_sms_alert
from backend.app.core import sms_service
from backend.app.core.threat_engine import (
    analyze_frame_threats,
    Detection,
    ThreatEvent,
    get_pose_model,
    get_fire_smoke_model,
)
from backend.app.core.live import CameraStatus, _process_frame_ai


class _FakeHTTPResponse:
    def __init__(self, payload: dict, status: int = 200):
        self._body = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestCriticalSmsAndUiApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls._tmpdir.name) / "test_watchnet.db"
        cls.settings = get_settings()
        cls._orig_data_dir = cls.settings.data_dir
        cls.settings.data_dir = Path(cls._tmpdir.name)
        cls.settings.ensure_dirs()
        init_db(cls.db_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.settings.data_dir = cls._orig_data_dir
        cls._tmpdir.cleanup()

    def setUp(self) -> None:
        init_db(self.db_path)
        with get_conn() as conn:
            conn.execute("DELETE FROM sms_notifications")
            conn.execute("DELETE FROM critical_alert_state")
            conn.execute("DELETE FROM incidents")
            conn.execute("DELETE FROM users")
        with sms_service._sms_lock:
            sms_service._active_episodes.clear()
            sms_service._state_loaded = False

        # Save & configure isolated SMS test settings
        self.settings.sms_enabled = True
        self.settings.sms_provider = "fast2sms"
        self.settings.fast2sms_api_key = "test_secret_api_key_do_not_leak"
        self.settings.fast2sms_route = "q"
        self.settings.twilio_account_sid = ""
        self.settings.twilio_auth_token = ""
        self.settings.twilio_from_number = ""
        self.settings.sms_episode_reset_sec = 5.0

    def test_1_api_routes_registered_and_auth_mobile_flow(self) -> None:
        route_paths = set(app.openapi()["paths"].keys())
        for expected_path in (
            "/api/health",
            "/api/auth/register",
            "/api/auth/login",
            "/api/auth/mobile",
            "/api/auth/me",
            "/api/incidents/stats",
            "/api/incidents/{incident_id}/ack",
            "/api/notifications/sms/status",
            "/api/notifications/sms/test",
            "/api/live/cameras",
        ):
            self.assertIn(expected_path, route_paths, f"Missing FastAPI route: {expected_path}")

        # 1. Register user with 10-digit Indian mobile number
        r_reg = register(
            RegisterRequest(
                name="Priya Sharma",
                email="priya@example.com",
                password="Password123!",
                mobile_number="9876543210",
            )
        )
        self.assertEqual(r_reg["mobile_number"], "+919876543210")

        # 2. Invalid mobile rejected cleanly with 400
        with self.assertRaises(HTTPException) as ctx:
            register(
                RegisterRequest(
                    name="Bad User",
                    email="bad@example.com",
                    password="Password123!",
                    mobile_number="12345",
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)

        # 3. Legacy registration without mobile_number still succeeds
        r_legacy = register(
            RegisterRequest(
                name="Legacy User",
                email="legacy@example.com",
                password="Password123!",
            )
        )
        self.assertEqual(r_legacy["mobile_number"], "")

        # 4. Login & JWT + mobile update
        tok_data = login(LoginRequest(email="legacy@example.com", password="Password123!"))
        user_obj = tok_data["user"]
        self.assertEqual(user_obj["mobile_number"], "")
        decoded = decode_token(tok_data["access_token"])
        self.assertEqual(int(decoded["sub"]), user_obj["id"])

        upd_res = update_my_mobile(
            MobileUpdateRequest(mobile_number="+91 91234-56789"),
            user=user_obj,
        )
        self.assertEqual(upd_res["user"]["mobile_number"], "+919123456789")
        me_res = get_me(user=upd_res["user"])
        self.assertEqual(me_res["mobile_number"], "+919123456789")

    def test_2_non_critical_statuses_never_send_sms(self) -> None:
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO users (name, email, password_hash, role, mobile_number) VALUES (?,?,?,?,?)",
                ("Admin", "a@test.local", "hash", "admin", "+919876543210"),
            )

        called = []
        with patch("urllib.request.urlopen", side_effect=lambda *a, **kw: called.append(a[0].full_url)):
            for sev in ("normal", "low", "medium", "high", "warning", "WARNING", "NORMAL"):
                res = sms_service.handle_incident_sms(
                    incident_id=101,
                    camera_name="WATCHNET-CAM-02",
                    threat_type="zone_intrusion" if sev.lower() in ("high", "warning") else "person_detected",
                    severity=sev,
                    confidence=0.72,
                    details="Non-critical event check",
                )
                self.assertFalse(res["sent"], f"Severity {sev} should never trigger SMS")
                self.assertEqual(res["status"], "skipped")

        self.assertEqual(len(called), 0, "Gateway must never be called for non-critical events")

    def test_3_unregistered_mobile_sends_no_sms(self) -> None:
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO users (name, email, password_hash, role, mobile_number) VALUES (?,?,?,?,?)",
                ("Admin", "a@test.local", "hash", "admin", ""),
            )

        called = []
        with patch("urllib.request.urlopen", side_effect=lambda *a, **kw: called.append(1)):
            res = sms_service.handle_incident_sms(
                incident_id=201,
                camera_name="WATCHNET-CAM-02",
                threat_type="fire",
                severity="critical",
                confidence=0.91,
                details="Flame detected",
            )
            self.assertFalse(res["sent"])
            self.assertEqual(res["status"], "skipped")
            self.assertEqual(len(called), 0)

    def test_4_critical_sms_sent_once_and_duplicate_suppressed_until_reset(self) -> None:
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO users (name, email, password_hash, role, mobile_number) VALUES (?,?,?,?,?)",
                ("Admin", "a@test.local", "hash", "admin", "+919876543210"),
            )
            uid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            conn.execute(
                """INSERT INTO incidents
                   (camera_name, threat_type, severity, confidence, source, is_operational)
                   VALUES ('WATCHNET-CAM-02', 'fire', 'critical', 0.92, 'live', 1)"""
            )
            inc1_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        sent_payloads = []

        def fake_urlopen(req, timeout=8.0):
            sent_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse({"return": True, "request_id": "req-fast2sms-1"})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            # First CRITICAL incident triggers 1 SMS
            r1 = sms_service.handle_incident_sms(
                incident_id=inc1_id,
                camera_name="WATCHNET-CAM-02",
                threat_type="fire",
                severity="critical",
                confidence=0.92,
                details="YOLOv8 Fire classifier: 92.0% confidence",
            )
            self.assertTrue(r1["sent"])
            self.assertEqual(r1["status"], "sent")
            self.assertEqual(len(sent_payloads), 1)
            msg = sent_payloads[0]["message"]
            self.assertIn("WATCHNET CRITICAL ALERT", msg)
            self.assertIn("WATCHNET-CAM-02", msg)
            self.assertIn("CRITICAL", msg)
            self.assertIn("92%", msg)
            self.assertEqual(sent_payloads[0]["numbers"], "9876543210")

            # Continuous CRITICAL incident on same camera+threat -> duplicate suppressed
            r2 = sms_service.handle_incident_sms(
                incident_id=inc1_id + 1,
                camera_name="WATCHNET-CAM-02",
                threat_type="fire",
                severity="critical",
                confidence=0.94,
                details="Continued flame",
            )
            self.assertFalse(r2["sent"])
            self.assertEqual(r2["status"], "suppressed_duplicate")
            self.assertEqual(len(sent_payloads), 1)

            # Condition clears past reset window -> auto-resolves
            t0 = 1000.0
            with sms_service._sms_lock:
                sms_service._active_episodes[("WATCHNET-CAM-02", "fire")] = t0
            sms_service.observe_camera_threats("WATCHNET-CAM-02", [], now_ts=t0 + 6.0)

            # New CRITICAL incident after reset sends a fresh SMS
            r3 = sms_service.handle_incident_sms(
                incident_id=inc1_id + 2,
                camera_name="WATCHNET-CAM-02",
                threat_type="fire",
                severity="critical",
                confidence=0.89,
                details="New flame event",
            )
            self.assertTrue(r3["sent"])
            self.assertEqual(len(sent_payloads), 2)

            # Operator acknowledges incident via /api/incidents/{id}/ack -> resolves episode
            ack_res = acknowledge(
                inc1_id,
                AckRequest(notes="Resolved by operator"),
                user={"id": uid, "role": "admin"},
            )
            self.assertEqual(ack_res["incident_id"], inc1_id)

            r4 = sms_service.handle_incident_sms(
                incident_id=inc1_id + 3,
                camera_name="WATCHNET-CAM-02",
                threat_type="fire",
                severity="critical",
                confidence=0.90,
                details="Post-ack flame",
            )
            self.assertTrue(r4["sent"])
            self.assertEqual(len(sent_payloads), 3)

    def test_5_gateway_failure_never_breaks_monitoring_and_no_secret_leaked(self) -> None:
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO users (name, email, password_hash, role, mobile_number) VALUES (?,?,?,?,?)",
                ("Admin", "admin@watchnet.local", "hash", "admin", "+919876543210"),
            )
            uid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        with patch("urllib.request.urlopen", side_effect=RuntimeError("Simulated gateway outage")):
            res = sms_service.handle_incident_sms(
                incident_id=301,
                camera_name="WATCHNET-CAM-03",
                threat_type="fall_detected",
                severity="critical",
                confidence=0.88,
                details="Pose angle=72deg",
            )
            self.assertFalse(res["sent"])
            self.assertEqual(res["status"], "failed")

        # Existing threat engine models & analysis stay completely intact
        self.assertIsNotNone(get_pose_model())
        self.assertIsNotNone(get_fire_smoke_model())
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        threats, normal = analyze_frame_threats(
            blank,
            [Detection(label="person", confidence=0.85, bbox=(100, 100, 160, 300))],
            ts_sec=1.0,
            tracker_state={},
            source_tag="WATCHNET-CAM-03",
            camera_id="CAM03",
            camera_role="threats",
        )
        self.assertIsInstance(threats, list)
        self.assertEqual(len(normal), 1)

        # Verify status API & stats API expose masked number + zero secrets
        st_json = json.dumps(sms_status(limit=10, user={"id": uid, "role": "admin"}))
        self.assertNotIn("test_secret_api_key_do_not_leak", st_json)
        self.assertIn("3210", st_json)

        stats_obj = get_stats(scope="operational", user={"id": uid, "role": "admin"})
        self.assertIn("unacknowledged_by_severity", stats_obj)
        self.assertIn("by_severity", stats_obj)
        self.assertIn("by_type", stats_obj)

        # Unconfigured gateway NEVER claims sent=True
        self.settings.sms_enabled = False
        test_res = test_sms_alert(user={"id": uid, "role": "admin"})
        self.assertFalse(test_res["ok"])
        self.assertEqual(test_res["status"], "unconfigured")

    def test_6_live_pipeline_process_frame_triggers_only_on_critical(self) -> None:
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO users (name, email, password_hash, role, mobile_number) VALUES (?,?,?,?,?)",
                ("Admin", "admin@watchnet.local", "hash", "admin", "+919876543210"),
            )

        sent_calls = []

        def fake_urlopen(req, timeout=8.0):
            sent_calls.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse({"return": True, "request_id": "req-live-1"})

        cam_status = CameraStatus(
            cam_id="CAM02",
            name="WATCHNET-CAM-02",
            source_type="rtsp",
            source_url="http://127.0.0.1:8080/video",
            running=True,
            connected=True,
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # 1) WARNING event (zone_intrusion severity='high') -> NO SMS
        warn_event = ThreatEvent(
            threat_type="zone_intrusion",
            label="Restricted Zone Intrusion (Track #1)",
            severity="high",
            confidence=0.82,
            bbox=(100, 100, 160, 260),
            details="Track #1 entered zone",
            extra={"track_id": 1, "model": "yolov8n_zone"},
        )
        with (
            patch("backend.app.core.live.detect_frame", return_value=[]),
            patch("backend.app.core.live.analyze_frame_threats", return_value=([warn_event], [])),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            evs, _ = _process_frame_ai(cam_status, 4, frame, 1, 1.0)
            time.sleep(0.25)
            self.assertEqual(len(evs), 1)
            self.assertEqual(len(sent_calls), 0, "WARNING / high severity must NOT send SMS")

        # 2) CRITICAL event (fall_detected severity='critical') -> 1 SMS
        crit_event = ThreatEvent(
            threat_type="fall_detected",
            label="Medical Emergency: Person Fall Detected",
            severity="critical",
            confidence=0.87,
            bbox=(120, 200, 300, 320),
            details="Pose analysis: torso angle=72.0deg",
            extra={"model": "yolov8n_pose"},
        )
        with (
            patch("backend.app.core.live.detect_frame", return_value=[]),
            patch("backend.app.core.live.analyze_frame_threats", return_value=([crit_event], [])),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            evs, _ = _process_frame_ai(cam_status, 4, frame, 2, 2.0)
            time.sleep(0.4)
            self.assertEqual(len(evs), 1)
            self.assertEqual(len(sent_calls), 1, "CRITICAL event must dispatch 1 SMS")


if __name__ == "__main__":
    unittest.main(verbosity=2)
