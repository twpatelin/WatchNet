"""
WatchNet — Central configuration.
All values can be overridden via environment variables (prefix WATCHNET_) or a .env file.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root  (this file: backend/app/config.py)
_BACKEND_ROOT = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _BACKEND_ROOT.parent
_DATA_DIR = _PROJECT_ROOT / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="WATCHNET_",
        env_file=(str(_PROJECT_ROOT / ".env"), str(_BACKEND_ROOT / ".env")),
        extra="ignore",
    )

    # ---- Storage ----
    data_dir: Path = _DATA_DIR

    # ---- CORS (comma-separated list in env) ----
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ]

    # ---- Auth ----
    jwt_secret: str = "watchnet-dev-secret-change-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 720  # 12 hours

    # ---- Detection ----
    # Default to absolute path of local models if present in backend/
    yolo_model: str = str(_BACKEND_ROOT / "yolov8n.pt") if (_BACKEND_ROOT / "yolov8n.pt").exists() else "yolov8n.pt"
    pose_model: str = str(_BACKEND_ROOT / "yolov8n-pose.pt") if (_BACKEND_ROOT / "yolov8n-pose.pt").exists() else "yolov8n-pose.pt"
    fire_smoke_model: str = str(_BACKEND_ROOT / "models" / "fire_smoke_yolov8n.pt")
    firearm_model: str = str(_BACKEND_ROOT / "models" / "firearm_yolov8n.pt")
    knife_model: str = str(_BACKEND_ROOT / "models" / "knife_yolov8n.pt")
    fight_model: str = str(_BACKEND_ROOT / "models" / "fight_yolov8n.pt")
    yolo_conf: float = 0.30             # balanced threshold for distant, dim, and seated people

    # Monitored YOLO labels mapping
    threat_labels: dict[str, str] = {
        "knife":        "weapon",
        "baseball bat": "weapon",
        "scissors":     "weapon",
        "person":       "person",
        "car":          "vehicle",
        "truck":        "vehicle",
        "bus":          "vehicle",
        "motorcycle":   "vehicle",
    }

    # Which incident categories generate verified security alerts (Camera 1: person_detected; Cameras 2-5: zone_intrusion, fall_detected, fire)
    alert_threat_types: list[str] = [
        "person_detected",
        "zone_intrusion",
        "fall_detected",
        "fire",
    ]

    # Security rules for behavioral analytics
    restricted_zone_enabled: bool = True
    # Normalized coordinates [(x, y), ...] in normalized space (0.0 - 1.0).
    # STRICT RULE: No global/default polygon. A camera must have an explicitly saved zone in SQLite.
    restricted_polygon: list[tuple[float, float]] = []

    # Threat model configurations — Core Supported Categories
    fire_detection_enabled: bool = True
    fire_conf_min: float = 0.45
    fire_temporal_window_sec: float = 3.0
    fire_min_hits: int = 2

    # Smoke detection completely removed from operational pipeline
    smoke_detection_enabled: bool = False

    fall_detection_enabled: bool = True
    fall_torso_angle_min_deg: float = 58.0   # torso orientation >= 58 degrees from vertical
    fall_aspect_ratio_min: float = 1.30      # width / height ratio for prone person
    fall_min_conf: float = 0.50
    fall_temporal_window_sec: float = 4.0
    fall_min_hits: int = 2

    # Unsupported categories explicitly disabled for demo stability
    weapon_detection_enabled: bool = False
    violence_detection_enabled: bool = False
    loitering_enabled: bool = False
    crowd_gathering_enabled: bool = False
    vehicle_intrusion_enabled: bool = False

    # Cooldown: minimum seconds between incidents of the same type per camera
    incident_cooldown_sec: float = 12.0

    # Severity mapping by confidence
    severity_thresholds: dict[str, float] = {
        "critical": 0.85,
        "high":     0.70,
        "medium":   0.50,
        "low":      0.0,
    }

    # AI Diagnostic Telemetry Logging Mode (configurable per requirements)
    ai_diagnostic_logging: bool = True
    torch_cpu_threads: int = 2          # Prevents thread thrashing across multiple camera workers

    # ---- Frame sampling ----
    sample_every_n_frames: int = 15   # analyse 1 frame per second at 15fps

    # ---- Event-Triggered Video Evidence Recording ----
    video_recording_enabled: bool = True
    video_pre_event_sec: float = 3.5      # Rolling buffer duration before confirmed threat
    video_post_event_sec: float = 4.5     # Recording duration after confirmed threat
    video_max_duration_sec: float = 20.0  # Maximum clip duration for continuous threat
    video_fps: float = 12.0               # Recording framerate
    video_format: str = "mp4"             # "mp4" or "webm"
    video_max_storage_mb: int = 2048      # 2 GB total video evidence budget

    # ---- Critical-Only SMS Alert Gateway (Backend Only) ----
    sms_enabled: bool = False
    sms_provider: str = "fast2sms"        # "fast2sms" (recommended for India) | "twilio"
    sms_timeout_sec: float = 8.0
    sms_episode_reset_sec: float = 15.0   # Clear monitoring seconds needed before auto-resetting active critical state

    # Fast2SMS (India) configuration via environment variables (WATCHNET_FAST2SMS_*)
    fast2sms_api_key: str = ""
    fast2sms_route: str = "q"             # "q" (Quick SMS) | "dlt" (DLT Registered Template)
    fast2sms_sender_id: str = ""
    fast2sms_template_id: str = ""

    # Twilio (India +91 & International) configuration via environment variables (WATCHNET_TWILIO_*)
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_from_number: str = ""

    # ---- Seed demo users on first startup ----
    seed_demo_users: bool = True

    @property
    def db_path(self) -> Path:
        return self.data_dir / "watchnet.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def evidence_dir(self) -> Path:
        return self.data_dir / "evidence"

    @property
    def thumbnails_dir(self) -> Path:
        return self.data_dir / "thumbnails"

    def ensure_dirs(self) -> None:
        for d in (
            self.uploads_dir,
            self.evidence_dir,
            self.thumbnails_dir,
            self.evidence_dir / "videos",
            self.evidence_dir / "raw",
        ):
            d.mkdir(parents=True, exist_ok=True)

    def severity_for(self, confidence: float) -> str:
        for level, threshold in sorted(
            self.severity_thresholds.items(),
            key=lambda x: x[1],
            reverse=True,
        ):
            if confidence >= threshold:
                return level
        return "low"


@lru_cache
def get_settings() -> Settings:
    return Settings()
