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
        env_file=str(_PROJECT_ROOT / ".env"),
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
    yolo_conf: float = 0.35             # minimum confidence for an object detection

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

    # Which incident categories generate verified security alerts
    alert_threat_types: list[str] = [
        "fire",
        "smoke",
        "firearm",
        "weapon",
        "violence",
        "zone_intrusion",
        "fall_detected",
        "loitering",
        "crowd_gathering",
        "vehicle_intrusion"
    ]

    # Security rules for behavioral analytics
    restricted_zone_enabled: bool = True
    # Normalized coordinates [x1, y1, x2, y2] for central surveillance security zone (0.0 - 1.0)
    restricted_zone_box: tuple[float, float, float, float] = (0.20, 0.20, 0.80, 0.85)
    # Configurable polygon coordinates [(x, y), ...] in normalized space (0.0 - 1.0)
    restricted_polygon: list[tuple[float, float]] = [
        (0.20, 0.20),
        (0.80, 0.20),
        (0.80, 0.85),
        (0.20, 0.85),
    ]
    loitering_threshold_sec: float = 8.0
    crowd_threshold_count: int = 3

    # Threat model configurations
    fire_detection_enabled: bool = True
    fire_conf_min: float = 0.45
    smoke_conf_min: float = 0.78
    smoke_temporal_window_sec: float = 3.5
    smoke_min_hits: int = 2

    weapon_detection_enabled: bool = True
    firearm_conf_min: float = 0.50
    knife_conf_min: float = 0.45

    violence_detection_enabled: bool = True
    violence_conf_min: float = 0.52
    violence_temporal_window_sec: float = 2.5
    violence_min_hits: int = 2

    # Fall detection configurations
    fall_detection_enabled: bool = True
    fall_torso_angle_min_deg: float = 58.0   # torso orientation >= 58 degrees from vertical
    fall_aspect_ratio_min: float = 1.15      # width / height ratio for prone person
    fall_min_conf: float = 0.45
    fall_temporal_window_sec: float = 3.0
    fall_min_hits: int = 2

    # Cooldown: minimum seconds between incidents of the same type per camera
    incident_cooldown_sec: float = 12.0

    # Severity mapping by confidence
    severity_thresholds: dict[str, float] = {
        "critical": 0.85,
        "high":     0.70,
        "medium":   0.50,
        "low":      0.0,
    }

    # ---- Frame sampling ----
    sample_every_n_frames: int = 15   # analyse 1 frame per second at 15fps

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
        for d in (self.uploads_dir, self.evidence_dir, self.thumbnails_dir):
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
