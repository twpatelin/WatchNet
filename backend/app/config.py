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
    yolo_model: str = "yolov8n.pt"      # downloaded automatically by ultralytics on first use
    yolo_conf: float = 0.35             # minimum confidence for a detection to be kept
    # Which YOLO label → threat type mapping (subset that matters for alerts)
    threat_labels: dict[str, str] = {
        "fire":   "fire",
        "smoke":  "smoke",
        "knife":  "weapon",
        "gun":    "weapon",
        "pistol": "weapon",
        "person": "person",
        "car":    "vehicle",
        "truck":  "vehicle",
        "bus":    "vehicle",
        "motorcycle": "vehicle",
    }
    # Which threat types auto-generate an incident alert
    alert_threat_types: list[str] = ["fire", "smoke", "weapon"]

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
