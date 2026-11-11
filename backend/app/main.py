"""
WatchNet — FastAPI application entry point.

Run (dev):
  cd backend
  uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

# Optimize CPU inference threading to avoid thread oversubscription across multi-camera workers
try:
    import torch
    import cv2
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
except Exception:
    pass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .database import init_db
from .auth import hash_password

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("watchnet")

settings = get_settings()

app = FastAPI(
    title="WatchNet API",
    description=(
        "WatchNet — Intelligent Video Surveillance and Threat Detection System. "
        "Provides video upload, YOLO-based threat detection, incident management, "
        "and dashboard statistics."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow the Vite dev server and any configured origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Mount static file directories ----
# Evidence frames and thumbnails are served as static files so the frontend
# can display them directly without going through the API.

@app.on_event("startup")
def _startup() -> None:
    settings.ensure_dirs()
    init_db(settings.db_path)
    log.info("WatchNet database ready at %s", settings.db_path)

    # Seed demo accounts on first boot
    if settings.seed_demo_users:
        _seed_demo_users()

    # Warm the YOLO model in background so first upload is fast
    def _warm():
        try:
            from .core.detector import warmup
            warmup()
        except Exception:
            log.warning("YOLO warmup failed — model will load on first video", exc_info=True)

    threading.Thread(target=_warm, daemon=True).start()

    # Seed default five cameras on first boot
    from .api.live import _ensure_default_cameras
    _ensure_default_cameras()
    log.info("Live camera slots initialized")


def _seed_demo_users() -> None:
    """Create demo accounts if they don't already exist."""
    from .database import get_conn
    accounts = [
        ("Admin User",    "admin@watchnet.local",    "admin123",    "admin"),
        ("Operator User", "operator@watchnet.local", "operator123", "operator"),
        ("Viewer User",   "viewer@watchnet.local",   "viewer123",   "viewer"),
    ]
    with get_conn() as conn:
        for name, email, password, role in accounts:
            existing = conn.execute(
                "SELECT id FROM users WHERE email=?", (email,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO users (name, email, password_hash, role) VALUES (?,?,?,?)",
                    (name, email, hash_password(password), role),
                )
    log.info("Demo accounts ready (admin / operator / viewer @watchnet.local)")


# ---- Mount static directories ----
# These MUST be mounted before including routers so FastAPI doesn't try to
# match them as API paths.
settings.ensure_dirs()   # ensure dirs exist before mounting

app.mount(
    "/evidence",
    StaticFiles(directory=str(settings.evidence_dir)),
    name="evidence",
)
app.mount(
    "/thumbnails",
    StaticFiles(directory=str(settings.thumbnails_dir)),
    name="thumbnails",
)

# ---- Include API routers ----
from .api.auth import router as auth_router                    # noqa: E402
from .api.videos import router as videos_router                # noqa: E402
from .api.incidents import router as incidents_router          # noqa: E402
from .api.live import router as live_router                    # noqa: E402
from .api.notifications import router as notifications_router  # noqa: E402
from .api.evidence import router as evidence_router            # noqa: E402

app.include_router(auth_router, prefix="/api/auth")
app.include_router(videos_router, prefix="/api/videos")
app.include_router(incidents_router, prefix="/api/incidents")
app.include_router(live_router, prefix="/api/live")
app.include_router(notifications_router, prefix="/api/notifications")
app.include_router(evidence_router, prefix="/api/evidence")


@app.get("/api/health")
def health():
    """Health check — used by the frontend to verify the backend is up."""
    return {
        "status": "ok",
        "service": "WatchNet",
        "version": "1.0.0",
    }


@app.get("/")
def root():
    return {
        "service": "WatchNet — Intelligent Video Surveillance & Threat Detection System",
        "docs": "/docs",
        "health": "/api/health",
    }
