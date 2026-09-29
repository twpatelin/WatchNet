# Backend API, Stream Acquisition & Deployment Specs

Technical specifications maintained under `Ishwar-B-Talawar`.

### 2026-07-23 — Phase 1 Milestone

Helped draft the initial problem statement focusing on delayed threat response and operator fatigue in traditional multi-screen CCTV monitoring rooms.

### 2026-07-28 — Phase 1 Milestone

Looked at HTTP MJPEG versus RTSP camera streams mentioned in surveillance setups and noted common timeout issues when wireless phones enter sleep mode.

### 2026-07-31 — Phase 1 Milestone

Listed preliminary technology candidates--Python, OpenCV, YOLO, FastAPI, SQLite, and React--alongside basic local hardware assumptions for our synopsis.

### 2026-08-06 — Phase 1 Milestone

Checked frame-rate versus latency trade-offs for live HTTP MJPEG feeds compared to running frame extraction on pre-recorded files.

### 2026-08-12 — Phase 2 Milestone

Drafted functional requirements for user authentication, camera slot persistence, and non-blocking health/status API endpoints.

### 2026-08-18 — Phase 2 Milestone

Reviewed Fast2SMS and Twilio HTTPS API requirements for sending critical emergency notification cleanly within an 8-second timeout.

### 2026-08-24 — Phase 2 Milestone

Outlined FastAPI error-response conventions (401, 403, 404, 422) across auth, camera management, and file access routes.

### 2026-08-29 — Phase 2 Milestone

Collected guide feedback on handling dropped Android phone streams cleanly and outlined connection retry parameters for September design.

### 2026-09-03 — Phase 3 Milestone

Planned camera discovery design using a 30-worker thread pool with a 0.25 s connect timeout across the host laptop's active /24 LAN subnet.

### 2026-09-08 — Phase 3 Milestone

Planned stream acquisition error recovery rules: closing stalled OpenCV handles after 30 failed reads and waiting 3.0 s before automatic reconnect

### 2026-09-12 — Phase 3 Milestone

Reviewed DirectShow camera enumeration for Channel 5 local webcam discovery alongside network IP webcam testing endpoints.

### 2026-09-19 — Phase 3 Milestone

Designed FastAPI WebSocket fan-out per camera slot so real time AI telemetry (summary, det_latency_ms, threat_events) updates every subscribed browser tab.

### 2026-09-25 — Phase 3 Milestone

Outlined route security test checklist ensuring Admin-only camera config and SMS test routes return HTTP 403 for Viewer logins.

### 2026-09-29 — Phase 3 Milestone

Confirmed guide review requirements around secure media file downloads and clean laptop startup scripts.

