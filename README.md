# WatchNet — Intelligent Video Surveillance and Threat Detection System

**B.E. Computer Science & Engineering — Major Project (2026–2027)**  
**Department of Computer Science & Engineering, Basaveshwar Engineering College (BEC), Bagalkote (VTU)**  
**Project Guide:** Prof. B. S. Malapur  

WatchNet is an edge-first, multi-camera AI surveillance and threat detection system engineered to run reliably on standard Windows laptops. It monitors up to **5 simultaneous video channels** (4 LAN Android IP Webcams + built-in laptop webcam), enforces camera-specific threat isolation, eliminates indoor false alarms via geometric and temporal filters, records pre/post-event MP4 proof alongside raw and annotated frames, and dispatches **CRITICAL-only SMS alerts** via Fast2SMS / Twilio.

---

## Team Members & Branch Responsibilities

Each team member maintains an independent role branch containing their assigned modules and diary milestones, continuously integrated onto `main`:

| Contributor | USN | GitHub Branch | Assigned Role & Key Modules |
|---|---|---|---|
| **Muhammad Nihalpatel Biradar** | `2BA23CS057` | `Muhammad-Nihalpatel-Biradar` | **Project Lead, System Integration & Computer Vision** — Decoupled AI pipeline, YOLOv8n/Pose/Fire engine, Zone/Fall/Fire false-positive gates, CPU scheduler, system architecture & diagrams |
| **Ishwar Bhimappa Talawar** | `2BA23CS041` | `Ishwar-B-Talawar` | **Backend Integration & API Development** — FastAPI core, JWT + bcrypt RBAC auth, HTTP/RTSP URL normalization, 30-worker LAN discovery scanner, MJPEG/WebSocket broadcasting, 1-click launchers |
| **Kanteppagouda S Patil** | `2BA23CS042` | `Kanteppagouda-S-Patil` | **Database, Alerts & Testing** — SQLite WAL 7-table schema, circular-buffer `EventVideoRecorder`, CRITICAL-only `sms_service` (Fast2SMS/Twilio + episode lock), Evidence/Notifications APIs, benchmarks & test suites |
| **Mallikarjun Laxman Ilager** | `2BA23CS053` | `Mallikarjun-Laxman-Ilager` | **Frontend, Dashboard & UI/UX** — React 19 + Tailwind white-theme Security Dashboard, 5-camera Live Monitor, SVG interactive Draw Zone canvas, Quick Rotate toolbar, Evidence Manager, Settings & Reports |

---

## Core Architecture & Camera Role Isolation

- **`WATCHNET-CAM-01` (Entrance Channel):** Person presence detection only (2-hit tracker, min box geometry, periodic 90° sideways phone probe fallback). Fire, fall, and restricted-zone rules stay isolated off this channel.
- **`WATCHNET-CAM-02` to `WATCHNET-CAM-05` (Hazard Channels):**
  1. **Restricted-Zone Intrusion:** Normalized `1000 × 1000` interactive polygon tested at person's bottom-center ground foot anchor (`cv2.pointPolygonTest`), 2-frame entry confirmation, initial-inside suppression, and `> 6.0 px` exit hysteresis.
  2. **Fall Detection:** 17-keypoint `YOLOv8n-Pose` torso tilt (`>= 58°`), ankle-to-hip vertical clearance (`<= 0.18h`), aspect ratio gate (`>= 1.30`), and standing-bend / close-up webcam rejection.
  3. **Fire Hazard:** Custom D-Fire `fire_smoke_yolov8n.pt` + HSV luminous core (`V >= 232`) and warm outer halo verification with smoke suppressed by design.
- **Evidence & Recording Pipeline:** `EventVideoRecorder` captures `3.5 s` pre-event ring-buffer frames + `4.5 s` post-trigger MP4 (`H.264 -> MP4V -> VP80`), bounded by automatic `2048 MB` pruning that preserves SQLite incident history.
- **Critical-Only SMS Dispatch:** Dispatches SMS exclusively on saved `CRITICAL` incidents using registered E.164 / `+91` user numbers with `critical_alert_state` duplicate suppression.

---

## Quick Start (Windows)

```powershell
# 1. One-time environment setup (backend venv + pip + frontend npm install)
.\setup_environment.bat

# 2. Launch FastAPI backend (:8000) & Vite frontend (:5173)
.\start_watchnet.bat
```

- **Web Portal:** `http://localhost:5173`
- **API Docs (Swagger):** `http://localhost:8000/docs`
- See [`HOW_TO_RUN_ON_ANOTHER_LAPTOP.md`](HOW_TO_RUN_ON_ANOTHER_LAPTOP.md) and [`SYSTEM_ARCHITECTURE.md`](SYSTEM_ARCHITECTURE.md) for detailed configuration, phone stream setup, and `.env` SMS gateway variables (`.env.example`).

---

## Third-Party Attributions & Academic Context

Developed as a Final-Year B.E. Major Project (21 July – 07 December 2026) using Ultralytics YOLOv8, FastAPI, SQLite (WAL), OpenCV, React 19, Vite, and Tailwind CSS.
