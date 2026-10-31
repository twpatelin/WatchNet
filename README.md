# WatchNet — Intelligent Video Surveillance & Threat Detection System

**B.E. Computer Science & Engineering — Major Project**

WatchNet is a full-stack, locally-runnable AI surveillance system that ingests
recorded video footage, detects threats using YOLOv8 object detection, automatically
generates incident alerts with annotated evidence frames, and presents everything in
a real-time dashboard.

---

## Features

| Feature | Status |
|---|---|
| Secure login with role-based access (admin / operator / viewer) | ✅ Implemented |
| Video upload (drag-and-drop, up to 500 MB) | ✅ Implemented |
| YOLOv8-based object & threat detection | ✅ Implemented |
| Automatic incident generation with severity scoring | ✅ Implemented |
| Annotated evidence frame capture (JPEG, with bounding boxes) | ✅ Implemented |
| Thumbnail generation for incident list | ✅ Implemented |
| SQLite incident database | ✅ Implemented |
| Dashboard with stats (total, unacknowledged, by-type) | ✅ Implemented |
| Incident history with filters (type, severity, status) | ✅ Implemented |
| Incident acknowledgement with notes | ✅ Implemented |
| Auto-refresh (re-polls while video is processing) | ✅ Implemented |
| REST API with Swagger docs (`/docs`) | ✅ Implemented |

### Monitored Threat Types (Alert-generating)

| Class | Trigger |
|---|---|
| **fire** | YOLO label `fire` |
| **smoke** | YOLO label `smoke` |
| **weapon** | YOLO labels `knife`, `gun`, `pistol` |
| **person** | `person` (logged, not auto-alerted by default) |
| **vehicle** | `car`, `truck`, `bus`, `motorcycle` |

> Note: YOLOv8n (the default nano model) is trained on the COCO dataset and does not
> natively detect fire or smoke. For fire/smoke detection, see the Optional Features
> section below.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, FastAPI, Uvicorn |
| Object Detection | YOLOv8n (Ultralytics) — auto-downloaded on first run |
| Computer Vision | OpenCV 5 |
| Database | SQLite (built into Python — no server needed) |
| Auth | PyJWT + bcrypt |
| Frontend | React 19, Vite 8, Tailwind CSS 3 |
| HTTP Client | Axios |
| Icons | Lucide React |

---

## Project Structure

```
watchnet-app/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── auth.py          ← Login, register, me endpoints
│   │   │   ├── videos.py        ← Upload, list, process, delete
│   │   │   └── incidents.py     ← Stats, list, detail, acknowledge
│   │   ├── core/
│   │   │   ├── detector.py      ← YOLOv8 inference engine
│   │   │   └── pipeline.py      ← Frame extraction + detection loop
│   │   ├── auth.py              ← JWT + bcrypt helpers
│   │   ├── config.py            ← Pydantic settings (WATCHNET_ env prefix)
│   │   ├── database.py          ← SQLite schema + connection helper
│   │   └── main.py              ← FastAPI app + startup
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── components/
│       │   ├── Dashboard.jsx    ← Stats cards + recent incidents
│       │   ├── VideoManager.jsx ← Upload + video list
│       │   ├── IncidentList.jsx ← Filterable table + evidence modal
│       │   └── LoginPage.jsx    ← Auth form
│       ├── App.jsx              ← Navigation shell
│       ├── api.js               ← Axios API client
│       └── auth.jsx             ← Auth context
├── data/                        ← Created at runtime
│   ├── uploads/                 ← Uploaded video files
│   ├── evidence/                ← Annotated JPEG evidence frames
│   ├── thumbnails/              ← Small preview thumbnails
│   └── watchnet.db              ← SQLite database
└── .env.example                 ← Configuration reference
```

---

## Quick Start (Windows / VS Code)

### Prerequisites
- Python 3.11
- Node.js 18+
- Git

### 1. Clone or open the project
```powershell
# Set workspace to this folder in VS Code, then open two terminals
```

### 2. Backend Setup (Terminal 1)
```powershell
cd backend

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt

# Start the backend (from the backend/ folder)
uvicorn app.main:app --reload --port 8000
```

> On first startup, WatchNet:
> - Creates the SQLite database with all tables
> - Seeds 3 demo accounts (admin / operator / viewer)
> - Downloads `yolov8n.pt` (~6 MB) automatically in the background

### 3. Frontend Setup (Terminal 2)
```powershell
cd frontend
npm install
npm run dev
```

### 4. Open in browser
- **Web App:** http://localhost:5173
- **API Docs:** http://localhost:8000/docs

---

## Demo Accounts

| Role | Email | Password |
|---|---|---|
| **Admin** | `admin@watchnet.local` | `admin123` |
| **Operator** | `operator@watchnet.local` | `operator123` |
| **Viewer** | `viewer@watchnet.local` | `viewer123` |

> These are development-only credentials. In a real deployment, disable seeding
> (`WATCHNET_SEED_DEMO_USERS=false`) and set a strong `WATCHNET_JWT_SECRET`.

---

## Demo Workflow (10-Minute Presentation)

1. Open http://localhost:5173 — WatchNet login screen appears
2. Click the **Admin** quick-fill button and sign in
3. **Dashboard** tab — show stats (all zero — clean state)
4. **Videos** tab — drag-and-drop a test video onto the upload zone
5. Select camera name and location, click Upload
6. Watch status change: `pending → processing → done` (auto-refresh)
7. **Dashboard** tab — stats now show detected threats
8. **Incidents** tab — see the detection table with thumbnails
9. Click any incident row to open the evidence modal
10. Show the **annotated evidence frame** with bounding boxes
11. Click **Acknowledge** and add notes
12. Show filters (by threat type, severity, status)
13. Explain API docs at http://localhost:8000/docs

---

## API Reference

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| POST | `/api/auth/login` | None | Get JWT token |
| POST | `/api/auth/register` | None | Self-register (viewer role) |
| GET | `/api/auth/me` | Bearer | Current user info |
| POST | `/api/videos/upload` | Bearer | Upload video + start detection |
| GET | `/api/videos` | Bearer | List all videos |
| GET | `/api/videos/{id}` | Bearer | Single video details |
| POST | `/api/videos/{id}/process` | Operator | Re-run detection |
| DELETE | `/api/videos/{id}` | Operator | Delete video + incidents |
| GET | `/api/incidents/stats` | Bearer | Dashboard statistics |
| GET | `/api/incidents` | Bearer | List incidents (filterable) |
| GET | `/api/incidents/{id}` | Bearer | Single incident + evidence path |
| PATCH | `/api/incidents/{id}/ack` | Operator | Acknowledge incident |
| GET | `/api/health` | None | Health check |
| GET | `/docs` | None | Swagger API documentation |

---

## Configuration

Copy `.env.example` to `.env` and edit as needed. All variables use the `WATCHNET_` prefix.

Key settings:
```
WATCHNET_JWT_SECRET=your-secret-here
WATCHNET_YOLO_MODEL=yolov8n.pt       # or yolov8s.pt for better accuracy
WATCHNET_YOLO_CONF=0.35              # detection confidence threshold
WATCHNET_SAMPLE_EVERY_N_FRAMES=15   # 1 frame/sec at 15fps
```

---

## Optional: Better Fire/Smoke Detection

The default `yolov8n.pt` uses COCO labels (80 classes), which does not include fire or smoke.
For actual fire/smoke detection, you can:

1. Download a specialized fire/smoke YOLO model (available on Roboflow Universe or HuggingFace)
2. Place the `.pt` file in `backend/models/`
3. Set `WATCHNET_YOLO_MODEL=models/fire_smoke.pt` in your `.env`

Alternatively, integrate CLIP zero-shot classification for fire/smoke scoring (planned future feature).

---

## Limitations (Honest Assessment)

| Limitation | Notes |
|---|---|
| No live camera/RTSP stream | Video-file upload only in current version |
| No fire/smoke in default YOLO | COCO-80 doesn't include these classes |
| No face recognition | Not implemented |
| Single-server, no scale-out | SQLite + single process; fine for demo |
| No email/SMS alerts | Incident alerts are dashboard-only |

---

## Third-Party Attributions

| Component | License |
|---|---|
| Ultralytics YOLOv8 | AGPL-3.0 |
| FastAPI | MIT |
| React | MIT |
| Tailwind CSS | MIT |
| OpenCV | Apache 2.0 |
| Lucide Icons | ISC |
| Axios | MIT |
| PyJWT | MIT |
| bcrypt | Apache 2.0 |

> **Reference project studied for architecture concepts:**
> CityShield AI Video Threat Detection by Dave Preet Ghanshyam
> (https://github.com/iampreetdave-max/cityshield-ai-video-threat-detection)
> Licensed MIT. WatchNet is an independent implementation inspired by similar goals;
> no code was copied from the reference project.

---

## Authors

**Team WatchNet**
B.E. Computer Science & Engineering (Major Project)
