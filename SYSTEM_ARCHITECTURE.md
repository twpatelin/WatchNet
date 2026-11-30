# WATCHNET — COMPLETE SYSTEM ARCHITECTURE DOCUMENT

**Project Title:** WatchNet: Intelligent Video Surveillance and Threat Detection System  
**Category:** Full-Stack Computer Vision & Autonomous Video Surveillance  
**Document Version:** 4.2 (Production Release)  
**Target Environment:** Local Edge Deployment (Intel Core i5 / 16 GB RAM / Windows 64-bit)  

---

## 1. Executive Architecture Overview

WatchNet is an edge-first, AI-powered intelligent video surveillance and threat detection system designed for automated real-time facility monitoring. The architecture processes multiple heterogeneous video streams (Android IP Webcams, WebCap phone cameras, and built-in DirectShow/HTML5 laptop webcams), applies deep learning computer vision models to detect genuine threats, filters normal human activity without false alarms, and delivers sub-second alerts with dual visual evidence (annotated JPEG frames and synchronized MP4 video recordings).

```mermaid
flowchart TD
    subgraph SENSORY["1. Multi-Source Camera Ingress"]
        C1["CAM-01: Android IP Webcam (Person Only)"]
        C2["CAM-02: Android IP Webcam (Threats)"]
        C3["CAM-03: Android IP Webcam (Threats)"]
        C4["CAM-04: Android IP Webcam (Threats)"]
        C5["CAM-05: Laptop Webcam (Threats)"]
    end

    subgraph INGRESS["2. Ingress & Pre-Processing"]
        ROT["Ingress Frame Rotation (0°, 90°, 180°, 270°)"]
        DECOUPLE["Decoupled Single-Slot Frame Buffer (_pending_ai)"]
    end

    subgraph AI_CORE["3. Multi-Model Threat Engine"]
        YOLO["YOLOv8n Base Person Detector (imgsz=480)"]
        ZONE["Restricted-Zone Polygon Geofencing (cv2.pointPolygonTest)"]
        POSE["YOLOv8n-Pose Biomechanical Fall Engine (17 Keypoints)"]
        FIRE["D-Fire Fine-Tuned YOLOv8n Fire Classifier"]
        SCHED["Interleaved CPU Scheduler (4.5 - 5.5+ FPS)"]
    end

    subgraph RECORDING["4. Dual-Evidence Recording Pipeline"]
        JPEG_EVID["High-Resolution Annotated & Raw JPEG Frames"]
        MP4_REC["Circular Buffer Pre-Roll & MP4 Video Recorder"]
    end

    subgraph DATA_TIER["5. Persistence Layer (SQLite)"]
        DB[("watchnet.db: Cameras, Incidents, Videos, Users, Audit")]
    end

    subgraph BACKEND_TIER["6. FastAPI Application Server"]
        REST["REST API Controllers (Auth, Cameras, Videos, Incidents)"]
        WS["Asynchronous WebSocket Notification Hub"]
        STATIC["Static Media Streamer (JPEG Evidence & MP4 Playback)"]
    end

    subgraph CLIENT_TIER["7. React 19 Client Dashboard"]
        LIVE["5-Channel Live Surveillance Grid"]
        ZONE_DRAW["Interactive SVG Polygon Drawer"]
        ROTATE_UI["1-Click Quick Rotate Toolbar (0°/90°/180°/270°)"]
        TELEMETRY_UI["AI Live Telemetry Status Strip"]
        ALARM["Web Audio Synthesized Security Chime"]
        INCIDENTS["Incident Investigation & Video Evidence Player"]
    end

    SENSORY --> ROT
    ROT --> DECOUPLE
    DECOUPLE --> AI_CORE
    AI_CORE --> RECORDING
    RECORDING --> DATA_TIER
    AI_CORE --> WS
    DATA_TIER --> REST
    REST --> CLIENT_TIER
    WS --> CLIENT_TIER
    STATIC --> CLIENT_TIER
```

---

## 2. Multi-Tier Architectural Breakdown

WatchNet is structured into seven distinct architectural layers, ensuring loose coupling, high concurrency, and real-time responsiveness.

### Tier 1: Multi-Source Sensory Ingress Layer
Ingests video from heterogeneous network and hardware devices:
- **Android Phone Cameras (CAM-01 to CAM-04):** Streams ingested over HTTP via MJPEG (`/video`, `/videofeed`) or RTSP (`/h264`) from IP Webcam or WebCap. Dynamic URL normalization tests candidate routes and adapts to changing Wi-Fi and mobile hotspot IPv4 addresses.
- **Laptop Built-in Webcam (CAM-05):** Supports dual modes:
  1. *DirectShow Hardware Worker:* Native OpenCV `cv2.VideoCapture(1)` running as an internal backend worker.
  2. *Browser HTML5 MediaStream Push:* The browser client captures frames via `navigator.mediaDevices.getUserMedia` and streams JPEG payloads via HTTP POST to `/api/live/cameras/WATCHNET-CAM-05/frame`.

### Tier 2: Ingress Normalization & Rotation Engine
To prevent spatial coordinate discrepancies across detection, overlays, and evidence:
- Frame rotation (`cv2.rotate`) is executed **strictly at the ingress stage** in the capture loop immediately after `cap.read()`.
- Supports `0°`, `90° (Clockwise)`, `180° (Inverted)`, and `270° (Counter-Clockwise)`.
- Guarantees that AI models, interactive SVG restricted zones, bounding box HUDs, and recorded MP4 clips share the exact same upright pixel coordinates.

### Tier 3: Concurrency & Decoupled Threading Architecture
To prevent slow AI inference (150–250 ms) from bottlenecking network video streams (10–15+ FPS), each active camera operates with a **dual-thread worker pattern**:

```mermaid
sequenceDiagram
    autonumber
    participant Cam as Camera Stream (RTSP / MJPEG)
    participant CapWorker as Capture Worker Thread
    participant Buffer as Single-Slot Buffer (_pending_ai)
    participant AIWorker as AI Worker Thread
    participant Rec as MP4 Video Recorder
    participant WS as WebSocket Clients

    loop High-Speed Capture Loop (10-15+ FPS)
        Cam->>CapWorker: cap.read() [Raw Frame]
        CapWorker->>CapWorker: cv2.rotate() [Upright Orientation]
        CapWorker->>Buffer: Put latest frame (Overwrites previous unread)
        CapWorker->>Rec: Pipe frame to Circular Pre-Roll Buffer
    end

    loop Decoupled AI Inference Loop (4.5-5.5+ FPS)
        Buffer->>AIWorker: Grab freshest upright frame
        AIWorker->>AIWorker: torch.set_num_threads(2)
        AIWorker->>AIWorker: detect_frame(imgsz=480, classes=[0]) [87ms]
        AIWorker->>AIWorker: Evaluate Polygon Geofencing (Every frame)
        alt Odd Frame
            AIWorker->>AIWorker: YOLOv8n-Pose Fall Model [165ms]
        else Even Frame
            AIWorker->>AIWorker: D-Fire YOLOv8n Fire Model [60ms]
        end
        AIWorker->>AIWorker: Render Security HUD & Synthesize Telemetry
        AIWorker->>WS: Broadcast Heartbeat & Telemetry JSON
        opt Confirmed Threat Detected
            AIWorker->>Rec: Trigger MP4 Event Clip Recording
            AIWorker->>WS: Broadcast Instant Threat Event Alert
        end
    end
```

### Tier 4: Multi-Model Threat Detection Engine
The detection engine employs specialized deep learning architectures optimized for Intel CPU inference:

1. **Pedestrian & Spatial Presence Tracker (YOLOv8n Nano):**
   - Resolution: `imgsz=480` (optimized for CPU throughput).
   - Class Filter: `classes=[0]` (person).
   - Generates persistent track IDs, computes centroid trajectory vectors, and derives ground-contact feet coordinates:
     $$\mathbf{p}_{\text{feet}} = \left( \frac{x_1 + x_2}{2}, \, y_2 \right)$$
2. **Restricted-Zone Intrusion Geofencing:**
   - Evaluates $\mathbf{p}_{\text{feet}}$ against arbitrary $N$-point normalized polygon vertices using Ray-Casting (`cv2.pointPolygonTest`).
   - Sensed state transition: $\text{OUTSIDE} \to \text{INSIDE}$.
   - **Startup Presence Suppression:** Individuals already standing within the zone at the moment monitoring commences are marked as baseline occupants; intrusion alerts fire strictly on new physical boundary crossings.
3. **Biomechanical Postural Fall Detection (YOLOv8n-Pose):**
   - 17 COCO skeletal keypoints at `imgsz=640` (high resolution to detect distant occupants).
   - Postural Incline Angle $\theta_{\text{torso}}$ computed between midpoint of shoulders and midpoint of hips against vertical:
     $$\theta_{\text{torso}} \ge 58^\circ$$
   - Aspect ratio collapse test:
     $$\frac{W_{\text{bbox}}}{H_{\text{bbox}}} \ge 1.10$$
   - **False Positive Rejection:** Leg support check ($\text{ankle}_y > \text{hip}_y + 0.18 \cdot H_{\text{bbox}}$) and floor proximity checks reject sitting on chairs, lying on raised beds, or bending to tie shoelaces.
4. **Environmental Flame Detection (Fine-Tuned D-Fire YOLOv8n):**
   - Trained on the Kaggle D-Fire dataset with dual-spectrum chromatic validation.
   - Smoke detection has been permanently eliminated to prevent false alarms from vapor, mist, cooking steam, or atmospheric dust.
5. **Interleaved CPU Scheduler:**
   - Runs person tracking on every frame.
   - Alternates Fall and Fire models across successive frames.
   - **Candidate Persistence:** If a single hit occurs, consecutive evaluation is immediately triggered across subsequent frames for spatial-temporal confirmation.

---

## 3. Camera Responsibility & False Alarm Discrimination Matrix

To satisfy operational requirements, WatchNet enforces strict camera role segregation:

| Channel | Physical Source | Assigned Role | Evaluated Detectors | Alert Policy |
|:---|:---|:---|:---|:---|
| **WATCHNET-CAM-01** | Android Phone 1 | `person_only` | YOLOv8n Person Tracker | Generates `person_detected` incident on confirmed presence. |
| **WATCHNET-CAM-02** | Android Phone 2 | `threats` | Zone, Fall, Fire | **Suppresses normal persons**; alerts strictly on Fire, Fall, or Zone Intrusion. |
| **WATCHNET-CAM-03** | Android Phone 3 | `threats` | Zone, Fall, Fire | **Suppresses normal persons**; alerts strictly on Fire, Fall, or Zone Intrusion. |
| **WATCHNET-CAM-04** | Android Phone 4 | `threats` | Zone, Fall, Fire | **Suppresses normal persons**; alerts strictly on Fire, Fall, or Zone Intrusion. |
| **WATCHNET-CAM-05** | Built-in Laptop Webcam | `threats` | Zone, Fall, Fire | DirectShow Index 1 / Browser Push; alerts strictly on Fire, Fall, or Zone Intrusion. |

```mermaid
flowchart TD
    START["Frame Ingested on Channel"] --> CHECK_ROLE{"Camera Role?"}

    CHECK_ROLE -- "CAM-01 (person_only)" --> CAM1_DET["YOLOv8n Person Detection"]
    CAM1_DET --> CAM1_HITS{"Hits >= 2 Consecutive Frames?"}
    CAM1_HITS -- Yes --> ALERT_CAM1["Generate 'person_detected' Security Incident"]
    CAM1_HITS -- No --> HUD1["Draw Blue Bounding Box on Live HUD"]

    CHECK_ROLE -- "CAM-02..05 (threats)" --> BASE_TRACK["YOLOv8n Person Tracking (imgsz=480)"]
    BASE_TRACK --> FEET["Compute Ground-Contact Feet: pt_feet = (cx, y2)"]

    FEET --> ZONE_CHECK{"Zone Configured & Feet Cross Boundary?"}
    ZONE_CHECK -- Yes --> ALERT_ZONE["Generate 'zone_intrusion' High Alert"]

    ZONE_CHECK -- No --> SCHED{"Interleaved Schedule"}
    SCHED -- "Odd Frame" --> POSE_CHECK{"YOLOv8n-Pose Fall Evaluation"}
    POSE_CHECK -- "Torso >= 58° & Hip Collapse" --> ALERT_FALL["Generate 'fall_detected' Emergency Alert"]
    POSE_CHECK -- "Normal Walk / Sitting" --> SUPPRESS["Filter Out Posture False Positive"]

    SCHED -- "Even Frame" --> FIRE_CHECK{"D-Fire YOLOv8n Flame Model"}
    FIRE_CHECK -- "Flame Confidence >= Threshold" --> ALERT_FIRE["Generate 'fire' Critical Alert"]
    FIRE_CHECK -- "No Flame" --> CLEAR["Clear Frame"]

    SUPPRESS --> TELEMETRY["Update Real-Time Telemetry: '1 Person Active · Perimeter Clear · Upright'"]
    CLEAR --> TELEMETRY
    TELEMETRY --> HUD_THREATS["Draw Cyan HUD Box (No Incident Generated)"]
```

---

## 4. Dual-Evidence Recording Pipeline

Whenever an alert-generating threat is confirmed, WatchNet initiates automated dual visual evidence capture:

```mermaid
flowchart LR
    THREAT["Confirmed Threat Event"] --> FORK{"Evidence Dispatcher"}

    FORK --> JPEG_PIPE["Image Evidence Generator"]
    JPEG_PIPE --> RAW_JPG["Save data/evidence/raw/<id>.jpg (Unannotated Frame)"]
    JPEG_PIPE --> ANN_JPG["Save data/evidence/<id>.jpg (Annotated with HUD & Boxes)"]
    JPEG_PIPE --> THUMB_JPG["Save data/thumbnails/<id>_thumb.jpg (Fast Grid Display)"]

    FORK --> MP4_PIPE["Video Evidence Recorder"]
    MP4_PIPE --> PREROLL["Fetch Pre-Roll Buffer (3 seconds before event)"]
    MP4_PIPE --> LIVE_REC["Record Ongoing Event (5-10 seconds after event)"]
    MP4_PIPE --> MUX["Encode H.264 MP4 (data/evidence/videos/<id>.mp4)"]

    RAW_JPG --> SQL[("Insert Incident Record into SQLite")]
    ANN_JPG --> SQL
    THUMB_JPG --> SQL
    MUX --> SQL
```

1. **JPEG Frame Pair:**
   - **Annotated Evidence:** Captured at native resolution with color-coded threat tags, confidence percentage, track ID, and active polygon overlays.
   - **Raw Evidence:** Unannotated pristine frame saved for forensic review and legal auditability.
   - **Thumbnail:** Scaled preview image stored for high-speed table rendering.
2. **Synchronized MP4 Video Clip:**
   - Managed by `video_recorder.py`.
   - Incorporates a circular ring buffer preserving footage from 3 seconds prior to threat onset through 5–10 seconds of subsequent activity.
   - Encoded as browser-compatible MP4 video playable directly within the incident modal.

---

## 5. Persistence Tier & Relational Database Schema

All system configuration, cameras, incident logs, and user credentials reside in a serverless SQLite database (`data/watchnet.db`) operating in WAL (Write-Ahead Logging) mode for multi-threaded concurrency.

```mermaid
erDiagram
    USERS ||--o{ AUDIT_LOG : "performs"
    CAMERAS ||--o{ VIDEOS : "captures"
    CAMERAS ||--o{ INCIDENTS : "monitors"
    VIDEOS ||--o{ INCIDENTS : "generates"

    USERS {
        int id PK
        string name
        string email UK
        string password_hash
        string role "admin | operator | viewer"
        datetime created_at
    }

    CAMERAS {
        int id PK
        string name "WATCHNET-CAM-01..05"
        string location
        string source_type "rtsp | webcam | upload"
        string source_url
        string restricted_zone "JSON Array [[x,y],...]"
        int rotation "0 | 90 | 180 | 270"
        int is_operational "1=Active Channel"
        int active "1=Running, 0=Stopped"
        datetime created_at
    }

    INCIDENTS {
        int id PK
        int video_id FK
        string camera_name
        string source "live | upload"
        string threat_type "person_detected | zone_intrusion | fall_detected | fire"
        string severity "low | medium | high | critical"
        float confidence
        int frame_number
        float timestamp_sec
        string evidence_path "Relative path to annotated JPEG"
        string raw_evidence_path "Relative path to raw JPEG"
        string thumbnail_path "Relative path to preview JPEG"
        string video_path "Relative path to MP4 clip"
        float video_duration_sec
        string video_status "none | recording | ready | failed"
        string zone_info "JSON polygon string"
        float bbox_x1
        float bbox_y1
        float bbox_x2
        float bbox_y2
        int acknowledged "0=Unreviewed, 1=Reviewed"
        string notes
        int is_operational "1=Valid Operational Incident"
        string provenance "operational | legacy_upload | false_positive"
        datetime created_at
    }

    VIDEOS {
        int id PK
        int camera_id FK
        string filename
        string filepath
        float duration_sec
        int frame_count
        string status "pending | processing | done | error"
        string test_mode "all | fall_detected | zone_intrusion | fire"
        int uploaded_by FK
        datetime uploaded_at
        datetime processed_at
    }

    AUDIT_LOG {
        int id PK
        int user_id FK
        string action
        string detail
        string ip
        datetime created_at
    }
```

---

## 6. Client Presentation & Operator Interface

The frontend client is implemented in **React 19** using **Vite 8** and **Tailwind CSS 3**, communicating via Axios REST requests and persistent WebSocket connections.

```mermaid
flowchart TD
    subgraph UI_COMPONENTS["React Component Hierarchy"]
        APP["App.jsx (Router & Shell)"]
        AUTH["auth.jsx (JWT Context Provider)"]

        LIVE_VIEW["LiveMonitor.jsx (Surveillance Grid)"]
        DASH_VIEW["Dashboard.jsx (Analytics & KPIs)"]
        INC_VIEW["IncidentList.jsx (Incident Table & Modal)"]
        VID_VIEW["VideoManager.jsx (Upload & Batch Processing)"]
        LOGIN_VIEW["LoginPage.jsx (Authentication Form)"]

        CAM_CARD["CameraCard.jsx"]
        SVG_ZONE["Interactive SVG Polygon Canvas"]
        HUD_STRIP["AI Live Telemetry Strip"]
        CHIME["AudioContext Security Chime"]
        VID_MODAL["Video Evidence Player Modal"]
    end

    APP --> AUTH
    AUTH --> LOGIN_VIEW
    AUTH --> DASH_VIEW
    AUTH --> LIVE_VIEW
    AUTH --> INC_VIEW
    AUTH --> VID_VIEW

    LIVE_VIEW --> CAM_CARD
    CAM_CARD --> SVG_ZONE
    CAM_CARD --> HUD_STRIP
    CAM_CARD --> CHIME
    INC_VIEW --> VID_MODAL
```

### Key Frontend Architectural Highlights:
1. **Interactive SVG Polygon Geofencing Canvas:**
   - Renders on top of the live video stream.
   - Translates click coordinates relative to letterbox bounding boxes into normalized $[0.0, 1.0]$ space.
   - Enforces polygon self-intersection validation (`checkPolygonSelfIntersection`) to guarantee simple, valid polygons.
2. **Real-Time AI Telemetry Strip:**
   - Replaces static or ambiguous `DETECTIONS: 0` text with an informative, pulsating live telemetry badge:
     > `◉ AI Live: 1 Person Active · Perimeter Clear · Upright  [Rotated 90°]`
3. **Hardware Ingress Quick Rotate:**
   - Dedicated `RotateCw` header icon with live rotation angle display (`0°`, `90°`, `180°`, `270°`).
   - One-click asynchronous rotation without disconnecting or re-buffering the network stream.
4. **Web Audio Alarm Chime:**
   - Built with the Web Audio API (`AudioContext`), generating synthesized dual-frequency sine alarms (880 Hz $\to$ 659.25 Hz) on threat alerts without requiring external audio assets.

---

## 7. Deployment & Operational Specifications

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                          LOCAL PHYSICAL DEPLOYMENT SPECIFICATION                       │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Host Hardware:         Intel Core i5 (64-bit) | 16 GB RAM | Windows 10/11              │
│ Backend Service:       FastAPI 0.115 + Uvicorn 0.34 running on http://127.0.0.1:8000    │
│ Frontend Service:      React 19 + Vite 8.3 running on http://localhost:5173            │
│ Local Database:        SQLite 3 with WAL Mode enabled (data/watchnet.db)               │
│ PyTorch Engine:        Torch CPU Inference with torch.set_num_threads(2)               │
│ Computer Vision:       OpenCV 4.10 headless + Ultralytics YOLOv8.3                      │
│ Master Launchers:      start_watchnet.bat (One-click multi-process orchestrator)       │
│ Environment Setup:     setup_environment.bat (Automated venv + npm installer)          │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 8. Summary of Architectural Guarantees

1. **Coordinate Consistency:** Frame rotation applied at ingress guarantees identical coordinate systems across AI inference, polygon vertices, live HUD overlays, and recorded MP4 clips.
2. **Deterministic Throughput:** Decoupled single-slot frame buffering and interleaved multi-model scheduling guarantee that video streams remain smooth (10–15+ FPS) while CPU inference operates stably at 4.5–5.5+ FPS.
3. **Zero False Threat Alarms:** Strict camera assignments and spatial-temporal posture/presence filtering ensure normal pedestrians outside restricted areas never trigger erroneous security alarms.
4. **Dual Forensic Evidence:** Every confirmed threat incident is permanently preserved with both high-resolution annotated/raw JPEG stills and synchronized MP4 video recordings.
