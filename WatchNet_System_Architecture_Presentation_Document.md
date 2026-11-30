# WATCHNET — PROFESSIONAL SYSTEM ARCHITECTURE SPECIFICATION
## Final Year B.E. Capstone Presentation & Defense Document

**Project Title:** WatchNet: Intelligent Video Surveillance and Threat Detection System  
**Department:** Computer Science & Engineering  
**Architecture Version:** 4.2 (Verified Production Baseline)  
**Aspect Ratio / Format:** 16:9 Widescreen High-Definition Presentation Assets  
**Deliverable Assets:**
- 🖼️ **Ultra-HD 4K PNG Diagram (3830 × 2136, 16:9):** [WatchNet_System_Architecture_Diagram.png](file:///C:/Users/HP/.gemini/antigravity/brain/de35b0ed-de50-4d82-9dc0-7777d0ac930a/WatchNet_System_Architecture_Diagram.png)
- 📐 **Vector SVG Diagram (Scalable / PowerPoint Ready):** [WatchNet_System_Architecture_Diagram.svg](file:///C:/Users/HP/.gemini/antigravity/brain/de35b0ed-de50-4d82-9dc0-7777d0ac930a/WatchNet_System_Architecture_Diagram.svg)
- 🖥️ **Interactive 16:9 Fullscreen Slide (F11 Presentation):** [WatchNet_Presentation_Slide.html](file:///C:/Users/HP/.gemini/antigravity/brain/de35b0ed-de50-4d82-9dc0-7777d0ac930a/WatchNet_Presentation_Slide.html)

---

## 1. System Architecture Overview Diagram (Mermaid)

```mermaid
flowchart LR
    subgraph L1["LAYER 1: VIDEO INPUT LAYER"]
        C1["<b>CAM-01 : Front Porch</b><br/>Android IP Webcam 1<br/>• MJPEG / HTTP Stream<br/>• <b>Person Detection ONLY</b>"]
        C2["<b>CAM-02 : Perimeter</b><br/>Android IP Webcam 2<br/>• MJPEG / HTTP Stream<br/>• <b>Threats: Fire, Fall, Zone</b>"]
        C3["<b>CAM-03 : Living Hall</b><br/>Android IP Webcam 3<br/>• Dynamic Hotspot IP<br/>• <b>Threats: Fire, Fall, Zone</b>"]
        C4["<b>CAM-04 : Corridor</b><br/>Android IP Webcam 4<br/>• MJPEG / RTSP Stream<br/>• <b>Threats: Fire, Fall, Zone</b>"]
        C5["<b>CAM-05 : Security Station</b><br/>Laptop Built-in Webcam<br/>• DirectShow / HTML5 Push<br/>• <b>Threats: Fire, Fall, Zone</b>"]
    end

    subgraph L2["LAYER 2: CAPTURE & INGESTION PROCESSING"]
        P1["<b>OpenCV Stream Workers</b><br/>• Dedicated RtspWorker per cam<br/>• Auto-reconnect & fault tolerance<br/>• <b>Measured 10.7 FPS</b> (1.2 FPS degraded)"]
        P2["<b>Ingress Frame Rotation</b><br/>• cv2.rotate (0°, 90°, 180°, 270°)<br/>• Corrects sideways phone video<br/>• Synchronizes AI, SVG & evidence"]
        P3["<b>Decoupled AI Buffer</b><br/>• Atomic _pending_ai single-slot<br/>• Prevents thread queue buildup<br/>• Zero frame queuing lag"]
        P4["<b>Pre-Roll Media Feeder</b><br/>• Feeds circular video buffer<br/>• Standby for MP4 evidence clip"]
    end

    subgraph L3["LAYER 3: AI THREAT DETECTION ENGINE"]
        T1["<b>A. Person Tracker</b><br/>YOLOv8n (imgsz=480)<br/>• Trajectories & persistent Track IDs<br/>• Ground contact: pt_feet = (cx, y2)<br/>• <b>CAM-01 Alerting | CAM-02..05 HUD</b>"]
        T2["<b>B. Fire Detection</b><br/>YOLOv8 Fire Model<br/>• Evaluated on D-Fire dataset<br/>• Flame class validation<br/>• Dual chromatic red check"]
        T3["<b>C. Fall Detection</b><br/>YOLOv8n-Pose (17 Keypoints)<br/>• Torso incline angle >= 58°<br/>• Aspect collapse (W/H >= 1.1)<br/>• Sitting / bending rejection"]
        T4["<b>D. Zone Geofencing</b><br/>Point-in-Polygon Geometry<br/>• Arbitrary N-point user polygon<br/>• cv2.pointPolygonTest<br/>• Startup presence baseline filter"]
        T5["<b>Interleaved CPU Scheduler</b><br/>• Zone: Every Frame<br/>• Fall: Odd | Fire: Even<br/>• <b>Measured 4.5 - 5.0 FPS on Intel i5</b>"]
    end

    subgraph L4["LAYER 4: THREAT VALIDATION & INCIDENTS"]
        V1["<b>Spatio-Temporal Filter</b><br/>• Requires N >= 2 confirmed hits<br/>• Eliminates transient 1-frame spikes"]
        V2["<b>False Alarm Suppression</b><br/>• Normal persons: HUD/telemetry only<br/>• Bending/sitting posture filtered<br/>• Startup presence baseline<br/>• <b>Smoke permanently excluded</b>"]
        V3["<b>Duplicate Cooldown</b><br/>• State machine deduplication<br/>• Prevents alert flooding"]
        V4["<b>4 Validated Incidents</b><br/>1. PERSON DETECTED (CAM-01)<br/>2. FIRE (CAM-02..05)<br/>3. FALL DETECTED (CAM-02..05)<br/>4. ZONE INTRUSION (CAM-02..05)"]
        V5["<b>Dual Evidence Dispatcher</b><br/>• High-res annotated JPEG<br/>• Pristine raw JPEG frame<br/>• Circular buffer MP4 clip"]
    end

    subgraph L5["LAYER 5: BACKEND & PERSISTENCE"]
        B1["<b>FastAPI Web Server</b><br/>Python 3.11 + Uvicorn ASGI<br/>• REST: /auth, /live, /incidents<br/>• Camera configs & live snapshot API<br/>• Static evidence streaming"]
        B2["<b>WebSocket Notification Hub</b><br/>• Real-time async alert dispatch<br/>• Capture & inference FPS telemetry<br/>• Live AI state broadcasting"]
        B3["<b>SQLite WAL Database</b><br/>watchnet.db Storage<br/>• tables: cameras, incidents<br/>• users (bcrypt hash), audit_log"]
        B4["<b>Structured Disk Storage</b><br/>• data/evidence/ (annotated .jpg)<br/>• data/evidence/raw/ (pristine)<br/>• data/evidence/videos/ (.mp4)<br/>• data/thumbnails/ (previews)"]
    end

    subgraph L6["LAYER 6: FRONTEND & OPERATOR DASHBOARD"]
        F1["<b>5-Channel Live Grid</b><br/>• Smooth MJPEG live playback<br/>• Snapshot polling fallback<br/>• Status: STREAMING / DEGRADED"]
        F2["<b>Interactive SVG Drawer</b><br/>• Click-to-draw custom polygons<br/>• Self-intersection geometry check<br/>• Normalized [0, 1] vertex storage"]
        F3["<b>Quick Rotate & Telemetry</b><br/>• 1-Click Rotate (0/90/180/270°)<br/>• Live AI Telemetry badge<br/>• Real-time tracking status"]
        F4["<b>Dual Evidence Review Modal</b><br/>• Side-by-side Annotated vs Raw<br/>• In-browser H.264 MP4 player<br/>• Operator acknowledgment"]
        F5["<b>Web Audio Alarm Chime</b><br/>• Synthesized dual-tone sine alert<br/>• 880 Hz -> 659 Hz acoustic alarm"]
    end

    C1 --> P1
    C2 --> P1
    C3 --> P1
    C4 --> P1
    C5 --> P1

    P1 --> P2
    P2 --> P3
    P2 --> P4

    P3 --> T1
    P3 --> T2
    P3 --> T3
    P3 --> T4

    T1 --> V1
    T2 --> V1
    T3 --> V1
    T4 --> V1

    V1 --> V2
    V2 --> V3
    V3 --> V4
    V4 --> V5

    V5 --> B1
    V5 --> B2
    V5 --> B3
    V5 --> B4

    P4 --> B4

    B1 --> F1
    B2 --> F3
    B2 --> F5
    B3 --> F4
    B4 --> F4
    F2 --> B1
```

---

## 2. Comprehensive Layer-by-Layer Technical Description

### LAYER 1: VIDEO INPUT LAYER (Multi-Source Sensory Ingestion)
WatchNet simultaneously connects and processes five dedicated surveillance channels across heterogeneous network environments:
1. **CAM-01 (Android IP Webcam 1 — Front Porch / Perimeter):** Dedicated strictly to **Person Presence Detection**. Transmits via MJPEG over HTTP (`http://<ip>:<port>/video`).
2. **CAM-02 (Android IP Webcam 2 — Backyard / Side Gate):** Dedicated to **Threat Detection (Fire, Fall, Restricted-Zone Intrusion)**.
3. **CAM-03 (Android IP Webcam 3 — Living Hall / Indoor):** Dedicated to **Threat Detection (Fire, Fall, Restricted-Zone Intrusion)**. Supports dynamic hotspot/DHCP IP addresses (e.g. `http://10.77.24.44:8080/video`) entered on-the-fly via the frontend camera settings modal.
4. **CAM-04 (Android IP Webcam 4 — Corridor / Garage):** Dedicated to **Threat Detection (Fire, Fall, Restricted-Zone Intrusion)** over HTTP MJPEG or RTSP.
5. **CAM-05 (Laptop Built-in Webcam — Security Station):** Dedicated to **Threat Detection (Fire, Fall, Restricted-Zone Intrusion)** via DirectShow hardware index (`device_index=1`) or browser-side HTML5 `MediaStream` push fallback.

*Key Design Trait:* Zero hardcoded camera IP addresses or ports. Administrators configure any camera dynamically through the frontend settings modal.

---

### LAYER 2: VIDEO CAPTURE AND INGESTION PROCESSING LAYER (OpenCV Pipeline)
The capture pipeline decouples variable network I/O from deep learning compute to maintain rock-solid stream stability:
- **Dedicated Capture Workers (`RtspWorker._capture_loop`):** Each camera runs an isolated background thread utilizing OpenCV's native video reader (`cv2.VideoCapture`). Incorporates connection timeout detection, automatic reconnection with exponential backoff, and frame timestamp tracking.
- **Empirical Measured Capture Speeds:** 
  - **10.7 FPS** during stable Wi-Fi streaming.
  - **1.2 FPS** during weak or degraded Wi-Fi signal (system flags state as `DEGRADED` on dashboard).
- **Ingress Frame Rotation (`cv2.rotate`):** Standard smartphone sensors output raw horizontal 4:3 or 16:9 video buffers when mounted vertically. By executing matrix rotation (`0°`, `90°`, `180°`, `270°`) **immediately upon frame receipt**, all downstream AI models, SVG polygon geofences, dashboard displays, and saved evidence files operate in the exact same upright coordinate system.
- **Decoupled Single-Slot Buffer (`_pending_ai`):** An atomic single-frame slot. When the AI worker finishes an inference cycle, it always grabs the freshest frame, completely preventing queue buildup and eliminating processing lag.
- **Pre-Roll Media Feeder:** Streams uncompressed BGR frames continuously into the circular in-memory buffer of `video_recorder.py` so that 5-second pre-incident and post-incident MP4 video clips can be compiled upon threat confirmation.

---

### LAYER 3: AI-BASED THREAT DETECTION ENGINE (Deep Learning Core)
The analytical core integrates four deep learning and algorithmic modules managed by an **Interleaved CPU Scheduler**:
- **A. Person Detection & Trajectory Tracking (Ultralytics YOLOv8n):** Runs at resolution `imgsz=480` for the person class (`classes=[0]`). Generates persistent track IDs, computes movement trajectories, and calculates ground-contact feet position:
  $$\mathbf{p}_{\text{feet}} = \left(\frac{x_1 + x_2}{2}, y_2\right)$$
  - Assigned to **CAM-01** for security alerts.
  - Runs on **CAM-02 to CAM-05** for HUD bounding boxes and zone geofencing validation without creating false person alerts.
- **B. Active Fire Hazard Detection (YOLOv8 Fire Model):** Pretrained YOLOv8 object detection model evaluated and benchmarked on the D-Fire dataset. Coupled with a dual-spectrum chromatic validation algorithm (HSV and YCrCb color space thresholding for flame luminescence) to eliminate false detections from red clothing or orange furniture.
- **C. Biomechanical Fall Detection (YOLOv8n-Pose):** Extracts 17 skeletal keypoints at `imgsz=640`. Computes the torso inclination angle $\theta_{\text{torso}}$ (the angle between the shoulder-to-hip vector and the vertical plane). A fall is flagged if:
  $$\theta_{\text{torso}} \ge 58^\circ \quad \text{AND} \quad \text{Aspect Ratio } \frac{W}{H} \ge 1.10$$
  Combined with downward vertical hip displacement. Leg-support logic explicitly filters out normal bending over or sitting down on chairs.
- **D. Restricted-Zone Geofencing:** Utilizes ray-casting point-in-polygon mathematics (`cv2.pointPolygonTest`) evaluated against administrator-drawn arbitrary $N$-point polygon coordinates normalized to $[0.0, 1.0]$. Triggers only when a person's ground contact point $\mathbf{p}_{\text{feet}}$ crosses from outside to inside. Includes a startup presence baseline filter to ignore individuals already stationary inside the zone when monitoring begins.
- **Interleaved CPU Scheduler:** Running all models simultaneously on every frame would exceed 310 ms on an Intel Core i5 CPU. The interleaved scheduler executes:
  - Person tracking and Zone testing on **every frame** (maintaining track ID continuity).
  - YOLOv8-Pose on **odd frames**.
  - YOLOv8 Fire on **even frames**.
  - Together with PyTorch thread tuning (`torch.set_num_threads(2)`), this delivers a measured inference cadence of **4.5 to 5.0 FPS** on CPU.
- **Permanent Smoke Exclusion:** Smoke detection is permanently removed to prevent false alarms from harmless steam, aerosol, or dust particles.

---

### LAYER 4: THREAT VALIDATION AND INCIDENT MANAGEMENT TIER
Raw predictions pass through a multi-stage validation filter before being recorded as incidents:
- **Spatio-Temporal Confirmation:** Candidate threats must persist across $N \ge 2$ consecutive evaluation frames before triggering an incident, eliminating transient single-frame spikes.
- **False Alarm Suppression Filter:**
  - Upright pedestrians on Cameras 2 through 5 are tracked internally for HUD visualization and telemetry updates, but are strictly blocked from generating incidents.
  - Bending over and sitting down postures are filtered from triggering fall alerts.
  - Stationary occupants present at system boot are suppressed from triggering zone intrusions.
- **Duplicate Cooldown State Machine:** Enforces a configurable cooldown period (e.g. 15–30 seconds) per camera and incident type to avoid alert flooding.
- **Four Validated Security Incidents:**
  1. `PERSON DETECTED` (Assigned strictly to CAM-01).
  2. `FIRE` (Assigned to CAM-02 through CAM-05).
  3. `FALL DETECTED` (Assigned to CAM-02 through CAM-05).
  4. `ZONE INTRUSION` (Assigned to CAM-02 through CAM-05).
- **Dual Visual Evidence Dispatcher:** Concurrently triggers disk writes for an annotated JPEG still (with threat labels and bounding boxes), an unannotated pristine raw JPEG still, and a finalized H.264 MP4 video recording from the circular buffer.

---

### LAYER 5: BACKEND AND PERSISTENCE TIER (FastAPI & SQLite)
- **FastAPI Web Framework (Python 3.11 + Uvicorn ASGI):** Implements modular REST routers:
  - `/api/auth` — Session token management, user roles (`admin`, `operator`, `viewer`), and bcrypt authentication.
  - `/api/live` — Camera CRUD configuration, dynamic stream connection testing, snapshot polling endpoint, and restricted-zone polygon persistence.
  - `/api/incidents` — Incident querying, operator acknowledgment, notes logging, and statistics.
- **Asynchronous WebSocket Hub:** Maintains persistent bidirectional connections (`/api/live/cameras/{cam}/ws`) for real-time alert broadcasting, capture FPS telemetry, and live AI state messages without client polling overhead.
- **SQLite Database (`data/watchnet.db`):** Serverless, ACID-compliant relational storage operating in WAL (Write-Ahead Logging) mode. Persists tables: `cameras`, `incidents`, `users`, and `audit_log`.
- **Structured Evidence Storage:**
  - `data/evidence/` — Annotated JPEG stills with detection overlays.
  - `data/evidence/raw/` — Pristine unannotated frames for legal and forensic chain-of-custody integrity.
  - `data/evidence/videos/` — H.264 MP4 video clips capturing pre- and post-incident footage.
  - `data/thumbnails/` — Pre-generated thumbnail images for fast table rendering.

---

### LAYER 6: FRONTEND AND OPERATOR DASHBOARD TIER (React 19)
The user interface is an enterprise dark-mode security console built with **React 19**, **Vite 8**, and **Tailwind CSS 3**:
- **5-Channel Surveillance Grid:** Displays all five video streams simultaneously with real-time FPS meters and operational health badges (`STREAMING` vs. `DEGRADED`).
- **Interactive SVG Restricted-Zone Canvas:** An interactive vector drawing canvas enabling operators to click and place arbitrary polygon vertices directly over live camera frames, with real-time self-intersection geometric validation.
- **1-Click Quick Rotate Button:** A dedicated `RotateCw` button in each camera header that rotates the stream (`0° -> 90° -> 180° -> 270°`) instantly at the backend ingress level without disconnecting the video stream.
- **AI Live Telemetry Status Strip:** Replaces ambiguous "0 Detections" counters with real-time state feedback (e.g. `AI Live: 1 Person Active · Perimeter Clear · Upright`), confirming to the operator that AI tracking is functioning.
- **Dual Evidence Review Modal:** Displays annotated vs. raw pristine evidence side-by-side, accompanied by an embedded HTML5 MP4 video player, threat metadata, and one-click operator acknowledgment with audit notes.
- **Web Audio Alert Chime:** Synthesizes an acoustic dual-frequency sine alarm (880 Hz $\to$ 659 Hz) directly in the browser using the Web Audio API upon receipt of high-priority WebSocket alerts.

---

## 3. End-to-End Data Flow Sequence (Speaking Walkthrough)

During your presentation, guide the evaluation committee through this exact 9-step data flow sequence:

$$\text{Camera Ingestion} \xrightarrow{(1)} \text{OpenCV Capture} \xrightarrow{(2)} \text{Ingress Rotation} \xrightarrow{(3)} \text{Decoupled AI Buffer} \xrightarrow{(4)} \text{Interleaved AI Engine} \xrightarrow{(5)} \text{Threat Validation} \xrightarrow{(6)} \text{Dual Evidence Generation} \xrightarrow{(7)} \text{SQLite \& Disk Persistence} \xrightarrow{(8)} \text{WebSocket Broadcast} \xrightarrow{(9)} \text{React Operator Dashboard}$$

1. **Camera Ingestion:** Live video streams are acquired from Android IP Webcam devices over Wi-Fi / hotspot (CAM-01 to CAM-04) and the laptop webcam (CAM-05).
2. **OpenCV Capture:** Dedicated `RtspWorker` threads continuously capture frames at a measured **10.7 FPS** (stable Wi-Fi) or **1.2 FPS** (degraded link).
3. **Ingress Rotation:** The frame is rotated immediately upon receipt (`0°/90°/180°/270°`), ensuring that AI inference, SVG polygon coordinates, and saved evidence files are in identical upright alignment.
4. **Decoupled Buffer:** The rotated frame is stored in an atomic single-slot buffer (`_pending_ai`), preventing thread queue lag.
5. **Interleaved AI Engine:** The AI worker processes the latest frame. Person tracking runs on every frame; Fall detection and Fire detection run alternately on odd and even frames, maintaining a **4.5–5.0 FPS** inference cadence on an Intel Core i5 CPU.
6. **Threat Validation:** Raw detections undergo spatio-temporal confirmation ($N \ge 2$ consecutive frames) and duplicate deduplication. Normal pedestrians on Cameras 2–5 are filtered out to maintain zero false alarms.
7. **Dual Evidence Generation:** Upon threat confirmation, the system generates an annotated JPEG frame, a pristine raw JPEG frame, and an H.264 MP4 video recording from the circular buffer.
8. **Persistence:** The incident record is committed to `watchnet.db` (SQLite WAL mode), and media files are stored in the structured `data/evidence/` folders.
9. **Real-Time Notification:** The backend WebSocket hub broadcasts the alert payload asynchronously to the React frontend, triggering the synthesized Web Audio chime, updating live camera HUD overlays, and adding the event to the Incident History table.

---

## 4. Scope Matrix: Implemented vs. Planned / Future Scope

To ensure complete transparency and defend against over-claiming during your final-year project defense, the table below clearly delineates what is **fully implemented and verified** versus **planned future enhancements**:

| Architectural Component | Fully Implemented & Verified in WatchNet | Planned / Future Scope |
|:---|:---|:---|
| **Camera Ingestion** | • 5-channel multi-source live capture<br/>• Dynamic IP/port configuration<br/>• Android IP Webcam (MJPEG/HTTP)<br/>• Laptop webcam DirectShow / HTML5 push | • Pan-Tilt-Zoom (PTZ) hardware motor controls<br/>• Auto-discovery via ONVIF protocol |
| **Video Processing** | • Dedicated multi-threaded `RtspWorker`<br/>• Ingress matrix frame rotation (`cv2.rotate`)<br/>• Decoupled single-slot frame buffer<br/>• Circular in-memory pre-roll buffer | • Hardware-accelerated NVDEC video decoding on NVIDIA GPUs |
| **AI Threat Engine** | • YOLOv8n Person Tracking (`classes=[0]`)<br/>• Pretrained YOLOv8 Fire model evaluated on D-Fire dataset<br/>• YOLOv8n-Pose 17-keypoint fall detection ($\theta \ge 58^\circ$)<br/>• Ray-casting point-in-polygon zone geofencing<br/>• Interleaved CPU scheduler (4.5–5.0 FPS cadence) | • Custom on-premise fine-tuning on domain-specific datasets<br/>• Multi-GPU distributed inference cluster |
| **Incident & Evidence** | • Spatio-temporal multi-frame confirmation<br/>• Camera-specific false alarm suppression<br/>• Dual visual evidence (Annotated + Raw JPEG)<br/>• Synchronized H.264 MP4 video clip compilation<br/>• Cooldown deduplication | • Automated cloud backup (AWS S3 / Google Cloud Storage)<br/>• Digital cryptographic watermarking on evidence frames |
| **Backend & Persistence**| • FastAPI asynchronous web service<br/>• Real-time WebSocket notification hub<br/>• SQLite database with Write-Ahead Logging (WAL)<br/>• Bcrypt user authentication (`admin`, `operator`, `viewer`) | • SMS / Twilio and Email (SMTP) external gateway alerts<br/>• Enterprise PostgreSQL cluster migration |
| **Operator Console** | • 5-channel responsive live video grid<br/>• Interactive SVG polygon restricted-zone drawer<br/>• 1-Click dynamic camera frame rotation button<br/>• Live AI Telemetry status strip<br/>• Dual-evidence comparison modal & MP4 player<br/>• Synthesized Web Audio dual-tone alarm chime | • Native mobile application (Flutter / React Native)<br/>• Biometric facial identification overlay |

---

## 5. Defense Guide: Key Viva Voce Questions & Model Answers

### Q1: "Why did you separate the Capture Thread from the AI Worker Thread?"
> **Examiner Answer:**  
> *"In a naive single-threaded pipeline, running deep learning models takes 200 to 250 milliseconds per frame on CPU, which forces camera frame capture to throttle down to ~4 FPS. This causes TCP/UDP buffer overflows and severe stream lag on Android phone feeds. By implementing a decoupled architecture with an atomic single-slot buffer (`_pending_ai`), our capture thread runs at the native network frame rate (measured at 10.7 FPS on stable Wi-Fi), while the AI thread continuously pulls the freshest frame without any queue latency."*

### Q2: "How did you achieve a 4.5–5.0 FPS inference cadence on an Intel Core i5 CPU without a dedicated GPU?"
> **Examiner Answer:**  
> *"We employed two complementary optimizations:  
> 1. **Interleaved CPU Scheduling:** Instead of running YOLOv8n, YOLOv8-Pose, and Fire detection on every frame (which would require over 310 ms per frame), we run lightweight person tracking on every frame to maintain track IDs, while interleaving the heavier Pose model on odd frames and the Fire model on even frames.  
> 2. **PyTorch OpenMP Thread Limiting:** By setting `torch.set_num_threads(2)` and `cv2.setNumThreads(2)`, we prevented thread oversubscription and CPU core thrashing, which increased inference cadence from 1.1 FPS to 4.5–5.0 FPS on our standard Intel Core i5 laptop."*

### Q3: "How does WatchNet prevent false alarms from ordinary people walking in camera views?"
> **Examiner Answer:**  
> *"We enforce a strict Camera Assignment Matrix:  
> - **CAM-01** is dedicated exclusively to Person Presence alerts.  
> - **CAM-02 through CAM-05** monitor strictly for Fire, Fall, and Restricted-Zone Intrusion.  
> On Cameras 2 through 5, ordinary upright pedestrians are detected and tracked internally to render blue bounding boxes on the HUD and update the live telemetry strip (`AI Live: 1 Person Active · Perimeter Clear · Upright`), but they are explicitly blocked from creating security incidents unless they cross into an administrator-defined restricted zone or suffer a biomechanical fall."*

### Q4: "Why did you apply Ingress Frame Rotation in OpenCV rather than CSS rotation in the frontend?"
> **Examiner Answer:**  
> *"If rotation is applied in the frontend using CSS, the backend AI models and SVG coordinate systems remain misaligned. An operator clicking on the rotated screen would send polygon coordinates that do not correspond to the actual image orientation seen by YOLOv8. By applying `cv2.rotate` at the ingress point in OpenCV, the AI inference engine, the SVG polygon coordinates, the live video stream, and the saved disk evidence all share the exact same upright geometric coordinate space."*

### Q5: "What is your fire detection methodology and why is smoke detection excluded?"
> **Examiner Answer:**  
> *"Our fire detection uses a YOLOv8 model benchmarked on the D-Fire dataset, augmented with dual-spectrum chromatic validation in HSV and YCrCb color spaces to verify flame luminescence and prevent false positives from red clothing. Smoke detection was intentionally and permanently excluded because empirical testing demonstrated that smoke models produce unacceptable false alarm rates from kitchen steam, morning mist, and dust particles. For commercial installations, certified physical ionization or optical smoke alarms already exist; WatchNet focuses on visual flame, fall, and intrusion threats."*

---

## 6. Technology Stack & Empirical Verification Summary

| Component | Technology | Implementation Detail | Empirical Status |
|:---|:---|:---|:---:|
| **Language & Runtime** | Python 3.11.9 64-bit | Core backend and AI runtime | ✅ Verified |
| **Web Server Framework**| FastAPI 0.115 + Uvicorn | High-concurrency ASGI REST & WebSockets | ✅ Verified |
| **Computer Vision Engine**| OpenCV 4.10 (`cv2`) | Multi-threaded stream ingestion & rotation | ✅ Verified |
| **Object Detection** | Ultralytics YOLOv8n | Person tracking (`imgsz=480`, `classes=[0]`) | ✅ Verified |
| **Pose Estimation** | Ultralytics YOLOv8n-Pose | 17-keypoint skeletal analysis (`imgsz=640`) | ✅ Verified |
| **Fire Hazard Analysis** | YOLOv8 Fire Model | Evaluated on D-Fire dataset + chromatic check | ✅ Verified |
| **Relational Database** | SQLite 3 | WAL mode persistence (`data/watchnet.db`) | ✅ Verified |
| **Frontend Framework** | React 19 + Vite 8.3 | Single-page operator dashboard | ✅ Verified |
| **Styling Framework** | Tailwind CSS 3.4 | Dark-theme surveillance console styling | ✅ Verified |
| **Vector Geometry** | SVG DOM + Ray-Casting | Polygon restricted-zone configuration | ✅ Verified |
| **Audio Notification** | Web Audio API | Synthesized 880/659 Hz dual-frequency chime | ✅ Verified |
| **Stream Capture Rate** | OpenCV VideoCapture | Measured throughput across Wi-Fi links | ✅ **10.7 FPS** (Stable) / **1.2 FPS** (Degraded) |
| **AI Inference Cadence** | Interleaved Scheduler | Measured cadence on Intel Core i5 CPU | ✅ **4.5 – 5.0 FPS** |
