# Computer Vision Pipeline & Detection Equations

Technical specifications maintained under `Muhammad-Nihalpatel-Biradar`.

### 2026-07-23 — Phase 1 Milestone

Studied real-world surveillance terminology distinguishing general anomaly detection from targeted threat categories so o problem scope stays concrete for an engineering project.

### 2026-07-28 — Phase 1 Milestone

Reviewed the 2023 deep-learning video surveillance survey with the team to organize our initial literature notes around preprocessing, detection, tracking, and alerts.

### 2026-07-31 — Phase 1 Milestone

Summarized July planning discussions for our synopsis draft and noted open questions to verify during August literature study--especially CPU optimization and threat accuracy.

### 2026-08-06 — Phase 1 Milestone

Discussed feasibility of monitoring multiple rooms at once versus dedicating entrance cameras solely to person presence and corridor cameras to critical hazards.

### 2026-08-12 — Phase 2 Milestone

Evaluated CLIP zero-shot inference trade-offs one final time against dedicated YOLOv8 nano/pose/fire models and recommended dropping CLIP from our live loop due to CPU latency.

### 2026-08-18 — Phase 2 Milestone

Analyzed low-light indoor surveillance failure cases and noted CLAHE luminance normalization documentation in OpenCV for dim hallway feeds.

### 2026-08-24 — Phase 2 Milestone

Defined two-tier channel roles: Channel 1 handles entrance person presence strictly, freein Channels 2-5 for restricted zone, fall, and fire monitoring.

### 2026-08-29 — Phase 2 Milestone

Presented final Phase 2 Literature Survey and finalized technical direction to guide Prof. B. S. Malapur got approval to enter detailed System Design in September.

### 2026-09-03 — Phase 3 Milestone

Designed the decoupled capture loop and single-slot AI worker handoff architecture so live browser MJPEG feeds never freeze behind ~200 ms CPU inference passes.

### 2026-09-08 — Phase 3 Milestone

Drafted the UML Use Case Diagram across Admin, Operator, and Viewer roles plus Camera and SMS Gateway actors matching finalized RBAC permissions.

### 2026-09-12 — Phase 3 Milestone

Derived exact mathematical equations for torso lean angle (>= 58.0 deg), prone aspect ratio (>= 1.30 / 1.12), ankle clearance (<= 0.18h), foot anchor, and bright-core fire.

### 2026-09-19 — Phase 3 Milestone

Detailed the custom HSV luminous core check (V >= 232) and warm outer amber halo ratio formula (Equation 3.4) plus upper-torso person overlap exclusion.

### 2026-09-25 — Phase 3 Milestone

Prepared pre-coding environment verification checklist covering Python 3.11+, Ultralytics 8.3.55, OpenCV 4.10, and Node.js tools.

### 2026-09-29 — Phase 3 Milestone

Presented complete WatchNet Architecture, Algorithms 3.1-3.3, and Database/UML design dossier to guide Prof. B. S. Malapur for Phase 4 implementation go-ahead.

