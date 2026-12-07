# Muhammad Nihalpatel Biradar (2BA23CS057)

**Assigned Role:** Project Lead, System Integration, Computer Vision & Overall Technical Support  
**GitHub Branch:** `Muhammad-Nihalpatel-Biradar`  
**Project:** WatchNet: Intelligent Video Surveillance and Threat Detection System (2026–2027)  

---

## Chronological Engineering & Diary Log

- **2026-07-21 (Phase 1: Initial Planning and Project Selection):** Reviewed common safety blind spots in campus CCTV setups and listed visual hazards like restricted-area entry, sudden falls, and active fire that automated computer vision can help flag.
- **2026-07-25 (Phase 1: Initial Planning and Project Selection management):** Coordinated with teammates to draft our first measurable project objectives covering video ingestion, object/threat recognition, local alerting, evidence storage, and live monitoring.
- **2026-07-30 (Phase 1: Initial Planning and Project Selection):** Read the CLIP vision-language paper during initial exploratio to see if text prompts could help classify broader scene-level emergencies alongside object detection.
- **2026-08-03 (Phase 1: Initial Planning and Project Selection):** Reviewed the complete initial synopsis flow with the team from camera capture through detection, storage, and dashboard review ahead of first guide presentation.
- **2026-08-08 (Phase 1: Initial Planning and Project Selection):** Held Phase 1 review with the team and guide Prof. B. S. Malapur, confirming project direction, roles, and shifting focus toward deeper August literature & requirement study.
- **2026-08-10 (Phase 2: Literature Survey and Requirement Analysis):** Reviewed fire and smoke CNN surveillance research by Saponara et al. to understand how single-stage detectors handle flame recognition on indoor cameras.
- **2026-08-14 (Phase 2: Literature Survey and Requirement Analysis):** Investigated indoor perimeter intrusion studies highlighting why checking a person's ground-contact foot anchor prevents false alarms from leaning torsos.
- **2026-08-21 (Phase 2: Literature Survey and Requirement Analysis):** Studied CPU thread throttling behavior in PyTorch/OpenCV so running 4-5 feeds concurrently does not freeze the React portal.
- **2026-08-27 (Phase 2: Literature Survey and Requirement Analysis):** Reviewed the full literature survey and technical pivot away from generic CLIP prompts toward YOLOv8n + Pose + indoor Fire + geometric filters with teammates.
- **2026-08-31 (Phase 2: Literature Survey and Requirement Analysis):** Closed Phase 2 documentation and distributed detailed September System Design & architecture diagramming tasks across the team.
- **2026-09-01 (Phase 3: System Design and Updated Project Planning):** Drafted WatchNet's three-tier system architecture separating Presentation (React), Application (FastAPI + vision workers), and Storage (SQLite + clips + model weights).
- **2026-09-05 (Phase 3: System Design and Updated Project Planning):** Planned the multi-camera interleaved CPU scheduler keeping PyTorch and OpenCV capped at 2 threads while alternating Fire (384 px) and Pose (640 px) ticks.
- **2026-09-10 (Phase 3: System Design and Updated Project Planning):** Completed UML Activity (polygon validation) and State Transition diagrams (camera stream health, zone hysteresis, critical SMS episodes) ahead of design review.
- **2026-09-16 (Phase 3: System Design and Updated Project Planning):** Conducted mid-September Design Review with Prof. B. S. Malapur walked through decoupled capture, 3-tier isolation, and geometric false-positive gates.
- **2026-09-22 (Phase 3: System Design and Updated Project Planning):** Verified design consistency across all three core vision algorithms (Person/Fall/Zone/ Fire) and ring buffer math before October coding begins.
- **2026-09-28 (Phase 3: System Design and Updated Project Planning):** Conducted end-of-Phase-3 planning huddle finalizing individual October coding ownership and integration milestones across all four teammates.
- **2026-09-30 (Phase 3: System Design and Updated Project Planning):** Initialized the clean local project workspace, requirements baseline, and VS Code multi-root tasks preparing for October implementation.
- **2026-10-01 (Phase 4: Development and Implementation):** Set up the base WatchNet configuration settings loader and verified loading yolov8n.pt object detection weights cleanly on CPU.
- **2026-10-03 (Phase 4: Development and Implementation):** Implemented core detector wrapper running YOLOv8 frame inference and annotated/ clean snapshot saving utilities (save_evidence_frame, save_thumbnail).
- **2026-10-05 (Phase 4: Development and Implementation):** Built the initial sequential video processing pipeline to extract frames from uploaded clips, localize person boxes, and emit structured ThreatEvent items.
- **2026-10-06 (Phase 4: Development and Implementation):** Added OpenCV CLAHE low-light histogram normalization triggered automatically whenever average frame luma drops below 75.0.
- **2026-10-07 (Phase 4: Development and Implementation):** Trained and evaluated lightweight indoor fire/smoke YOLOv8n candidate weights (fire_smoke_yolov8n.pt) using curated flame clips and indoor negatives.
- **2026-10-08 (Phase 4: Development and Implementation):** Integrated yolov8n-pose.pt 17-keypoint skeletal estimation and began implementing torso inclination calculation (Eq. 3.1 inside threat engine.
- **2026-10-09 (Phase 4: Development and Implementation):** Added ankle-to-hip vertical clearance rule (ankle_y -hip_y <= 0.18h), aspect ratio gate (> 1.30), and 2-hit 4.0 s confirmation window to Fall Detection.
- **2026-10-10 (Phase 4: Development and Implementation):** Built restricted-zone polygon math using OpenCV pointPolygonTest evaluated strictly on the bottom-center foot anchor p_foot (Eq. 3.3).
- **2026-10-12 (Phase 4: Development and Implementation):** Added initial-inside suppression and > 6.0-pixel 3-frame exit hysteresis to Zone Intrusion so people starting inside a box must exit before triggering.
- **2026-10-13 (Phase 4: Development and Implementation):** Implemented luminous fire core verification filtering >= 14x14 px flame boxes using HSV Value (V >= 232), warm amber glow, and 3-hit 2.0 s spatial clustering.
- **2026-10-14 (Phase 4: Development and Implementation):** Tested experimental multi-threat models (firearm_yolov8n.pt, knife_yolov8n.pt, fight_yolov8n.pt) alongside core categories during exploratory trials.
- **2026-10-15 (Phase 4: Development and Implementation):** Reviewed first full prototype stack end-to-end ahead of repository milestone tagging and documented integration bugs across live capture and alerts.
- **2026-10-16 (Phase 4: Development and Implementation):** Worked on ingress orientation transformation (0/90/180/270 deg) right after reading frames so sideways phones produce clean full-resolution raw copies and 640-px frames.
- **2026-10-17 (Phase 4: Development and Implementation):** Created Windows launcher scripts (.bat and .ps1) and VS Code workspace configuration preparing clean independent WatchNet v1.0 packaging.
- **2026-10-19 (Phase 4: Development and Implementation):** Committed clean WatchNet v1.0 independent repository baseline (Initial commit), demo scripts, and enabled five-camera Live Monitoring slot management.
- **2026-10-22 (Phase 4: Development and Implementation):** Added person presence filtering geometry on Camera 1 (>= 24x42 px, aspect >= 0.45, 2 consistent tracked hits) plus periodic 90-degree sideways probe fallback.
- **2026-10-23 (Phase 4: Development and Implementation):** Integrated detect_persons_smart pipeline telemetry builder updating active_persons, zone_state, pose_state, fire_state, and summary strings cleanly.
- **2026-10-24 (Phase 4: Development and Implementation):** Refined close-up seated webcam rejection (bottom 7% frame edge check when hips missing) and mild bending rejection (head above shoulders at angle < 68 deg).
- **2026-10-26 (Phase 4: Development and Implementation):** Stabilized threat_engine around core verified threats (Person, Zone Intrusion, Fall Detection, Fire Hazard), muting noisy experimental weapon/fight/ smoke flags by default, and decoupled zone from fall state.
- **2026-10-26 (Phase 4: Development and Implementation):** Stabilized threat_engine around core verified threats (Person, Zone Intrusion, Fall Detection, Fire Hazard), muting noisy experimental weapon/fight/ smoke flags by default, and decoupled zone from fall state.
- **2026-10-27 (Phase 4: Development and Implementation):** Upgraded live architecture to decoupled capture thread + single-slot AI worker handoff (_pending_ai), verified camera-specific polygon rules, and stabilized 5-camera monitoring.
- **2026-10-28 (Phase 4: Development and Implementation):** Benchmarked baseline vs optimized interleaved AI inference (384 px fire / 640 px pose alternating ticks) with torch.set_num_threads(2) across 5 streams.
- **2026-10-29 (Phase 4: Development and Implementation):** Refined Channel 1 periodic 90-degree orientation probe recovery alongside ingress 0-270 deg frame rotation and updated HUD bounding annotations.
- **2026-10-30 (Phase 4: Development and Implementation):** Completed end-of-October camera stream rotation, inference optimization, live AI telemetry, and core threat verification milestone commit.
- **2026-10-31 (Phase 4: Development and Implementation):** Closed Phase 4 implementation and mapped November's Phase 5 Integration, Testing, and Refinement plan (TC-01-TC-09 and live 5-camera trials).
- **2026-11-02 (Phase 5: Integration, Testing and Refinement):** Started end-to-end integration tests across all 5 channels comparing live Threat Detection Engine outputs against React WebSocket updates.
- **2026-11-04 (Phase 5: Integration, Testing and Refinement):** Tested TC-05 and TC-06 skeletal fall detection scenari on Channel 2 and Channel 5, checking standing bends and seated laptop close-ups.
- **2026-11-06 (Phase 5: Integration, Testing and Refinement):** Verified TC-08 indoor luminous fire detection against orange t-shirts, warm walls, and real open flames standing beside people.
- **2026-11-09 (Phase 5: Integration, Testing and Refinement):** Prepared full five-camera live indoor test bench (CAM-01 through CAM-04 Android smartphones on Wi-Fi + CAM-05 built-in laptop webcam).
- **2026-11-11 (Phase 5: Integration, Testing and Refinement):** Ran sustained live multi-camera trials across entrance Channel 1 and hallway Channel 2, observing person tracking, zone crossing, and fall checks.
- **2026-11-12 (Phase 5: Integration, Testing and Refinement):** Conducted live fire & multi-threat trials on Channel 2 and tested Channels 3, 4, and 5 concurrently to confirm system stability without crashes.
- **2026-11-14 (Phase 5: Integration, Testing and Refinement):** Analyzed confidence distributions across all 146 li detections (70.4% combined mean: Person 68.7%, Fire 74.7%, Zone 67.6%, Fall 73.5%).
- **2026-11-17 (Phase 5: Integration, Testing and Refinement):** Refined repository packaging notes (HOW_TO_RUN_ON_ANOTHER_LAPTOP.md and conducted full clean-boot launch test from .bat script.
- **2026-11-19 (Phase 5: Integration, Testing and Refinement):** Reviewed guide feedback from Nov 18 review and added final telemetry summary polish (summary_text) and diagnostic clarity tweaks.
- **2026-11-21 (Phase 5: Integration, Testing and Refinement):** Reviewed codebase cleanliness across vision, backend, DB, and frontend modules, locking final code state prior to documentation phase.
- **2026-11-23 (Phase 5: Integration, Testing and Refinement):** Created crisp grayscale architectural, decoupled pipeline, multi-camera scheduler, ER, DFD (Level 0/1), and UML diagrams tailored to final code.
- **2026-11-26 (Phase 5: Integration, Testing and Refinement):** Ran final pre-closure verification run on frozen codebase and tagged distributable project archive safely before report week.
- **2026-11-30 (Phase 5: Integration, Testing and Refinement):** Closed software development Phase 5 completely, finalized report outline across all 6 chapters + references, and allocated Dec 1-7 documentation tasks.
- **2026-12-01 (Phase 6: Project Report Preparation and Finalization):** Drafted Chapter 1 (Introduction, Problem Statement, Need, Objectives, Scope Table 1.1, Applications) and Chapter 2 (Literature Survey & Table 2.1-2.2) in clear student academic prose.
- **2026-12-02 (Phase 6: Project Report Preparation and Finalization):** Wrote Chapter 3 (Proposed System Architecture, Thread Scheduling, Methodology, Equations 3.1-3.5, and Algorithms 3.1-3.3) and refined architecture diagrams for legibility.
- **2026-12-03 (Phase 6: Project Report Preparation and Finalization):** Drafted Chapter 6 (Conclusion, Limitations, Future Scope), Abstract + Keywords, and aligned all 13 IEEE References ([1]-[13]) strictly in order of first appearance.
- **2026-12-04 (Phase 6: Project Report Preparation and Finalization):** Presented complete draft WatchNet project report to Prof. B. S. Malapur for coordinator-format review covering chapter sequence, diagram size, and body page length.
- **2026-12-05 (Phase 6: Project Report Preparation and Finalization):** Performed full page-by-page proofread across all chapters, caught minor wording discrepancy in Chapter 6 limitations list (four boundaries), and verified technical accuracy.
- **2026-12-07 (Phase 6: Project Report Preparation and Finalization):** Submitted final print-ready PDF (62 pages: 11 preliminary + 51 body pages) and editable DOCX WatchNet Major Project Report for guide sign-off and final spiral/hardbound submission prep.
