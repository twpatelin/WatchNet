# Ishwar Bhimappa Talawar (2BA23CS041)

**Assigned Role:** Backend Integration, API Development & System Support  
**GitHub Branch:** `Ishwar-B-Talawar`  
**Project:** WatchNet: Intelligent Video Surveillance and Threat Detection System (2026–2027)  

---

## Chronological Engineering & Diary Log

- **2026-07-21 (Phase 1: Initial Planning and Project Selection):** Discussed final-year major project domains with the team and evaluated whether local web-server video processing fits better than hardware-heavy IoT sensor kits.
- **2026-07-25 (Phase 1: Initial Planning and Project Selection management):** Checked how object-based hazards and human-posture events translate into separate backend analysis steps and API status responses.
- **2026-07-30 (Phase 1: Initial Planning and Project Selection):** Looked at runtime memory and startup costs of pairing multiple AI models inside one Python backend when running on an 8 GB to 16 GB RAM laptop.
- **2026-08-03 (Phase 1: Initial Planning and Project Selection):** Checked OpenCV Python VideoCapture examples on local files and webcams to confirm basic cross-platform capture APIs.
- **2026-08-08 (Phase 1: Initial Planning and Project Selection):** Finalized my Backend & API preparation checklist for Phase 2 covering FastAPI streaming behavior, auth security, and camera URL probing.
- **2026-08-10 (Phase 2: Literature Survey and Requirement Analysis):** Researched Python background threading and asyncio task coordination in FastAPI for ingesting multiple video feeds without blocking HTTP APIs.
- **2026-08-14 (Phase 2: Literature Survey and Requirement Analysis):** Documented non-functional performance requirements targeting smooth 20+ FPS MJPEG preview video while asynchronous AI runs independently.
- **2026-08-21 (Phase 2: Literature Survey and Requirement Analysis):** Specified multi-camera discovery requirements using parallel worker probing across the local subnet so phones are detected automatically.
- **2026-08-27 (Phase 2: Literature Survey and Requirement Analysis):** Checked all backend library dependencies (fastapi, uvicorn, PyJWT, bcrypt, opencv-python-headless, ultralytics) f clean pip installation.
- **2026-08-31 (Phase 2: Literature Survey and Requirement Analysis):** Reviewed upcoming September API, URL normalization, and thread lifecycle design deliverables ahead of Phase 3 start.
- **2026-09-01 (Phase 3: System Design and Updated Project Planning):** Designed the backend URL normalization flow to resolve bare phone IP inputs into candidate HTTP MJPEG and RTSP stream endpoints on ports 8080 and 4747.
- **2026-09-05 (Phase 3: System Design and Updated Project Planning):** Specified authentication dependency helpers using bcrypt password hashing and HS256 JWT tokens with 720-minute expiry across protected endpoints.
- **2026-09-10 (Phase 3: System Design and Updated Project Planning):** Reviewed uploaded offline video processing route design so pre-recorded videos use the same Threat Detection Engine cleanly marked as uploaded provenance.
- **2026-09-16 (Phase 3: System Design and Updated Project Planning):** Discussed guide suggestion for automated sideways fallback probing and outlined how Channel 1 detect_persons_smart can alternate 90-degree probe tests.
- **2026-09-22 (Phase 3: System Design and Updated Project Planning):** Drafted .env.example template specifying all WATCHNET_* runtime variables (ports, thresholds, model paths, ring seconds, SMS provider keys).
- **2026-09-28 (Phase 3: System Design and Updated Project Planning):** Verified exact Python module responsibilities for auth, live camera endpoints, evidence downloads, and SMS gateway async calls.
- **2026-09-30 (Phase 3: System Design and Updated Project Planning):** Tested virtual environment creation and verified fastapi, uvicorn, PyJWT, bcrypt, ultralytics, and opencv-python-headless imports locally.
- **2026-10-01 (Phase 4: Development and Implementation):** Built the FastAPI main application entry point, health endpoint (/api/health), and CORS/static setup hooks on port 8000.
- **2026-10-03 (Phase 4: Development and Implementation):** Implemented authentication module and /api/auth/login & / register routes using bcrypt credential hashing and 720-min HS256 JWT tokens.
- **2026-10-05 (Phase 4: Development and Implementation):** Implemented /api/videos upload/listing routes and background task execution so uploaded footage processes cleanly into database records.
- **2026-10-06 (Phase 4: Development and Implementation):** Implemented /api/incidents query/filtering, /stats aggregation, /ack incident acknowledgement, and / evidence snapshot streaming endpoints.
- **2026-10-07 (Phase 4: Development and Implementation):** Started building live camera slot persistence endpoints (/ap live/cameras) managing slots CAM01 through CAM05.
- **2026-10-08 (Phase 4: Development and Implementation):** Built multipart MJPEG video broadcast route (/api/live/ cameras/{cam}/stream) and snapshot fallback endpoint cleanly serving live camera bytes.
- **2026-10-09 (Phase 4: Development and Implementation):** Built normalize_stream_url endpoint generator and HTML stream tag scraper supporting Android IP Webcam and WebCap URLs cleanly.
- **2026-10-10 (Phase 4: Development and Implementation):** Implemented 30-worker LAN subnet scanner (/api/live/ discover) probing port 8080/4747 smartphone cameras within ~0.25 s per IP host.
- **2026-10-12 (Phase 4: Development and Implementation):** Added backend polygon geometric validation (PUT /api/ live/cameras/{cam}/zone) blocking zero-area or self-intersecting polygons.
- **2026-10-13 (Phase 4: Development and Implementation):** Added /api/auth/me/mobile endpoint saving user alert phone numbers cleanly in SQLite and refreshing local profile payloads.
- **2026-10-14 (Phase 4: Development and Implementation):** Integrated WebSocket real-time alert broadcaster (/api/live/ cameras/{cam}/ws) pushing live detection telemetry, video clip updates, and SMS statuses.
- **2026-10-15 (Phase 4: Development and Implementation):** Built Fast2SMS Quick/DLT and Twilio non-blocking HTTPS alert sender (8.0 s timeout) wired asynchronously after Critical SQLite commit.
- **2026-10-16 (Phase 4: Development and Implementation):** Added /api/live/cameras/ {cam}/rotate endpoint persisting saved camera orientation to SQLite without dropping active monitor configuration.
- **2026-10-17 (Phase 4: Development and Implementation):** Refined live channel startup/ shutdown lifecycle hooks so built-in webcam handles release cleanly when Channel 5 stops.
- **2026-10-19 (Phase 4: Development and Implementation):** Updated FastAPI live camera registry routes supporting up t 5 configurable slots (WATCHNET-CAM-01 through WATCHNET-CAM-05).
- **2026-10-22 (Phase 4: Development and Implementation):** Fixed stale live stream buffer recovery by closing and recreating OpenCV captures cleanly after 30 failed frame reads with a 3.0 s delay.
- **2026-10-23 (Phase 4: Development and Implementation):** Verified /api/notifications/sms/ status and /test routes with RBAC checks ensuring only Admin can trigger test SMS dispatches.
- **2026-10-24 (Phase 4: Development and Implementation):** Enhanced PowerShell one-click startup launcher and verified VS Code workspace task integration paths across Windows paths.
- **2026-10-26 (Phase 4: Development and Implementation):** Debugged and fixed live vs uploaded fire inference synchronization and connected dual notification dispatch across WebSocket and SMS.
- **2026-10-27 (Phase 4: Development and Implementation):** Integrated WebCap/Android phone stream stabilization in LiveStreamManager, fixed live zone reset behavior, and verified telemetry updates.
- **2026-10-28 (Phase 4: Development and Implementation):** Added diagnostic telemetry endpoint reporting stream FPS, AI latency (ms), and current thread health across Channels 1-5.
- **2026-10-29 (Phase 4: Development and Implementation):** Hardened evidence path security and camera start/stop race locks preventing duplicate worker threads per channel slot.
- **2026-10-30 (Phase 4: Development and Implementation):** Verified API startup, Vite proxy, and one-click .bat/.ps1 launch flow cleanly on a fresh Windows test run.
- **2026-10-31 (Phase 4: Development and Implementation):** Reviewed all REST, MJPEG, and WebSocket handlers for edge-case exception logging before November system-wide testing.
- **2026-11-02 (Phase 5: Integration, Testing and Refinement):** Verified FastAPI startup lifespan cleanup and tested concurrent live MJPEG + REST requests under SQLite WAL mode.
- **2026-11-05 (Phase 5: Integration, Testing and Refinement):** Verified backend /api/live/ cameras/{cam}/zone rejection when submitting twisted self-intersecting bow-tie polygons (HTTP 422).
- **2026-11-09 (Phase 5: Integration, Testing and Refinement):** Verified 30-worker LAN discovery scan detects all four active phones automatically and saves their stream links into cameras table.
- **2026-11-11 (Phase 5: Integration, Testing and Refinement):** Monitored FastAPI Uvicorn server logs during extended multi-phone trials to catch any socket leaks or MJPEG disconnect exceptions.
- **2026-11-13 (Phase 5: Integration, Testing and Refinement):** Verified verify_live_api.py covering auth tokens, camera configuration updates, rotation zone save, and incident acknowledge responses.
- **2026-11-16 (Phase 5: Integration, Testing and Refinement):** Verified Fast2SMS dry-run log consistency across 5 audited critical records (#259, 260, 263, 264, 271) and tested .env SMS flag toggles.
- **2026-11-17 (Phase 5: Integration, Testing and Refinement):** Verified clean fresh virtual environment setup steps (requirements.txt) so WatchNet boots cleanly on a second test laptop.
- **2026-11-19 (Phase 5: Integration, Testing and Refinement):** Cleaned unused legacy debug routes and double-checked requirements.txt and .env.example consistency.
- **2026-11-21 (Phase 5: Integration, Testing and Refinement):** Consolidated REST/ WebSocket endpoint documentation table (Table 4.2) matching every active FastAPI route verbatim.
- **2026-11-24 (Phase 5: Integration, Testing and Refinement):** Conducted final backend sanity check on clean Windows startup script and confirmed zero lingering temporary files.
- **2026-11-26 (Phase 5: Integration, Testing and Refinement):** Verified clean repo packaging excludes bloated cache/log noise while preserving runnable scripts and weights.
- **2026-11-30 (Phase 5: Integration, Testing and Refinement):** Compiled final backend configuration tables and stream acquisition notes ready to assemble Chapter 4.
- **2026-12-01 (Phase 6: Project Report Preparation and Finalization):** Drafted Chapter 3 Hardware & Software Requirement specifications (Tables 3.2-3.3) and began writing Chapter 4 sections 4.1-4.2 on setup and stream acquisition.
- **2026-12-02 (Phase 6: Project Report Preparation and Finalization):** Drafted Chapter 4 sections 4.3.1-4.3.5 covering channel role separation, FastAPI RBAC services, REST/WS API reference table (Table 4.2), an integration flow (4.4).
- **2026-12-03 (Phase 6: Project Report Preparation and Finalization):** Reviewed all Chapter 3 & Chapter 4 code listings (Listings 4.1-4.4) and verified software acronyms list (36 acronyms alphabetically ordered).
- **2026-12-04 (Phase 6: Project Report Preparation and Finalization):** Updated Chapter 3 DFD data store notes (D1-D4) and Chapter 4 negative-test securit discussion per guide clarity feedback.
- **2026-12-05 (Phase 6: Project Report Preparation and Finalization):** Verified exact IEEE citation sequence [1]-[13], margin dimensions (L >= 1.25 in, R >= 1.00 in), and font consistency (Times New Roman & Consolas only).
- **2026-12-07 (Phase 6: Project Report Preparation and Finalization):** Cross-checked printed PDF margins, chapter headers/ footers, and team USN/ signature blocks on Certificate and Declaration pages prior to final printing.
