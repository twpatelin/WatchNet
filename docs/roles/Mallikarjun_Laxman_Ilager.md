# Mallikarjun Laxman Ilager (2BA23CS053)

**Assigned Role:** Frontend, Dashboard & UI/UX  
**GitHub Branch:** `Mallikarjun-Laxman-Ilager`  
**Project:** WatchNet: Intelligent Video Surveillance and Threat Detection System (2026–2027)  

---

## Chronological Engineering & Diary Log

- **2026-07-21 (Phase 1: Initial Planning and Project Selection):** Explored existing CCTV monitoring screens and sketched a rough layout of operator views needed on a web dashboard, including live camera tiles and an incident history list.
- **2026-07-25 (Phase 1: Initial Planning and Project Selection management):** Listed UI elements needed to match the objectives: start/sto monitoring buttons per feed, live confidence overlays, and a modal to inspect captured evidence.
- **2026-07-30 (Phase 1: Initial Planning and Project Selection):** Checked how operators prefer seeing clear threat badges (such as Fall Detected, Fire Hazard, or Zone Intrusion) rather than raw technical similarity numbers.
- **2026-08-03 (Phase 1: Initial Planning and Project Selection):** Reviewed React state management and proxy setup concepts needed so local development does not run into CORS errors against FastAPI.
- **2026-08-08 (Phase 1: Initial Planning and Project Selection):** Consolidated Phase 1 UI/UX notes and documented planned operator dashboard screens before transitioning to requirement analysis.
- **2026-08-10 (Phase 2: Literature Survey and Requirement Analysis):** Studied responsive dashboard grid behavior for showing multiple live feeds cleanly without freezing when one feed drops offline.
- **2026-08-14 (Phase 2: Literature Survey and Requirement Analysis):** Prepared requirement notes for interactive camera rotation controls (0-, 90-, 180-, 270-) fix sideways mounted smartphones right from the browser.
- **2026-08-21 (Phase 2: Literature Survey and Requirement Analysis):** Planned UI controls to switch cleanly between Operational Incidents and Archived/Legacy Audit tabs inside the Incidents page.
- **2026-08-27 (Phase 2: Literature Survey and Requirement Analysis):** Verified Tailwind CSS + Vite + Axios integration strategy and documented frontend requirements clearly.
- **2026-08-31 (Phase 2: Literature Survey and Requirement Analysis):** Prepared component hierarchy notes for React frontend architecture planning starting September 1.
- **2026-09-01 (Phase 3: System Design and Updated Project Planning):** Mapped overall React application routing covering LoginPage, Security Overview Dashboard, Live Monitoring console, Incident History, and Settings views.
- **2026-09-05 (Phase 3: System Design and Updated Project Planning):** Designed the Security Overview Dashboard KPI layout showing total live events, active camera count, category distribution bars, and recent critical alerts.
- **2026-09-10 (Phase 3: System Design and Updated Project Planning):** Reviewed Critical SMS Alert modal design allowing any logged-in user to configure their mobile number while explaining when Normal/ Warning stays quiet.
- **2026-09-16 (Phase 3: System Design and Updated Project Planning):** Noted guide feedback to display clear active zone polygons and track trajectories on live snapshots and Monitoring cards.
- **2026-09-22 (Phase 3: System Design and Updated Project Planning):** Verified React Axios interceptor pattern cleanly attaching stored JWT tokens and gracefully logging out on HTTP 401 expiry responses.
- **2026-09-28 (Phase 3: System Design and Updated Project Planning):** Confirmed React component ownership (LoginPage, Dashboard, LiveMonitor, IncidentList, VideoManager) ready for October build.
- **2026-09-30 (Phase 3: System Design and Updated Project Planning):** Initialized the Vite + React + Tailwind frontend scaffold and verified clean hot-reload rendering on port 5173.
- **2026-10-01 (Phase 4: Development and Implementation):** Configured vite.config.js local proxy forwarding /api, / evidence, and /thumbnails to port 8000 alongside the base Axios client.
- **2026-10-03 (Phase 4: Development and Implementation):** Implemented AuthContext and LoginPage UI with working form submission, stored token persistence, and quick demo account sign-in cards.
- **2026-10-05 (Phase 4: Development and Implementation):** benchmark uploads never pollute live counts. Built the VideoManager offline analysis page allowing Admins/Operators to upload sample test clips and track processing status.
- **2026-10-06 (Phase 4: Development and Implementation):** Built Dashboard KPI overview page fetching real /api/ incidents/stats metrics, severi counters, and recent critical alerts.
- **2026-10-07 (Phase 4: Development and Implementation):** Built IncidentList page displaying paginated detection history (20 rows/page), thumbnails, severity pills, and Operational/Archived tabs.
- **2026-10-08 (Phase 4: Development and Implementation):** Implemented the three-tab Incident Playback Modal (Annotated JPEG, Raw Frame, MP4/WebM Video player) with direct file download buttons.
- **2026-10-09 (Phase 4: Development and Implementation):** Started building LiveMonitor 5-camera UI grid supporting Start/Stop buttons, status badges (STANDBY, STREAMING, OFFLINE), and live MJPEG image feeds.
- **2026-10-10 (Phase 4: Development and Implementation):** Implemented interactive SVG Draw Zone overlay on Camera 2-5 live cards using normalized 1000 x 1000 coordinates synced with ResizeObserver.
- **2026-10-12 (Phase 4: Development and Implementation):** Added top navigation red alert counter badge (Incidents) and Mute/Unmute Audio Alarm toggle button in the header bar
- **2026-10-13 (Phase 4: Development and Implementation):** suppression logic inside notification handlers. Implemented System Settings & Critical SMS Alerts page + quick Add SMS Phone modal dialog showing Green/Yellow/ Red alert thresholds.
- **2026-10-14 (Phase 4: Development and Implementation):** Wired WebSocket client listeners inside LiveMonitor cards displaying live RECENT AI DETECTIONS entries and red critical alert banners.
- **2026-10-15 (Phase 4: Development and Implementation):** Added two-tone Web Audio siren chime hook on Critical threat alerts and tested mute state persistence.
- **2026-10-16 (Phase 4: Development and Implementation):** Added inline clockwise rotate button (0--> 90--> 180--> 270-) cleanly onto every Live Monitoring camera card header.
- **2026-10-17 (Phase 4: Development and Implementation):** Polished WatchNet branding header, card shadows, and responsive grid spacing across all five dashboard pages.
- **2026-10-19 (Phase 4: Development and Implementation):** Expanded LiveMonitor UI card grid cleanly displaying configured slots 1-5 with standby state and camera edit triggers.
- **2026-10-22 (Phase 4: Development and Implementation):** Updated WATCHNET-CAM-01 UI card badges explicitly marking PERSON ONLY alongside Tracking & Cooldown Active.
- **2026-10-23 (Phase 4: Development and Implementation):** (suppressed) instead of spamming external gateways. Added live FPS badge (e.g., STREAMING 23.3 FPS) and summary telemetry footer bar directly under each streaming camera card.
- **2026-10-24 (Phase 4: Development and Implementation):** Refined Incident Evidence modal UX so thumbnail clicks load instant annotated frames and offer raw/video toggle tabs cleanly.
- **2026-10-26 (Phase 4: Development and Implementation):** Fixed ReferenceError: triggerSiren runtime crash and added LiveErrorBoundary error containment around Live Monitoring cards plus SVG normalized polygon Draw Zone fixes.
- **2026-10-27 (Phase 4: Development and Implementation):** SMS episode state transitions under rapid triggers. Tested multi-camera live grid with simultaneous Android streams + webcam card, confirming warning vs critical banner color states.
- **2026-10-28 (Phase 4: Development and Implementation):** Tested browser WebSocket update smoothness during simultaneous 5-camera previews and trimmed excess console warnings.
- **2026-10-29 (Phase 4: Development and Implementation):** Polished rotation toggle feedback pill and updated Draw Zone toolbar UX inside LiveMonitor cards.
- **2026-10-30 (Phase 4: Development and Implementation):** Built production static bundle test (npm run build) verifying zero Vite bundling errors ahead of November testing.
- **2026-10-31 (Phase 4: Development and Implementation):** D-Fire checks, evidence retention, and SMS logs. Verified UI screenshot checklist and prepared clean portal views for November multi-phone demonstration trials.
- **2026-11-03 (Phase 5: Integration, Testing and Refinement):** Refined Live Monitoring card status badges and verified 90-/180-/270-rotation button persistence across browser page reloads.
- **2026-11-05 (Phase 5: Integration, Testing and Refinement):** Polished interactive 4-vertex SVG Draw Zone canvas labels (4 vertices -Ready to Save) and polygon edge validation feedback banner.
- **2026-11-07 (Phase 5: Integration, Testing and Refinement):** Verified Video tab inside Incident Detail Modal plus Delete All Clips confirmation dialog behavior cleanly updating storage budget gauge.
- **2026-11-09 (Phase 5: Integration, Testing and Refinement):** camera operational trials after Deepavali. Tested simultaneous 5-camera live UI grid rendering (CAM-01..CAM-05), confirming 23+ FPS smooth display on Channel 1 card.
- **2026-11-12 (Phase 5: Integration, Testing and Refinement):** Verified LiveErrorBoundary isolation during intentional phone stream interruption and confirmed clean OFFLINE -> STREAMING badge transitions.
- **2026-11-14 (Phase 5: Integration, Testing and Refinement):** Captured authentic high-resolution UI screenshots of Sign-In, Overview Dashboard, Live Monitoring console (23.3 FPS & 29.3 FPS fall+zone), Incident Log, and SMS Settings.
- **2026-11-17 (Phase 5: Integration, Testing and Refinement):** Verified UI layout and responsive browser behavior on a second laptop viewport (1366x768 and 1920x1080).
- **2026-11-19 (Phase 5: Integration, Testing and Refinement):** Re-captured high-contrast React Live Monitoring card screenshots clearly showing Channel 2 Critical Fall banner plus 4-vertex polygon overlay.
- **2026-11-21 (Phase 5: Integration, Testing and Refinement):** live records). Organized final verified UI screenshots and evidence detection stills mapped by chapter section for final repor
- **2026-11-24 (Phase 5: Integration, Testing and Refinement):** Checked visual consistency across all UI demo figures (Sign-In, Dashboard, Live Monitoring, Incidents, Settings) ahead of final demo.
- **2026-11-26 (Phase 5: Integration, Testing and Refinement):** Verified production frontend build and backed up high-res dashboard & live monitoring screenshot assets.
- **2026-11-30 (Phase 5: Integration, Testing and Refinement):** Organized preliminary page templates (Cover, Certificate, Declaration, Acknowledgement, Abstract, TOC/LOF/LOT styles) ready for December 1.
- **2026-12-01 (Phase 6: Project Report Preparation and Finalization):** Built base BEC report layout template enforcing A4 margins (1.25 in left, 1.00 in right), double black preliminary borders, and maroon header/ footer rules.
- **2026-12-02 (Phase 6: Project Report Preparation and Finalization):** Wrote Chapter 4.3.6-4.3.7 on the React 19 UI portal and offline uploaded video mode, and placed all real detection and portal interface snapshots (Figs. 4.1-5.11).
- **2026-12-03 (Phase 6: Project Report Preparation and Finalization):** Compiled first full report buil in .docx and .pdf formats and inspected preliminary Certificate, Declaration, Acknowledgement, TOC, LOF, and LOT pages.
- **2026-12-04 (Phase 6: Project Report Preparation and Finalization):** Adjusted CSS/Word spacing (Times New Roman 12pt, 1.5 line spacing, figure margins) and fixed bottom-orphan table caption pagination glitches (Tables 3.4 and 4.5).
- **2026-12-05 (Phase 6: Project Report Preparation and Finalization):** Visually verified rendered PDF preview PNGs across Cover, Abstract, TOC (II-III), LOF (IV-V), LOT (VI), Architecture diagrams, Live UI screenshots, and References.
- **2026-12-07 (Phase 6: Project Report Preparation and Finalization):** Finalized presentation readiness notes matching the finished project report UI visuals and completed final portal diary records.

### Final Repository Verification
- Verified white-theme Dashboard, 5-camera LiveMonitor, EvidenceManager, SettingsPage, and final PDF report assets.
