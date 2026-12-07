# Kanteppagouda S Patil (2BA23CS042)

**Assigned Role:** Database, Alerts, Testing & Integration Support  
**GitHub Branch:** `Kanteppagouda-S-Patil`  
**Project:** WatchNet: Intelligent Video Surveillance and Threat Detection System (2026–2027)  

---

## Chronological Engineering & Diary Log

- **2026-07-21 (Phase 1: Initial Planning and Project Selection):** Looked at what structured records an automated surveillance log needs--such as detection category, timestamp, severity, confidence, and saved snapshot path--so later testing can verify alerts cleanly.
- **2026-07-25 (Phase 1: Initial Planning and Project Selection management):** Converted team objectives into a preliminary database and alert verification checklist covering event logging, duplicate alert suppression, an evidence verification.
- **2026-07-30 (Phase 1: Initial Planning and Project Selection):** Evaluated how scene-level similarity scores vs discrete threat labels affect alert logging and false-alarm rates in an operational database.
- **2026-08-03 (Phase 1: Initial Planning and Project Selection):** Looked at SQLite connection behavior under concurrent reads and writes since live workers will insert alerts whil the dashboard queries stats.
- **2026-08-08 (Phase 1: Initial Planning and Project Selection):** Finalized Database, Alerts & Testing preparation tasks focusing on SQLite WAL evaluation, false-positive scenarios, and evidence lifecycle.
- **2026-08-10 (Phase 2: Literature Survey and Requirement Analysis):** Analyzed SQLite Write-Ahead Logging (WAL) mode documentation to ensure dashboard reads stay responsive while worker threads log new incidents.
- **2026-08-14 (Phase 2: Literature Survey and Requirement Analysis):** Listed SQLite WAL reliability requirements including clean startup recovery of incomplete clips and separation of operational vs uploaded test incidents.
- **2026-08-21 (Phase 2: Literature Survey and Requirement Analysis):** Reviewed historical vs live incident separation rules so offline uploaded test videos ar clearly tagged and excluded from live security KPIs.
- **2026-08-27 (Phase 2: Literature Survey and Requirement Analysis):** Reviewed database schema and alert cooldown requirements alongside the finalized SRS document.
- **2026-08-31 (Phase 2: Literature Survey and Requirement Analysis):** Prepared ER schema notation templates and test-matrix guidelines for September design phase.
- **2026-09-01 (Phase 3: System Design and Updated Project Planning):** Started designing the SQLite WAL Entity-Relationship diagram linking users, cameras, uploaded videos, and incidents with clean foreign keys.
- **2026-09-05 (Phase 3: System Design and Updated Project Planning):** Planned severity classification bands mapping detection confidence and threat type to Medium (>= 0.50), High (>= 0.70), and Critical (>= 0.85, Fall, or Severe Fire).
- **2026-09-10 (Phase 3: System Design and Updated Project Planning):** Designed Indian (+91) and E.164 mobile number sanitizer and masking formatter (+91------5239) for the SMS log table.
- **2026-09-16 (Phase 3: System Design and Updated Project Planning):** Reviewed test validation plan with guide, adding explicit false-positive immunity audit tags inside the incident schema.
- **2026-09-22 (Phase 3: System Design and Updated Project Planning):** Checked SQLite seed user design cleanly initializing demo Admin, Operator, and Viewer accounts with salted bcrypt password hashes.
- **2026-09-28 (Phase 3: System Design and Updated Project Planning):** Confirmed SQLite table DDL script details, clip recorder r design, and TC-01..TC-09 test setup tasks.
- **2026-09-30 (Phase 3: System Design and Updated Project Planning):** Verified empty SQLite WAL bootstrap database creation locally on Windows and confirmed WAL -wal/-shm journaling works.
- **2026-10-01 (Phase 4: Development and Implementation):** Implemented core SQLite WAL schema initialization creating users, cameras, videos incidents, audit_log, sms_notifications, and critical_alert_state tables.
- **2026-10-03 (Phase 4: Development and Implementation):** Added demo user auto-seeding (Admin, Operator, Viewer) and verified database login queries and audit log event inserts.
- **2026-10-05 (Phase 4: Development and Implementation):** Added provenance tagging (source = uploaded vs live) on videos and incidents inserts so
- **2026-10-06 (Phase 4: Development and Implementation):** Implemented canonical directory containment check on file access endpoints returning HTTP 403 on malformed traversal paths.
- **2026-10-07 (Phase 4: Development and Implementation):** Implemented initial EventVideoRecorder class managing per-camera frame deques for circular 3.5-second pre-event buffering.
- **2026-10-08 (Phase 4: Development and Implementation):** Added 2-worker background thread pool to EventVideoRecorder writing post-trigger 4.5 s frames with H.264 -> MP4V -> VP80 fallback.
- **2026-10-09 (Phase 4: Development and Implementation):** Built the >= 2048 MB automatic clip pruning cleanup routine trimming oldest evidence videos down to 85% budget safely.
- **2026-10-10 (Phase 4: Development and Implementation):** Built /api/evidence gallery listing, single-clip safe delet and bulk delete-all cleanup routes with audit_log tracking.
- **2026-10-12 (Phase 4: Development and Implementation):** Started building sms_service mobile formatter supporting Indian +91 / E.164 standardization and digit masking (+91------XXXX).
- **2026-10-13 (Phase 4: Development and Implementation):** Built critical_alert_state composite episode table tracking and duplicate SMS
- **2026-10-14 (Phase 4: Development and Implementation):** Wrote initial demo clip generator and synthetic test pipeline verification scripts (make_demo_video.py, verify_pipeline.py).
- **2026-10-15 (Phase 4: Development and Implementation):** Tested EventVideoRecorder clip stitching end-to-end with sample alerts and verified seekable MP4 playback cleanly.
- **2026-10-16 (Phase 4: Development and Implementation):** Wrote test_video_evidence_pipeline.py validating snapshot creation, raw clean frame preservation, thumbnail generation, and pre/ post clip completion.
- **2026-10-17 (Phase 4: Development and Implementation):** Ran initial automated pipeline check scripts validating end-to-end sample video detection and SQLite event logging.
- **2026-10-19 (Phase 4: Development and Implementation):** Added initial verify_pipeline.py script assertions verifying DB incident tables and generated snapshot assets.
- **2026-10-22 (Phase 4: Development and Implementation):** Wrote empirical test helper checking uploaded vs live incident separation and tracking DB row integrity.
- **2026-10-23 (Phase 4: Development and Implementation):** Tested critical_alert_state lock behavior ensuring repeated unacknowledged threats log
- **2026-10-24 (Phase 4: Development and Implementation):** Built negative test fixture dataset scripts checking false fire triggers from orange fabric and false fall triggers from des bends.
- **2026-10-26 (Phase 4: Development and Implementation):** Validated multi-category empirical audit scripts and verified SQLite polygon persistence + temporal cooldown persistence across server restarts.
- **2026-10-27 (Phase 4: Development and Implementation):** Verified checkpoint database integrity (backup-pre-smarthome / backup-pre-accuracy-fix) and checked
- **2026-10-28 (Phase 4: Development and Implementation):** Executed benchmark_baseline_profiler.py and benchmark_optimized_performance logs comparing frame rate vs AI interval tradeoffs.
- **2026-10-29 (Phase 4: Development and Implementation):** Ran test_orientation_and_telemetry.py and test_zone_intrusion_fix.py confirming rotated detections save upright snapshots.
- **2026-10-30 (Phase 4: Development and Implementation):** Audited database records generated across October development commits and began separating dev fixtures cleanly for Phase 5 verification.
- **2026-10-31 (Phase 4: Development and Implementation):** Prepared full test execution checklist covering negative false-positive clips, LE2I fall
- **2026-11-03 (Phase 5: Integration, Testing and Refinement):** Executed false-positive immunity scripts (test_false_positive_immunity.p checking dim corridor frames and non-person blobs.
- **2026-11-06 (Phase 5: Integration, Testing and Refinement):** Tested benchmark_fire_dfire.py and test_live_and_upload_fire.py, confirming smoke outputs stay
- **2026-11-07 (Phase 5: Integration, Testing and Refinement):** Executed TC-09 canonical path security test checking forged .. directory traversal download URLs (HTTP 403) and UI safe clip deletes.
- **2026-11-09 (Phase 5: Integration, Testing and Refinement):** Verified database backup & clean test reset procedures before running full multi-
- **2026-11-12 (Phase 5: Integration, Testing and Refinement):** Verified SMS episode duplicate suppression logs when sequential Critical Fire hits occurred within 13 seconds of an unacknowledged alert.
- **2026-11-14 (Phase 5: Integration, Testing and Refinement):** Audited EventVideoRecorder output coverage across the 146 operational rows: measured 116 ready clips (79.5%), mean 12.88 s, range 0.42 s-24.08 s.
- **2026-11-16 (Phase 5: Integration, Testing and Refinement):** Cleaned temporary benchmark debris and verified watchnet.db backup/integrity before pre-final demonstration.
- **2026-11-18 (Phase 5: Integration, Testing and Refinement):** review. Demonstrated live SQLite WAL audit breakdown (146
- **2026-11-20 (Phase 5: Integration, Testing and Refinement):** Verified automatic disk retention trim test above 2048 MB threshold safely reduces oldest video directory clips without breaking active recordings.
- **2026-11-23 (Phase 5: Integration, Testing and Refinement):** Cross-checked all numerical figures (74, 33, 23, 16, 70.4%, 116 / 79.5%, 12.88 s, 5 SMS rows) against SQLite database output.
- **2026-11-26 (Phase 5: Integration, Testing and Refinement):** Archived final empirical database snapshots and matplotlib test summary charts for December report drafting.
- **2026-11-30 (Phase 5: Integration, Testing and Refinement):** Compiled all audited testing numbers, TC-01-TC-09 logs, and confidence charts ready for Chapter 4.5 and Chapter 5.
- **2026-12-01 (Phase 6: Project Report Preparation and Finalization):** Prepared Chapter 3 SQLite WAL schema description (Table 3.4) and drafted Chapter 4.5 functional/security test ca tables (TC-01-TC-09).
- **2026-12-02 (Phase 6: Project Report Preparation and Finalization):** Drafted Chapter 5 Experimental Results (5.1) and Performance Evaluation (5.2) detailing the 146 operational events, 70.4% mean confidence, and 79.5% video clip coverage.
- **2026-12-03 (Phase 6: Project Report Preparation and Finalization):** Completed Chapter 5.3-5.4 Result Analysis & Table 5.5 Safeguards Matrix, confirming every figure (Fig. 3.1-5.11) an table (Table 1.1-5.5) is cited inside body text.
- **2026-12-04 (Phase 6: Project Report Preparation and Finalization):** Added concise numerical analysis notes beneath Chapters 5 confidence and video clip charts (Figs. 5.1, 5.9, 5.10) explaining experimental behavior clearly.
- **2026-12-05 (Phase 6: Project Report Preparation and Finalization):** Ran automated report verification checks across LOF, LOT, TOC page ranges, citation order, and .docx ZIP integrity checking 51 body pages (62 total with 11 prelims).
- **2026-12-07 (Phase 6: Project Report Preparation and Finalization):** Verified final archival copies the WatchNet source archive, audited DB evidence logs, and matching project report .docx/.pdf deliverables.

### Final Repository Verification
- Verified SQLite WAL schema, SMS deduplication service, video recorder, and regression suites on release archive.
