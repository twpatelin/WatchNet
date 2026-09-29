# SQLite WAL Schema, Critical SMS Alerts & Verification Matrix

Technical specifications maintained under `Kanteppagouda-S-Patil`.

### 2026-07-23 — Phase 1 Milestone

Listed basic testing conditions an indoor system faces--such as fluorescent lighting, ceilin fans, and people walking quickly--that typically break simple pixel-difference motion alarms.

### 2026-07-28 — Phase 1 Milestone

Wrote down early storage and evaluation notes showing why capturing pre-event frames or short clips helps audit alerts

### 2026-07-31 — Phase 1 Milestone

Built an early list of failure cases to watch for in future testing: low indoor lighting, crowded hallways, orange clothing, and temporary Wi-Fi camera drops.

### 2026-08-06 — Phase 1 Milestone

Designed early requirements for an incident audit trail so administrator actions (logins, zone changes, clip deletions) stay logged.

### 2026-08-12 — Phase 2 Milestone

Studied false-alarm bursts in multi-frame tracking systems and identified the need for bot per-track cooldown timers and episode-level SMS suppression.

### 2026-08-18 — Phase 2 Milestone

Evaluated privacy requirements for storing registered phone numbers, selecting masked digit display inside logs and tables.

### 2026-08-24 — Phase 2 Milestone

Prepared concrete negative scenarios for Phase 2 validation requirements: bright orange t-shirts, red painted walls, bending to pick an item, and webcam close-ups.

### 2026-08-29 — Phase 2 Milestone

Noted guide recommendation to capture structured test result and avoid mixing unit test records with live evaluation numbers.

### 2026-09-03 — Phase 3 Milestone

Designed the Event Video Recorder timeline using a continuous 3.5-second circular frame ring buffer paired with 4.5-second post-trigger recording.

### 2026-09-08 — Phase 3 Milestone

attempts. Prepared SMS provider design specifications supporting

### 2026-09-12 — Phase 3 Milestone

Mapped exact database indexes and JSON serialization for normalized 1000 x 1000 restricted polygons stored per camera slot.

### 2026-09-19 — Phase 3 Milestone

Planned empirical database audit queries to verify operational breakdown across categories, confidence stats, video coverage, and SMS logs.

### 2026-09-25 — Phase 3 Milestone

Defined sample test data generator requirements (demo_video.mp4, synthetic fall/fire/zone clips) to speed automated unit runs.

### 2026-09-29 — Phase 3 Milestone

Confirmed guide preference for clear pre/post-trigger video proof alongside still evidence snapshots.

