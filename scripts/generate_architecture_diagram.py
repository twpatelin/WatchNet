"""
WatchNet — System Architecture Diagram Generator (4K Presentation Edition).
Produces a high-resolution (3840x2160, 16:9), projection-ready diagram suitable
for PowerPoint and external examiner defense.
"""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def create_architecture_diagram(output_png: Path, output_svg: Path):
    # 16:9 aspect ratio at 240 DPI -> 3840 x 2160 pixels (4K UHD)
    fig, ax = plt.subplots(figsize=(16, 9), dpi=240)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Background
    bg = patches.Rectangle((0, 0), 16, 9, facecolor="#f8fafc", edgecolor="none")
    ax.add_patch(bg)

    # ─────────────────────────────────────────────────────────────────────────
    # HEADER BANNER
    # ─────────────────────────────────────────────────────────────────────────
    header_box = patches.FancyBboxPatch(
        (0.4, 8.08), 15.2, 0.76,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#0f172a", edgecolor="#1e293b", linewidth=1.5
    )
    ax.add_patch(header_box)

    ax.text(
        0.65, 8.54,
        "WATCHNET : SYSTEM ARCHITECTURE",
        fontsize=16, fontweight="bold", color="#38bdf8", va="center"
    )
    ax.text(
        0.65, 8.26,
        "Intelligent Video Surveillance and Threat Detection System — Final Year Capstone Project",
        fontsize=9.5, fontweight="normal", color="#94a3b8", va="center"
    )

    # Header tags
    tags = ["Edge Testbed: Intel i5 / 16GB", "Multi-Model AI (YOLOv8 + Pose)", "Zero False Threat Alarms", "Dual Evidence (JPEG + MP4)"]
    tag_x = 15.35
    for tag in reversed(tags):
        tag_w = len(tag) * 0.088 + 0.25
        tbox = patches.FancyBboxPatch(
            (tag_x - tag_w, 8.30), tag_w, 0.32,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor="#1e293b", edgecolor="#334155", linewidth=1
        )
        ax.add_patch(tbox)
        ax.text(tag_x - tag_w / 2, 8.46, tag, fontsize=7.5, color="#cbd5e1", ha="center", va="center", fontweight="bold")
        tag_x -= (tag_w + 0.12)

    # ─────────────────────────────────────────────────────────────────────────
    # 6 COLUMNS CONFIGURATION
    # ─────────────────────────────────────────────────────────────────────────
    col_w = 2.28
    gap = 0.25
    x_start = 0.45
    y_bot = 1.05
    y_top = 7.90
    col_h = y_top - y_bot

    columns_meta = [
        {
            "num": "LAYER 1",
            "title": "VIDEO INPUT LAYER",
            "sub": "Multi-Source Cameras",
            "color": "#1e3a8a",
            "border": "#2563eb",
            "cards": [
                ("CAM-01 : Front Porch", "Android IP Webcam 1\n• Stream: Configurable MJPEG URL\n• Role: Person Detection ONLY\n• Dedicated Pedestrian Channel", "#dbeafe", "#1d4ed8"),
                ("CAM-02 : Perimeter", "Android IP Webcam 2\n• Stream: Configurable MJPEG URL\n• Threats: Fire, Fall, Zone\n• Suppresses Normal Persons", "#fef3c7", "#b45309"),
                ("CAM-03 : Living Hall", "Android IP Webcam 3\n• Dynamic IP / Hotspot URL\n• Threats: Fire, Fall, Zone\n• 1-Click Quick Rotate Ingress", "#fef3c7", "#b45309"),
                ("CAM-04 : Corridor", "Android IP Webcam 4\n• Stream: Configurable MJPEG URL\n• Threats: Fire, Fall, Zone\n• Suppresses Normal Persons", "#fef3c7", "#b45309"),
                ("CAM-05 : Security Desk", "Laptop Built-in Webcam\n• DirectShow (Index 1) / HTML5\n• Threats: Fire, Fall, Zone\n• Local Operator Terminal", "#e0e7ff", "#4338ca"),
            ]
        },
        {
            "num": "LAYER 2",
            "title": "CAPTURE & PROCESSING",
            "sub": "OpenCV Stream Engine",
            "color": "#0f766e",
            "border": "#0d9488",
            "cards": [
                ("Multi-Thread Ingress", "OpenCV VideoCapture\n• Dedicated RtspWorker per cam\n• Auto-reconnect & fault tolerance\n• Measured Stream: 10.7 FPS", "#ccfbf1", "#0f766e"),
                ("Ingress Frame Rotation", "cv2.rotate (0°, 90°, 180°, 270°)\n• Corrects sideways phone feeds\n• 1-Click Quick Rotate UI control\n• Synchronizes AI & SVG pixels", "#e0f2fe", "#0284c7"),
                ("Decoupled AI Buffer", "Single-Slot _pending_ai Buffer\n• Atomic latest-frame delivery\n• Eliminates frame queue lag\n• Capture decoupled from AI", "#f1f5f9", "#475569"),
                ("Pre-Roll Media Feed", "Frame Ingestion Splitter\n• Routes uncompressed BGR frames\n• Supplies Circular Video Buffer\n• Ready for instant MP4 recording", "#f8fafc", "#64748b"),
            ]
        },
        {
            "num": "LAYER 3",
            "title": "AI THREAT ENGINE",
            "sub": "Deep Learning Inference Core",
            "color": "#1d4ed8",
            "border": "#3b82f6",
            "cards": [
                ("A. Person Tracking", "YOLOv8n Nano (imgsz=480)\n• Class 0 (Person) | Conf >= 0.50\n• Trajectory Centroids & Track IDs\n• Feet: pt_feet = (cx, y2)\n• Assigned strictly to CAM-01", "#eff6ff", "#1d4ed8"),
                ("B. Fire Hazard Detection", "YOLOv8 Fire Detection Model\n• Evaluated on D-Fire dataset\n• Verified flame class labels\n• Dual chromatic red confirmation\n• Assigned to CAM-02..CAM-05", "#fee2e2", "#b91c1c"),
                ("C. Fall Detection Engine", "YOLOv8n-Pose (17 Keypoints)\n• Skeletal angle: torso >= 58°\n• Aspect ratio collapse (W/H >= 1.1)\n• Leg support / Sitting rejection\n• Assigned to CAM-02..CAM-05", "#fef3c7", "#d97706"),
                ("D. Zone Geofencing", "Polygon Point-in-Poly Test\n• Arbitrary N-point user polygon\n• Outside -> Inside transition test\n• Startup presence baseline filter\n• Assigned to CAM-02..CAM-05", "#ede9fe", "#6d28d9"),
                ("Interleaved CPU Sched", "Optimized Core Architecture\n• Zone: Every Frame | Fall: Odd\n• Fire: Even | torch threads: 2\n• Measured Cadence: 4.5-5.0 FPS", "#f0fdf4", "#15803d"),
            ]
        },
        {
            "num": "LAYER 4",
            "title": "VALIDATION & INCIDENTS",
            "sub": "Decision & Verification",
            "color": "#b45309",
            "border": "#f59e0b",
            "cards": [
                ("Spatio-Temporal Filter", "Consecutive Hits Engine\n• Requires N >= 2 confirmed hits\n• Rejects single-frame flickers\n• Centroid tracking persistence", "#fef3c7", "#b45309"),
                ("False Alarm Immunity", "Strict Suppression Matrix\n• Normal pedestrians: HUD only\n• Bending/sitting postures filtered\n• Startup occupants marked baseline\n• Smoke permanently excluded", "#ecfdf5", "#047857"),
                ("Cooldown Deduplication", "State Machine Suppression\n• Prevents duplicate alert storm\n• Cooldown timer per camera/threat", "#f8fafc", "#64748b"),
                ("4 Supported Threats", "1. PERSON DETECTED (CAM-01)\n2. FIRE (CAM-02..05)\n3. FALL DETECTED (CAM-02..05)\n4. ZONE INTRUSION (CAM-02..05)", "#fff1f2", "#be123c"),
                ("Dual Evidence Dispatch", "Automated Asset Capture\n• Annotated JPEG with boxes\n• Pristine raw JPEG frame\n• Circular buffer MP4 video trigger", "#eff6ff", "#2563eb"),
            ]
        },
        {
            "num": "LAYER 5",
            "title": "BACKEND & DATABASE",
            "sub": "FastAPI & SQLite Persistence",
            "color": "#4338ca",
            "border": "#6366f1",
            "cards": [
                ("FastAPI Web Server", "Python 3.11 + Uvicorn ASGI\n• REST APIs: /auth, /live, /incidents\n• Live camera stream controllers\n• Static media serving (/evidence)", "#e0e7ff", "#4338ca"),
                ("WebSocket Broadcast", "Asynchronous Event Hub\n• Real-time alerts to frontend\n• Live FPS & camera health\n• AI Live Status string push", "#e0f2fe", "#0284c7"),
                ("SQLite WAL Database", "watchnet.db Storage\n• tables: cameras, incidents\n• users (bcrypt hash), audit_log\n• Stores polygon vertices & rotation", "#f1f5f9", "#334155"),
                ("Dual Evidence Storage", "Physical Disk Hierarchy\n• data/evidence/ (annotated .jpg)\n• data/evidence/raw/ (pristine)\n• data/evidence/videos/ (.mp4)\n• data/thumbnails/ (fast preview)", "#f8fafc", "#475569"),
            ]
        },
        {
            "num": "LAYER 6",
            "title": "FRONTEND & DASHBOARD",
            "sub": "React 19 Security Console",
            "color": "#0284c7",
            "border": "#38bdf8",
            "cards": [
                ("5-Channel Live Grid", "Real-Time Surveillance View\n• Smooth MJPEG live playback\n• Snapshot poll fallback mode\n• Connection state indicators", "#e0f2fe", "#0284c7"),
                ("SVG Polygon Drawer", "Interactive Geofence Canvas\n• Click-to-draw custom polygons\n• Self-intersection validation\n• Normalized [0, 1] vertex save", "#ede9fe", "#7c3aed"),
                ("1-Click Quick Rotate", "Live Orientation Control\n• RotateCw button: 0/90/180/270°\n• Live stream snaps upright\n• Settings drawer orientation", "#fef3c7", "#d97706"),
                ("Live AI Telemetry Badge", "Transparent State Badge\n• AI Live: 1 Person Active ·\n  Perimeter Clear · Upright\n• Eliminates '0 Detections' confusion", "#ecfdf5", "#059669"),
                ("Incident & Video Player", "Dual Visual Evidence Modal\n• Side-by-side Annotated vs Raw\n• Browser H.264 MP4 video player\n• Acknowledge & Operator notes", "#eff6ff", "#1d4ed8"),
                ("Web Audio Alarm Chime", "Dual-Frequency Synthesizer\n• 880Hz -> 659Hz Sine alert\n• Immediate acoustic warning", "#fff1f2", "#e11d48"),
            ]
        }
    ]

    # Render Columns
    for idx, col in enumerate(columns_meta):
        cx = x_start + idx * (col_w + gap)

        # Outer Column Frame
        outer_box = patches.FancyBboxPatch(
            (cx, y_bot), col_w, col_h,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.2
        )
        ax.add_patch(outer_box)

        # Column Header Box
        header_h = 0.68
        ch_box = patches.FancyBboxPatch(
            (cx, y_top - header_h), col_w, header_h,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            facecolor=col["color"], edgecolor=col["border"], linewidth=1
        )
        ax.add_patch(ch_box)

        # Layer number pill
        ax.text(
            cx + col_w / 2, y_top - 0.22,
            col["num"],
            fontsize=8.5, fontweight="bold", color="#93c5fd" if "blue" in col["color"] or "1e" in col["color"] or "1d" in col["color"] or "43" in col["color"] else "#a7f3d0",
            ha="center", va="center"
        )
        # Layer title
        ax.text(
            cx + col_w / 2, y_top - 0.44,
            col["title"],
            fontsize=9.2, fontweight="bold", color="#ffffff",
            ha="center", va="center"
        )
        # Layer subtitle
        ax.text(
            cx + col_w / 2, y_top - 0.58,
            col["sub"],
            fontsize=7.2, fontweight="normal", color="#e2e8f0",
            ha="center", va="center"
        )

        # Render Cards inside Column
        cards = col["cards"]
        n_cards = len(cards)
        avail_h = col_h - header_h - 0.20
        gap_c = 0.10
        card_h = (avail_h - (n_cards - 1) * gap_c) / n_cards

        cy = y_top - header_h - 0.12 - card_h

        for c_idx, (ctitle, cdesc, cbg, cborder) in enumerate(cards):
            card_box = patches.FancyBboxPatch(
                (cx + 0.08, cy), col_w - 0.16, card_h,
                boxstyle="round,pad=0.02,rounding_size=0.05",
                facecolor=cbg, edgecolor=cborder, linewidth=0.9
            )
            ax.add_patch(card_box)

            # Left accent marker
            accent_bar = patches.FancyBboxPatch(
                (cx + 0.08, cy), 0.06, card_h,
                boxstyle="round,pad=0.01,rounding_size=0.03",
                facecolor=cborder, edgecolor=cborder, linewidth=0
            )
            ax.add_patch(accent_bar)

            # Title
            ax.text(
                cx + 0.20, cy + card_h - 0.16,
                ctitle,
                fontsize=7.8, fontweight="bold", color="#0f172a",
                va="top"
            )

            # Description (multi-line)
            desc_lines = cdesc.split("\n")
            line_y = cy + card_h - 0.32
            for dl in desc_lines:
                ax.text(
                    cx + 0.20, line_y,
                    dl,
                    fontsize=6.6, color="#334155",
                    va="top"
                )
                line_y -= 0.16

            cy -= (card_h + gap_c)

        # Connecting Arrow to Next Column
        if idx < len(columns_meta) - 1:
            arrow_x = cx + col_w + 0.04
            arrow_y = y_bot + col_h * 0.50
            ax.annotate(
                "",
                xy=(arrow_x + gap - 0.08, arrow_y),
                xytext=(arrow_x, arrow_y),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="#2563eb",
                    lw=2.2,
                    mutation_scale=14,
                )
            )

    # ─────────────────────────────────────────────────────────────────────────
    # BOTTOM DATA-FLOW RIBBON
    # ─────────────────────────────────────────────────────────────────────────
    flow_box = patches.FancyBboxPatch(
        (0.4, 0.22), 15.2, 0.68,
        boxstyle="round,pad=0.03,rounding_size=0.06",
        facecolor="#0f172a", edgecolor="#1e293b", linewidth=1.2
    )
    ax.add_patch(flow_box)

    ax.text(
        0.65, 0.62,
        "END-TO-END DATA FLOW SEQUENCE :",
        fontsize=8.5, fontweight="bold", color="#38bdf8", va="center"
    )

    steps = [
        "1. Camera Feeds (IP/Webcam)",
        "2. OpenCV Capture & Rotate",
        "3. Decoupled Buffer",
        "4. YOLOv8 Threat Engine",
        "5. Threat Validation",
        "6. Incident & Dual Evidence",
        "7. SQLite & Storage",
        "8. WebSocket Push",
        "9. React Security Console"
    ]

    step_x = 3.65
    for i, step in enumerate(steps):
        # Step text
        ax.text(step_x, 0.62, step, fontsize=7.2, fontweight="bold", color="#f8fafc", va="center")
        step_w = len(step) * 0.062 + 0.10
        if i < len(steps) - 1:
            ax.text(step_x + step_w, 0.62, "→", fontsize=9, fontweight="bold", color="#38bdf8", va="center")
            step_x += (step_w + 0.16)

    ax.text(
        0.65, 0.38,
        "Real-Time Alert Pipeline: Measured Stream Ingress (10.7 FPS) · Measured CPU Inference Cadence (4.5–5.0 FPS) · Instant WebSocket Push to Console",
        fontsize=7.2, color="#94a3b8", va="center"
    )

    # Save outputs
    plt.tight_layout()
    plt.savefig(output_png, format="png", dpi=240, bbox_inches="tight", pad_inches=0.1)
    plt.savefig(output_svg, format="svg", bbox_inches="tight", pad_inches=0.1)
    plt.close()

    print(f"Successfully generated High-Res PNG diagram: {output_png}")
    print(f"Successfully generated Vector SVG diagram:   {output_svg}")

if __name__ == "__main__":
    out_dir = BASE_DIR
    png_path = out_dir / "WatchNet_System_Architecture_Diagram.png"
    svg_path = out_dir / "WatchNet_System_Architecture_Diagram.svg"
    create_architecture_diagram(png_path, svg_path)
