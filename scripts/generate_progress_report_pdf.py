"""
WatchNet — Project Progress Report PDF Generator.
Produces a pixel-perfect 2-page A4 Landscape PDF matching the reference report.
"""
import os
import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
)
from reportlab.pdfgen import canvas

BASE_DIR = Path(__file__).resolve().parent.parent

class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute and stamp page numbers if needed."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_page_number(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#666666"))
        text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(841.89 - 36, 20, text)
        self.restoreState()


def build_pdf(output_path: Path):
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=landscape(A4),
        leftMargin=36,
        rightMargin=36,
        topMargin=32,
        bottomMargin=30,
    )

    styles = getSampleStyleSheet()

    # Custom styles matching reference PDF
    style_main_title = ParagraphStyle(
        "MainTitle",
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        alignment=1, # Center
        textColor=colors.HexColor("#000000"),
        spaceAfter=6,
    )

    style_sub_title = ParagraphStyle(
        "SubTitle",
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=13.5,
        alignment=0, # Left
        textColor=colors.HexColor("#000000"),
        spaceAfter=3,
    )

    style_overview = ParagraphStyle(
        "Overview",
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        alignment=0, # Left
        textColor=colors.HexColor("#222222"),
        spaceAfter=8,
    )

    style_th = ParagraphStyle(
        "TableHeader",
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#000000"),
        alignment=0,
    )

    style_week = ParagraphStyle(
        "WeekCell",
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#000000"),
        alignment=0,
    )

    style_work = ParagraphStyle(
        "WorkCell",
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.5,
        textColor=colors.HexColor("#111111"),
        alignment=0,
    )

    style_sugg = ParagraphStyle(
        "SuggCell",
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.5,
        textColor=colors.HexColor("#111111"),
        alignment=0,
    )

    style_note = ParagraphStyle(
        "NoteCell",
        fontName="Helvetica-Oblique",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#444444"),
        spaceBefore=8,
    )

    col_widths = [62, 458, 185, 65] # Total = 770pt (A4 landscape is 841.89pt - 72pt margins = 769.89pt)

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE 1 DATA (Weeks 1 to 8)
    # ─────────────────────────────────────────────────────────────────────────
    page1_rows = [
        [
            Paragraph("<b>Week</b>", style_th),
            Paragraph("<b>Work Done</b>", style_th),
            Paragraph("<b>Suggestions</b>", style_th),
            Paragraph("<b>Sign</b>", style_th),
        ],
        [
            Paragraph("Week 1", style_week),
            Paragraph(
                "Discussed possible final-year project ideas and explored the use of artificial intelligence in video "
                "surveillance. Identified the need for automated monitoring and selected the surveillance and "
                "threat-detection domain. Finalized the project title as <b>WatchNet: Intelligent Video Surveillance and "
                "Threat Detection System</b>.",
                style_work,
            ),
            Paragraph("Clearly define the problem statement, project scope and expected outcomes.", style_sugg),
            Paragraph("", style_work),
        ],
        [
            Paragraph("Week 2", style_week),
            Paragraph(
                "Studied existing CCTV surveillance and AI-based monitoring approaches. Reviewed the limitations of "
                "continuous manual monitoring (operator fatigue, delayed intervention) and explored computer-vision "
                "methods for identifying security-related events including presence, hazards and intrusions.",
                style_work,
            ),
            Paragraph("Compare existing approaches and identify the specific features to be included in WatchNet.", style_sugg),
            Paragraph("", style_work),
        ],
        [
            Paragraph("Week 3", style_week),
            Paragraph(
                "Collected the initial system requirements. Identified user roles (Administrator, Operator, Viewer) "
                "and listed major system capabilities: camera configuration, live monitoring, multi-threat detection, "
                "incident logging, visual evidence viewing and real-time security alerts.",
                style_work,
            ),
            Paragraph("Prioritize essential features and document functional and non-functional requirements.", style_sugg),
            Paragraph("", style_work),
        ],
        [
            Paragraph("Week 4", style_week),
            Paragraph(
                "Designed the high-level system architecture and workflow. Specified the React frontend, FastAPI backend, "
                "OpenCV camera stream processing layer, YOLOv8 computer-vision inference engine, SQLite persistence layer "
                "and WebSocket real-time communication between modules.",
                style_work,
            ),
            Paragraph("Maintain clear interfaces between the frontend, backend, camera-processing and detection modules.", style_sugg),
            Paragraph("", style_work),
        ],
        [
            Paragraph("Week 5", style_week),
            Paragraph(
                "Planned the database structure and incident schema required by the system. Defined relational tables for "
                "cameras, uploaded videos, security incidents, users and audit logs. Formulated storage specifications for "
                "camera details, category, timestamp, confidence, bounding boxes and dual visual evidence (annotated/raw frames and clips).",
                style_work,
            ),
            Paragraph("Maintain data consistency, preserve evidence files and avoid duplicate incident records.", style_sugg),
            Paragraph("", style_work),
        ],
        [
            Paragraph("Week 6", style_week),
            Paragraph(
                "Started frontend development using React and Vite. Developed the initial application layout, navigation "
                "and dashboard screens, including the live multi-camera monitoring grid, interactive SVG restricted-zone "
                "polygon canvas, and incident review table.",
                style_work,
            ),
            Paragraph("Improve UI consistency, responsiveness and clear presentation of camera and incident status.", style_sugg),
            Paragraph("", style_work),
        ],
        [
            Paragraph("Week 7", style_week),
            Paragraph(
                "Set up the Python backend using FastAPI and Uvicorn. Organized backend modules into API routers and core "
                "threat-processing pipelines. Implemented API endpoints for authentication, camera management, video processing "
                "and SQLite database connectivity.",
                style_work,
            ),
            Paragraph("Test API responses, handle errors clearly and verify database connectivity.", style_sugg),
            Paragraph("", style_work),
        ],
        [
            Paragraph("Week 8", style_week),
            Paragraph(
                "Implemented secure authentication and application access flow. Configured JWT token generation, bcrypt password "
                "hashing, and role-based permissions (admin, operator, viewer). Connected frontend screens with backend "
                "endpoints and reviewed handling of user sessions and application configuration.",
                style_work,
            ),
            Paragraph("Strengthen authentication, input validation and safe handling of configuration data.", style_sugg),
            Paragraph("", style_work),
        ],
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # PAGE 2 DATA (Weeks 9 to 14)
    # ─────────────────────────────────────────────────────────────────────────
    page2_rows = [
        [
            Paragraph("<b>Week</b>", style_th),
            Paragraph("<b>Work Done</b>", style_th),
            Paragraph("<b>Suggestions</b>", style_th),
            Paragraph("<b>Sign</b>", style_th),
        ],
        [
            Paragraph("Week 9", style_week),
            Paragraph(
                "Integrated live camera sources. Worked on connecting Android phones running IP Webcam / WebCap via dynamic "
                "MJPEG/RTSP stream URLs and accessing the laptop webcam via DirectShow hardware index and browser HTML5 push. "
                "Added dynamic camera configuration and multi-channel live-monitoring functionality.",
                style_work,
            ),
            Paragraph("Support dynamically changing phone IP addresses, test each stream independently and show accurate connection status.", style_sugg),
            Paragraph("", style_work),
        ],
        [
            Paragraph("Week 10", style_week),
            Paragraph(
                "Integrated YOLOv8 object detection for person detection and fine-tuned fire detection model trained on the "
                "D-Fire dataset. Established strict camera-specific detector assignments: CAM-01 dedicated to Person Detection Only, "
                "and CAM-02 through CAM-05 dedicated to Core Threats (Fire, Fall, Zone Intrusion). Completely removed smoke detection "
                "to eliminate false smoke alerts.",
                style_work,
            ),
            Paragraph("Verify model class mappings, confidence values and evidence frames. Test both positive and negative examples.", style_sugg),
            Paragraph("", style_work),
        ],
        [
            Paragraph("Week 11", style_week),
            Paragraph(
                "Implemented fall-detection functionality using YOLOv8-Pose keypoints (17 skeletal markers) and biomechanical posture analysis. "
                "Evaluated torso angle (>=58°), bounding box aspect ratio (>=1.10) and collapsed hip floor proximity to distinguish "
                "genuine medical/fall emergencies from normal activities such as walking, sitting on chairs, and bending over.",
                style_work,
            ),
            Paragraph("Validate fall logic using video sequences and reduce false alerts without introducing excessive detection delay.", style_sugg),
            Paragraph("", style_work),
        ],
        [
            Paragraph("Week 12", style_week),
            Paragraph(
                "Implemented and refined restricted-zone geofencing using camera-specific arbitrary polygon regions. Configured interactive "
                "SVG vertex drawing, coordinate normalization, point-in-polygon containment testing (cv2.pointPolygonTest), ground-contact "
                "feet tracking (pt_feet = cx, y2), and outside-to-inside state transitions to suppress false alarms on startup presence.",
                style_work,
            ),
            Paragraph("Verify polygon coordinates after resizing or camera rotation. Generate alerts only for confirmed entry into a saved zone.", style_sugg),
            Paragraph("", style_work),
        ],
        [
            Paragraph("Week 13", style_week),
            Paragraph(
                "Integrated dual visual evidence recording: automated capture of high-resolution annotated JPEG frames (with bounding boxes) "
                "and synchronized MP4 video evidence clips for every confirmed incident. Connected WebSocket real-time incident broadcast, "
                "audio security chimes, and verified D-Fire fire model accuracy and Le2i fall detection benchmarks.",
                style_work,
            ),
            Paragraph("Test the complete event workflow and use held-out dataset examples to measure false positives, missed detections and detection delay.", style_sugg),
            Paragraph("", style_work),
        ],
        [
            Paragraph("Week 14", style_week),
            Paragraph(
                "Performed comprehensive system testing and optimization of live camera feeds and threat detection. Resolved sideways phone "
                "stream orientation via backend ingress frame rotation (cv2.rotate 0°/90°/180°/270°) with 1-click Quick Rotate and SQLite "
                "persistence. Optimized CPU inference from 1.1 FPS to 4.5–5.5+ FPS via interleaved scheduling and PyTorch thread tuning. "
                "Added real-time AI live telemetry badge, completed 100% passing regression test suites, and finalized project documentation.",
                style_work,
            ),
            Paragraph("Complete regression testing, report measured results honestly and verify all available features before final submission.", style_sugg),
            Paragraph("", style_work),
        ],
    ]

    table_style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f4f8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#444444")),
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#111111")),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ])

    story = []

    # ─── PAGE 1 ──────────────────────────────────────────────────────────────
    story.append(Paragraph("PROJECT PROGRESS REPORT", style_main_title))
    story.append(Paragraph("<b>Project Title: WatchNet – Intelligent Video Surveillance and Threat Detection System</b>", style_sub_title))
    story.append(Paragraph("Project overview: AI-assisted live video surveillance with person, fire, fall and restricted-zone intrusion detection.", style_overview))

    t1 = Table(page1_rows, colWidths=col_widths, repeatRows=1)
    t1.setStyle(table_style)
    story.append(t1)

    story.append(PageBreak())

    # ─── PAGE 2 ──────────────────────────────────────────────────────────────
    story.append(Paragraph("PROJECT PROGRESS REPORT", style_main_title))
    story.append(Paragraph("<b>Project Title: WatchNet – Intelligent Video Surveillance and Threat Detection System</b>", style_sub_title))
    story.append(Paragraph("Continuation: Weekly development, integration, testing and demonstration preparation.", style_overview))

    t2 = Table(page2_rows, colWidths=col_widths, repeatRows=1)
    t2.setStyle(table_style)
    story.append(t2)

    note_text = (
        "Note: This report follows the 14-week structure and table format of the reference progress report. "
        "Entries are written from the authentic WatchNet project technical implementation and verification history; "
        "update any week-specific activity or dates to match the team's college submission schedule and obtain the guide's signature."
    )
    story.append(Paragraph(note_text, style_note))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully generated PDF at: {output_path}")

if __name__ == "__main__":
    out_file = BASE_DIR / "WatchNet_Project_Progress_Report.pdf"
    build_pdf(out_file)
