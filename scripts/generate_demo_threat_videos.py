"""
WatchNet — Video Generator for Evaluator Demonstration.

Generates two test surveillance videos:
  1. normal_activity_demo.mp4: Person walking outside restricted zone -> 0 alerts (Normal Monitoring)
  2. intrusion_alert_demo.mp4: Person entering central restricted security zone -> Triggers Intrusion Alert
"""
import os
import math
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NORMAL_VIDEO_PATH = os.path.join(PROJECT_ROOT, "normal_activity_demo.mp4")
INTRUSION_VIDEO_PATH = os.path.join(PROJECT_ROOT, "intrusion_alert_demo.mp4")

WIDTH, HEIGHT = 640, 480
FPS = 15
TOTAL_FRAMES = 150  # 10 seconds


def draw_surveillance_base(frame, frame_idx, cam_label="CAM-01"):
    # Dark grey facility background
    frame[:] = [38, 38, 38]

    # Floor / walkway line
    cv2.line(frame, (0, int(HEIGHT * 0.72)), (WIDTH, int(HEIGHT * 0.72)), (60, 60, 60), 2)

    # Perimeter fence markings in the back
    for x in range(20, WIDTH, 40):
        cv2.line(frame, (x, int(HEIGHT * 0.20)), (x, int(HEIGHT * 0.70)), (48, 48, 48), 1)

    # Timestamp
    sec = frame_idx / FPS
    ts_str = f"{cam_label}  2026-10-25 18:30:{int(sec):02d}.{int((sec % 1) * 10)}"
    cv2.putText(frame, ts_str, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 255, 160), 1, cv2.LINE_AA)

    # REC blinking indicator
    if (frame_idx // 8) % 2 == 0:
        cv2.circle(frame, (WIDTH - 25, 20), 5, (0, 0, 230), -1)
    cv2.putText(frame, "REC", (WIDTH - 60, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 230), 1, cv2.LINE_AA)


def draw_human_silhouette(frame, x, y, scale=1.0, color=(210, 190, 175)):
    x, y = int(x), int(y)
    s = scale

    head_r = int(16 * s)
    # Head
    cv2.ellipse(frame, (x, y - int(65 * s)), (head_r, int(20 * s)), 0, 0, 360, color, -1)
    # Torso
    cv2.rectangle(frame, (x - int(15 * s), y - int(45 * s)), (x + int(15 * s), y + int(5 * s)), color, -1)

    # Swinging arms
    arm_swing = math.sin(x * 0.08) * 15
    cv2.line(frame, (x - int(15 * s), y - int(35 * s)), (x - int(24 * s), y + int(arm_swing)), color, int(4 * s))
    cv2.line(frame, (x + int(15 * s), y - int(35 * s)), (x + int(24 * s), y - int(arm_swing)), color, int(4 * s))

    # Walking legs
    leg_swing = math.sin(x * 0.08) * 18
    cv2.line(frame, (x - int(8 * s), y + int(5 * s)), (x - int(14 * s) + int(leg_swing), y + int(55 * s)), color, int(5 * s))
    cv2.line(frame, (x + int(8 * s), y + int(5 * s)), (x + int(14 * s) - int(leg_swing), y + int(55 * s)), color, int(5 * s))


def generate_normal_video():
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(NORMAL_VIDEO_PATH, fourcc, FPS, (WIDTH, HEIGHT))

    for f in range(TOTAL_FRAMES):
        frame = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
        draw_surveillance_base(frame, f, cam_label="CAM-02 (Perimeter Path)")

        # Person walks strictly outside the restricted zone (along the extreme bottom-right edge: x: 540-620)
        # Restricted zone is x in [128, 512]
        px = 550 + int((f / TOTAL_FRAMES) * 50)
        py = 370
        draw_human_silhouette(frame, px, py, scale=0.9)

        out.write(frame)

    out.release()
    print("Normal activity demo video generated:", NORMAL_VIDEO_PATH)


def generate_intrusion_video():
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(INTRUSION_VIDEO_PATH, fourcc, FPS, (WIDTH, HEIGHT))

    for f in range(TOTAL_FRAMES):
        frame = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
        draw_surveillance_base(frame, f, cam_label="CAM-01 (Restricted Vault)")

        # Person enters from left (x=60) and walks right into the center of the security zone (x=320, y=320)
        progress = min(1.0, f / (TOTAL_FRAMES * 0.7))
        px = 60 + int(progress * 260)
        py = 320
        draw_human_silhouette(frame, px, py, scale=1.1)

        out.write(frame)

    out.release()
    print("Intrusion alert demo video generated:", INTRUSION_VIDEO_PATH)


if __name__ == "__main__":
    generate_normal_video()
    generate_intrusion_video()
