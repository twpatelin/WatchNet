"""
WatchNet — Demo Test Video Generator

Creates a realistic-looking surveillance-style test video that contains
detectable objects (person silhouette, moving objects) for YOLO to detect.

Run from the project root:
    python scripts/make_demo_video.py

Output: demo_video.mp4 (in project root)
"""
import cv2
import numpy as np
import math
import os
import sys

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo_video.mp4")
WIDTH, HEIGHT = 640, 480
FPS = 15
DURATION_SEC = 10   # 10 seconds = 150 frames


def draw_background(frame, frame_idx):
    """Draw a simple surveillance-camera-style background."""
    # Grey background (concrete wall / floor)
    frame[:] = [45, 45, 45]

    # Floor line
    cv2.line(frame, (0, int(HEIGHT * 0.75)), (WIDTH, int(HEIGHT * 0.75)), (65, 65, 65), 2)

    # Timestamp overlay (like a CCTV camera)
    import datetime
    ts = datetime.datetime(2026, 10, 19, 14, 0, 0) + datetime.timedelta(seconds=frame_idx / FPS)
    ts_str = ts.strftime("CAM-01  %Y-%m-%d  %H:%M:%S")
    cv2.putText(frame, ts_str, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1, cv2.LINE_AA)

    # REC indicator
    cv2.circle(frame, (WIDTH - 20, 15), 6, (0, 0, 220), -1)
    cv2.putText(frame, "REC", (WIDTH - 50, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 1, cv2.LINE_AA)


def draw_person(frame, x, y, scale=1.0, color=(200, 180, 160)):
    """Draw a simplified human silhouette (head + torso + legs)."""
    x, y = int(x), int(y)
    s = scale

    head_r = int(18 * s)
    # Head
    cv2.ellipse(frame, (x, y - int(60 * s)), (head_r, int(22 * s)), 0, 0, 360, color, -1)
    # Torso
    cv2.rectangle(frame,
                  (x - int(16 * s), y - int(38 * s)),
                  (x + int(16 * s), y + int(10 * s)),
                  color, -1)
    # Left arm (swinging)
    arm_angle = math.sin(y * 0.05) * 20
    cv2.line(frame,
             (x - int(16 * s), y - int(30 * s)),
             (x - int(28 * s), y + int(5 * s) + int(arm_angle)),
             color, max(1, int(8 * s)))
    # Right arm (opposite swing)
    cv2.line(frame,
             (x + int(16 * s), y - int(30 * s)),
             (x + int(28 * s), y + int(5 * s) - int(arm_angle)),
             color, max(1, int(8 * s)))
    # Left leg
    leg_offset = int(math.sin(y * 0.1) * 12 * s)
    cv2.line(frame,
             (x - int(8 * s), y + int(10 * s)),
             (x - int(12 * s) + leg_offset, y + int(50 * s)),
             color, max(1, int(9 * s)))
    # Right leg
    cv2.line(frame,
             (x + int(8 * s), y + int(10 * s)),
             (x + int(12 * s) - leg_offset, y + int(50 * s)),
             color, max(1, int(9 * s)))

    # Shadow under person
    cv2.ellipse(frame,
                (x, y + int(55 * s)),
                (int(20 * s), int(5 * s)),
                0, 0, 360, (30, 30, 30), -1)


def draw_car(frame, x, y):
    """Draw a simplified car shape."""
    x, y = int(x), int(y)
    # Body
    cv2.rectangle(frame, (x - 60, y - 20), (x + 60, y + 15), (80, 100, 180), -1)
    # Roof
    cv2.rectangle(frame, (x - 35, y - 40), (x + 35, y - 18), (60, 80, 160), -1)
    # Windows
    cv2.rectangle(frame, (x - 30, y - 37), (x + 0, y - 22), (160, 200, 220), -1)
    cv2.rectangle(frame, (x + 4, y - 37), (x + 30, y - 22), (160, 200, 220), -1)
    # Wheels
    for wx in [x - 40, x + 40]:
        cv2.circle(frame, (wx, y + 15), 14, (20, 20, 20), -1)
        cv2.circle(frame, (wx, y + 15), 6, (60, 60, 60), -1)
    # Headlights
    cv2.rectangle(frame, (x + 52, y - 10), (x + 62, y), (220, 220, 100), -1)
    # Shadow
    cv2.ellipse(frame, (x, y + 28), (65, 8), 0, 0, 360, (30, 30, 30), -1)


def make_video():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True) if os.path.dirname(OUTPUT_PATH) else None
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, float(FPS), (WIDTH, HEIGHT))

    total_frames = FPS * DURATION_SEC
    print(f"Generating {total_frames} frames ({DURATION_SEC}s @ {FPS}fps) -> {OUTPUT_PATH}")

    for i in range(total_frames):
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        draw_background(frame, i)

        # Person 1: walks from left to right across the bottom half
        p1_x = 80 + (i / total_frames) * (WIDTH - 160)
        p1_y = int(HEIGHT * 0.72)
        draw_person(frame, p1_x, p1_y, scale=1.0)

        # Person 2: appears halfway through, walks right-to-left in background
        if i > total_frames * 0.4:
            progress2 = (i - total_frames * 0.4) / (total_frames * 0.6)
            p2_x = (WIDTH - 80) - progress2 * (WIDTH - 160)
            p2_y = int(HEIGHT * 0.58)
            draw_person(frame, p2_x, p2_y, scale=0.65, color=(160, 150, 140))

        # Car: drives through in the middle third
        if total_frames * 0.3 < i < total_frames * 0.7:
            progress_car = (i - total_frames * 0.3) / (total_frames * 0.4)
            car_x = -80 + progress_car * (WIDTH + 160)
            draw_car(frame, car_x, int(HEIGHT * 0.65))

        # Add subtle noise (camera grain)
        noise = np.random.randint(0, 8, frame.shape, dtype=np.uint8)
        frame = np.clip(frame.astype(np.int16) + noise - 4, 0, 255).astype(np.uint8)

        # Progress indicator
        if i % 30 == 0:
            pct = int(i / total_frames * 100)
            print(f"  {pct}%...", end="\r", flush=True)

        writer.write(frame)

    writer.release()
    size_kb = os.path.getsize(OUTPUT_PATH) // 1024
    print(f"\nDone! Demo video created: {OUTPUT_PATH} ({size_kb} KB)")
    print(f"  Contains: walking person, background person, passing car")
    print(f"  Upload this to WatchNet at http://localhost:5173 -> Videos tab")


if __name__ == "__main__":
    make_video()
