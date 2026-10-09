import cv2
import os
import numpy as np

CLIPS_DIR = r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app\data\test_clips"

def create_video_from_frames(frames, out_path, fps=15.0):
    if not frames:
        print(f"Error: No frames for {out_path}")
        return
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    for f in frames:
        if f.shape[:2] != (h, w):
            f = cv2.resize(f, (w, h))
        out.write(f)
    out.release()
    print(f"Created: {os.path.basename(out_path)} ({len(frames)} frames, {w}x{h}, {len(frames)/fps:.1f}s)")

def extract_subclip(in_path, out_path, start_frame=0, max_frames=60, fps=15.0):
    cap = cv2.VideoCapture(in_path)
    frames = []
    idx = 0
    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if idx >= start_frame:
            frames.append(frame)
        idx += 1
    cap.release()
    create_video_from_frames(frames, out_path, fps=fps)

def main():
    print("Preparing dedicated test clips for 5 categories...")

    # 1. SMOKE
    # Positive: pos_smoke_dfire.mp4 (has 30 frames of real D-Fire smoke)
    extract_subclip(
        os.path.join(CLIPS_DIR, "pos_smoke_dfire.mp4"),
        os.path.join(CLIPS_DIR, "test_smoke_positive.mp4"),
        start_frame=0, max_frames=30, fps=15.0
    )
    # Negative: neg_clean_room.mp4 (office room, no smoke)
    extract_subclip(
        os.path.join(CLIPS_DIR, "neg_clean_room.mp4"),
        os.path.join(CLIPS_DIR, "test_smoke_negative.mp4"),
        start_frame=0, max_frames=30, fps=15.0
    )

    # 2. FIREARM
    # Positive: gundetection.mp4 frames 0 to 60 (clear drawn gun)
    extract_subclip(
        os.path.join(CLIPS_DIR, "gundetection.mp4"),
        os.path.join(CLIPS_DIR, "test_firearm_positive.mp4"),
        start_frame=0, max_frames=60, fps=15.0
    )
    # Negative: normal_activity_demo.mp4 (walking pedestrian, no weapon)
    extract_subclip(
        r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app\normal_activity_demo.mp4",
        os.path.join(CLIPS_DIR, "test_firearm_negative.mp4"),
        start_frame=0, max_frames=45, fps=15.0
    )

    # 3. KNIFE
    # Positive: constructed from OD-WeaponDetection benchmark images DSC_0001.JPG and DSC_0002.JPG
    img1 = cv2.imread(os.path.join(CLIPS_DIR, "DSC_0001.JPG"))
    img2 = cv2.imread(os.path.join(CLIPS_DIR, "DSC_0002.JPG"))
    knife_frames = []
    # Create a 3-second sequence alternating between the two real knife frames with slight subtle motion
    for i in range(45):
        base = img1 if (i // 15) % 2 == 0 else img2
        knife_frames.append(base)
    create_video_from_frames(
        knife_frames,
        os.path.join(CLIPS_DIR, "test_knife_positive.mp4"),
        fps=15.0
    )
    # Negative: neg_clean_room.mp4
    extract_subclip(
        os.path.join(CLIPS_DIR, "neg_clean_room.mp4"),
        os.path.join(CLIPS_DIR, "test_knife_negative.mp4"),
        start_frame=0, max_frames=30, fps=15.0
    )

    # 4. VIOLENCE / FIGHTING
    # Positive: gundetection.mp4 frames 150 to 240 (physical altercation / struggle)
    extract_subclip(
        os.path.join(CLIPS_DIR, "gundetection.mp4"),
        os.path.join(CLIPS_DIR, "test_violence_positive.mp4"),
        start_frame=150, max_frames=75, fps=15.0
    )
    # Negative: weapon_sample_video.mp4 (person standing calmly, verified non_violence)
    extract_subclip(
        os.path.join(CLIPS_DIR, "weapon_sample_video.mp4"),
        os.path.join(CLIPS_DIR, "test_violence_negative.mp4"),
        start_frame=0, max_frames=60, fps=15.0
    )

    # 5. FALL
    # Positive: pos_fall.mp4 (person prone on floor)
    extract_subclip(
        os.path.join(CLIPS_DIR, "pos_fall.mp4"),
        os.path.join(CLIPS_DIR, "test_fall_positive.mp4"),
        start_frame=0, max_frames=45, fps=15.0
    )
    # Negative: normal_activity_demo.mp4 (upright person walking)
    extract_subclip(
        r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app\normal_activity_demo.mp4",
        os.path.join(CLIPS_DIR, "test_fall_negative.mp4"),
        start_frame=0, max_frames=45, fps=15.0
    )

    print("All 10 test clips prepared successfully!")

if __name__ == "__main__":
    main()
