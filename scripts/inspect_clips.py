import cv2
import os
import sys

sys.path.insert(0, r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app\backend")
from app.core.pipeline import detect_frame
from app.core.threat_engine import analyze_frame_threats

def inspect_video(video_path, sample_rate=25):
    print("=" * 60)
    print(f"Inspecting: {os.path.basename(video_path)}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Failed to open video")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"FPS: {fps:.1f}, Frames: {total_frames}, Duration: {total_frames/fps:.1f}s")
    
    idx = 0
    threat_counts = {}
    tracker_state = {}
    sampled = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx % sample_rate == 0:
            sampled += 1
            sec = idx / fps
            raw = detect_frame(frame, conf=0.35)
            threats, normal = analyze_frame_threats(frame, raw, sec, tracker_state)
            for t in threats:
                tt = t.threat_type
                lbl = t.label
                conf = t.confidence
                key = f"{tt} - {lbl}"
                if key not in threat_counts:
                    threat_counts[key] = []
                threat_counts[key].append((idx, sec, conf, t.details))
        idx += 1
    cap.release()
    
    print(f"Sampled {sampled} frames.")
    if not threat_counts:
        print("No threats detected in sampled frames.")
    else:
        for k, hits in threat_counts.items():
            max_conf = max(h[2] for h in hits)
            print(f"  {k}: {len(hits)} hits, max conf: {max_conf:.3f}, sample frames: {[h[0] for h in hits[:5]]}")

if __name__ == "__main__":
    clips_dir = r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app\data\test_clips"
    for name in ["knife_input_video.mp4", "smoke_sample_video.mp4", "pos_smoke_dfire.mp4", "gundetection.mp4", "pos_fall.mp4"]:
        p = os.path.join(clips_dir, name)
        if os.path.exists(p):
            inspect_video(p, sample_rate=20)
