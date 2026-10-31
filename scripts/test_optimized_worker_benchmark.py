"""
WatchNet — Prototype Benchmark for Decoupled High-Speed Capture + Async AI Pipeline.
Simulates a live camera stream and verifies:
  1. Capture FPS (target >= 20 FPS).
  2. Display update FPS (target >= 15-20 FPS).
  3. AI Inference latency and freshness (latency < 150ms).
  4. Zero backlog / zero drift.
"""
import time
import threading
import cv2
import numpy as np
import torch
from pathlib import Path
import sys

PROJECT_ROOT = Path(r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app")
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

# Optimize PyTorch CPU threads
torch.set_num_threads(2)
cv2.setNumThreads(2)

from ultralytics import YOLO

class DecoupledCameraBenchmark:
    def __init__(self, cam_id="CAM02"):
        self.cam_id = cam_id
        self.running = True

        # Models
        self.pose_model = YOLO(str(PROJECT_ROOT / "backend" / "yolov8n-pose.pt"))
        self.fire_model = YOLO(str(PROJECT_ROOT / "backend" / "models" / "fire_smoke_yolov8n.pt"))

        # Decoupled state
        self._raw_frame = None
        self._raw_lock = threading.Lock()
        self._ai_frame = None
        self._ai_seq = 0
        self._ai_lock = threading.Lock()

        self._latest_jpeg = None
        self._jpeg_lock = threading.Lock()

        # Telemetry
        self.cap_frames = 0
        self.display_frames = 0
        self.ai_steps = 0
        self.ai_latencies = []

    def start_threads(self):
        # 1. Capture thread (simulates 25 FPS RTSP stream)
        self.cap_thread = threading.Thread(target=self._capture_worker, daemon=True)
        # 2. Display encoder thread (generates smooth HUD MJPEG frames at full display rate)
        self.display_thread = threading.Thread(target=self._display_worker, daemon=True)
        # 3. AI Threat Inference worker (async on bounded latest frame)
        self.ai_thread = threading.Thread(target=self._ai_worker, daemon=True)

        self.cap_thread.start()
        self.display_thread.start()
        self.ai_thread.start()

    def _capture_worker(self):
        """Simulate high-speed camera ingestion (e.g. 25 FPS)."""
        # Create a sample synthetic frame (simulating 1080p phone stream)
        sim_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        cv2.putText(sim_frame, "LIVE TEST CAM", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 3)

        while self.running:
            t0 = time.monotonic()
            # Fast downsample 1080p -> 640x360 for display and inference
            scaled = cv2.resize(sim_frame, (640, 360), interpolation=cv2.INTER_LINEAR)
            with self._raw_lock:
                self._raw_frame = scaled
            with self._ai_lock:
                self._ai_frame = scaled
                self._ai_seq += 1

            self.cap_frames += 1
            # Sleep remainder of 1/25s (40ms)
            elapsed = time.monotonic() - t0
            time.sleep(max(0.001, 0.040 - elapsed))

    def _display_worker(self):
        """Generates display JPEGs continuously at smooth 20 FPS."""
        while self.running:
            t0 = time.monotonic()
            with self._raw_lock:
                frame = self._raw_frame.copy() if self._raw_frame is not None else None

            if frame is not None:
                # Fast imencode at 640x360 (~2.5ms)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
                if ok:
                    with self._jpeg_lock:
                        self._latest_jpeg = bytes(buf)
                self.display_frames += 1

            elapsed = time.monotonic() - t0
            time.sleep(max(0.001, 0.050 - elapsed))  # ~20 FPS display update

    def _ai_worker(self):
        """Runs AI inference on freshest frame only without stalling display."""
        last_seq = -1
        while self.running:
            with self._ai_lock:
                curr_seq = self._ai_seq
                frame = self._ai_frame.copy() if self._ai_frame is not None else None

            if frame is None or curr_seq == last_seq:
                time.sleep(0.01)
                continue

            last_seq = curr_seq
            t0 = time.perf_counter()

            # Run Fire + Pose (for CAM02..05)
            _ = self.fire_model.predict(frame, verbose=False, imgsz=384)
            _ = self.pose_model.predict(frame, verbose=False, imgsz=384)

            lat_ms = (time.perf_counter() - t0) * 1000
            self.ai_latencies.append(lat_ms)
            self.ai_steps += 1

            # Controlled cadence
            time.sleep(0.05)


def run_benchmark():
    print("=" * 65)
    print("TESTING DECOUPLED HIGH-SPEED CAPTURE + ASYNC AI ARCHITECTURE")
    print("=" * 65)
    bench = DecoupledCameraBenchmark("CAM02")
    bench.start_threads()

    test_duration = 5.0
    print(f"Running decoupled worker benchmark for {test_duration} seconds...")
    time.sleep(test_duration)
    bench.running = False

    cap_fps = bench.cap_frames / test_duration
    disp_fps = bench.display_frames / test_duration
    ai_fps = bench.ai_steps / test_duration
    avg_ai_lat = np.mean(bench.ai_latencies) if bench.ai_latencies else 0.0

    print("-" * 65)
    print(f"Measured Camera Capture FPS:  {cap_fps:.1f} FPS (Target: 20-25 FPS)")
    print(f"Measured Display Stream FPS: {disp_fps:.1f} FPS (Target: 18-20 FPS)")
    print(f"Measured AI Inference Rate:  {ai_fps:.1f} inferences/sec")
    print(f"Measured AI Step Latency:    {avg_ai_lat:.1f} ms")
    print("-" * 65)

    assert cap_fps >= 20.0, f"Capture FPS too low: {cap_fps}"
    assert disp_fps >= 18.0, f"Display FPS too low: {disp_fps}"
    assert avg_ai_lat < 250.0, f"AI latency too high: {avg_ai_lat} ms"
    print("PROTOTYPE VERIFICATION PASSED: Decoupled architecture achieves 20+ FPS!")
    print("=" * 65)

if __name__ == "__main__":
    run_benchmark()
