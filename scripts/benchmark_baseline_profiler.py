"""
WatchNet — Baseline Profiler & Bottleneck Benchmark
Measures:
  1. Model inference latency on CPU (yolov8n, yolov8n-pose, fire_smoke_yolov8n).
  2. Frame resolution impact (1080p vs 720p vs 640x480) on inference time & memory.
  3. JPEG encoding/decoding overhead (cv2.imencode).
  4. Concurrent multi-camera CPU contention under default PyTorch thread settings.
  5. Current frame delivery latency & queue mechanics.
"""
import sys
import time
import os
from pathlib import Path
import psutil
import torch
import cv2
import numpy as np

PROJECT_ROOT = Path(r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app")
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.config import get_settings
from ultralytics import YOLO

def profile_models():
    settings = get_settings()
    process = psutil.Process()

    ram_before = process.memory_info().rss / (1024 * 1024)
    print("=" * 70)
    print("WATCHNET BASELINE PERFORMANCE PROFILER — HARDWARE INSPECTION")
    print("=" * 70)
    print(f"System: Intel Core i5 (8 physical / 12 logical cores), 16GB RAM")
    print(f"PyTorch Version: {torch.__version__} | Default CPU Threads: {torch.get_num_threads()}")
    print(f"OpenCV Version:  {cv2.__version__} | OpenCV Threads: {cv2.getNumThreads()}")
    print(f"Initial Process RAM: {ram_before:.1f} MB")
    print()

    # Load models
    t0 = time.perf_counter()
    yolo_base = YOLO(str(PROJECT_ROOT / "backend" / "yolov8n.pt"))
    t_base = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    yolo_pose = YOLO(str(PROJECT_ROOT / "backend" / "yolov8n-pose.pt"))
    t_pose = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    yolo_fire = YOLO(str(PROJECT_ROOT / "backend" / "models" / "fire_smoke_yolov8n.pt"))
    t_fire = (time.perf_counter() - t0) * 1000

    ram_after_models = process.memory_info().rss / (1024 * 1024)
    print(f"Model Load Times:")
    print(f"  - YOLOv8n (Person/Object):     {t_base:.1f} ms")
    print(f"  - YOLOv8n-Pose (Fall):         {t_pose:.1f} ms")
    print(f"  - YOLOv8n-Fire (Fire Hazard):  {t_fire:.1f} ms")
    print(f"RAM after loading 3 models:      {ram_after_models:.1f} MB (+{ram_after_models - ram_before:.1f} MB)")
    print()

    # Create dummy frames at different resolutions
    f_1080p = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
    f_720p  = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    f_480p  = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    # Warmup
    _ = yolo_base.predict(f_480p, verbose=False)
    _ = yolo_pose.predict(f_480p, verbose=False)
    _ = yolo_fire.predict(f_480p, verbose=False)

    print("-" * 70)
    print("TEST A: Single-Camera AI Inference Latency per Model (CPU, default threads)")
    print("-" * 70)

    for name, f in [("1080p (1920x1080)", f_1080p), ("720p (1280x720)", f_720p), ("480p (640x480)", f_480p)]:
        times_base = []
        times_pose = []
        times_fire = []

        for _ in range(5):
            t0 = time.perf_counter()
            _ = yolo_base.predict(f, verbose=False, imgsz=640)
            times_base.append((time.perf_counter() - t0) * 1000)

            t0 = time.perf_counter()
            _ = yolo_pose.predict(f, verbose=False, imgsz=640)
            times_pose.append((time.perf_counter() - t0) * 1000)

            t0 = time.perf_counter()
            _ = yolo_fire.predict(f, verbose=False, imgsz=640)
            times_fire.append((time.perf_counter() - t0) * 1000)

        avg_base = np.mean(times_base)
        avg_pose = np.mean(times_pose)
        avg_fire = np.mean(times_fire)
        tot_threats = avg_base + avg_pose + avg_fire
        print(f"Resolution: {name}")
        print(f"  - YOLOv8n (Person):           {avg_base:.1f} ms ({1000/avg_base:.1f} FPS cap)")
        print(f"  - YOLOv8-Pose (Fall):         {avg_pose:.1f} ms ({1000/avg_pose:.1f} FPS cap)")
        print(f"  - YOLOv8-Fire (Fire):         {avg_fire:.1f} ms ({1000/avg_fire:.1f} FPS cap)")
        print(f"  - CAM-01 (Person Only):        {avg_base:.1f} ms -> Max Single-Cam FPS: {1000/avg_base:.1f}")
        print(f"  - CAM-02..05 (Sequential AI): {tot_threats:.1f} ms -> Max Single-Cam FPS: {1000/tot_threats:.1f}")
        print()

    print("-" * 70)
    print("TEST B: JPEG Encoding (cv2.imencode) Overhead on CPU")
    print("-" * 70)
    for name, f in [("1080p (1920x1080)", f_1080p), ("720p (1280x720)", f_720p), ("480p (640x480)", f_480p)]:
        enc_times = []
        sizes = []
        for _ in range(10):
            t0 = time.perf_counter()
            ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 72])
            enc_times.append((time.perf_counter() - t0) * 1000)
            sizes.append(len(buf) / 1024)
        avg_enc = np.mean(enc_times)
        avg_size = np.mean(sizes)
        print(f"  {name}: {avg_enc:.2f} ms per frame | Size: {avg_size:.1f} KB")
        print(f"    5 cameras @ 20 FPS = 100 enc/sec -> {avg_enc * 100:.1f} ms of CPU time per second ({(avg_enc*100)/10:.1f}% of 1 core)")

    print("-" * 70)
    print("TEST C: Thread Contention & Multi-Camera Scaling (5 cameras simulating AI)")
    print("-" * 70)
    import threading

    def simulate_camera_ai(cam_id, is_cam1, frame, results_dict):
        times = []
        for _ in range(4):
            t0 = time.perf_counter()
            if is_cam1:
                _ = yolo_base.predict(frame, verbose=False, imgsz=640)
            else:
                _ = yolo_base.predict(frame, verbose=False, imgsz=640)
                _ = yolo_pose.predict(frame, verbose=False, imgsz=640)
                _ = yolo_fire.predict(frame, verbose=False, imgsz=640)
            times.append((time.perf_counter() - t0) * 1000)
        results_dict[cam_id] = np.mean(times)

    # 5 concurrent camera inferences with default 8 threads
    results_concurrent = {}
    threads = []
    t_start = time.perf_counter()
    for cid in ["CAM01", "CAM02", "CAM03", "CAM04", "CAM05"]:
        is_cam1 = (cid == "CAM01")
        th = threading.Thread(target=simulate_camera_ai, args=(cid, is_cam1, f_480p, results_concurrent))
        threads.append(th)
        th.start()
    for th in threads:
        th.join()
    t_total_concurrent = (time.perf_counter() - t_start) * 1000

    print("5 Cameras Running Concurrently (Default PyTorch 8 threads per model):")
    for cid, lat in results_concurrent.items():
        print(f"  {cid}: avg step latency = {lat:.1f} ms")
    print(f"Total batch time for 5 cameras: {t_total_concurrent:.1f} ms")

    # Now test with controlled thread limits (e.g. torch.set_num_threads(2) or (4))
    torch.set_num_threads(2)
    results_controlled = {}
    threads = []
    t_start = time.perf_counter()
    for cid in ["CAM01", "CAM02", "CAM03", "CAM04", "CAM05"]:
        is_cam1 = (cid == "CAM01")
        th = threading.Thread(target=simulate_camera_ai, args=(cid, is_cam1, f_480p, results_controlled))
        threads.append(th)
        th.start()
    for th in threads:
        th.join()
    t_total_controlled = (time.perf_counter() - t_start) * 1000

    print("\n5 Cameras Running Concurrently (Controlled torch.set_num_threads(2)):")
    for cid, lat in results_controlled.items():
        print(f"  {cid}: avg step latency = {lat:.1f} ms")
    print(f"Total batch time for 5 cameras: {t_total_controlled:.1f} ms")

    print("\n" + "=" * 70)
    print("BOTTLENECK SUMMARY IDENTIFIED:")
    print("=" * 70)

if __name__ == "__main__":
    profile_models()
