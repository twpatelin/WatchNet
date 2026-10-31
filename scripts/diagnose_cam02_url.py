"""
WatchNet — Diagnostic Script for CAM-02 Stream URL
Target: http://10.77.24.44:8080/video
"""
import os
import sys
import socket
import subprocess
import time
import urllib.request
import urllib.error

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))

import cv2

TARGET_IP = "10.77.24.44"
TARGET_PORT = 8080
BASE_URL = f"http://{TARGET_IP}:{TARGET_PORT}"
VIDEO_URL = f"{BASE_URL}/video"

def run_diagnostics():
    print("=" * 70)
    print("WATCHNET CAM-02 STREAM URL DIAGNOSTIC REPORT")
    print(f"Target Stream URL: {VIDEO_URL}")
    print(f"Target IP:         {TARGET_IP}")
    print(f"Target Port:       {TARGET_PORT}")
    print("=" * 70)

    results = {}

    # 1. Ping Test via Windows system ping (3 packets)
    print("\n[STEP 1] ICMP Ping Test to Phone (10.77.24.44)...")
    try:
        proc = subprocess.run(["ping", "-n", "3", "-w", "1500", TARGET_IP], capture_output=True, text=True, timeout=8)
        ping_output = proc.stdout
        ping_ok = (proc.returncode == 0 and "TTL=" in ping_output)
        print("Ping output summary:")
        for line in ping_output.splitlines():
            if any(k in line for k in ["Packets:", "TTL=", "Destination", "timed out", "Approximate"]):
                print(f"  {line.strip()}")
        results["ping_ok"] = ping_ok
        print(f"-> Step 1 Result: {'REACHABLE' if ping_ok else 'UNREACHABLE / PACKET LOSS'}")
    except Exception as e:
        print(f"Ping execution error: {e}")
        results["ping_ok"] = False

    # 2. TCP Port 8080 Reachability
    print(f"\n[STEP 2] TCP Socket Connection Test to {TARGET_IP}:{TARGET_PORT}...")
    tcp_ok = False
    for timeout_val in [1.5, 3.0, 5.0]:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout_val)
        t0 = time.time()
        try:
            s.connect((TARGET_IP, TARGET_PORT))
            s.close()
            dt = time.time() - t0
            print(f"  Connected to {TARGET_IP}:{TARGET_PORT} in {dt:.3f}s (timeout={timeout_val}s) -> SUCCESS")
            tcp_ok = True
            break
        except Exception as err:
            dt = time.time() - t0
            print(f"  Attempt with timeout={timeout_val}s failed after {dt:.3f}s: {err}")
    results["tcp_ok"] = tcp_ok
    print(f"-> Step 2 Result: {'PORT 8080 OPEN' if tcp_ok else 'PORT 8080 UNREACHABLE'}")

    # 3. HTTP GET to root /
    print(f"\n[STEP 3] HTTP Request to Root Dashboard ({BASE_URL}/)...")
    http_root_ok = False
    try:
        req = urllib.request.Request(f"{BASE_URL}/", headers={"User-Agent": "WatchNet-Diagnostic/1.0"})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            code = resp.status
            ctype = resp.headers.get("Content-Type", "")
            data = resp.read(256).decode("utf-8", errors="ignore")
            print(f"  HTTP Status: {code}")
            print(f"  Content-Type: {ctype}")
            print(f"  HTML Title / Snippet: {data[:120].strip()}")
            http_root_ok = (code == 200)
    except Exception as err:
        print(f"  HTTP Root Request Error: {err}")
    results["http_root_ok"] = http_root_ok
    print(f"-> Step 3 Result: {'HTTP 200 OK' if http_root_ok else 'HTTP FAILED'}")

    # 4. HTTP GET to /video stream endpoint
    print(f"\n[STEP 4] HTTP Stream Endpoint Probe ({VIDEO_URL})...")
    http_video_ok = False
    try:
        req = urllib.request.Request(VIDEO_URL, headers={"User-Agent": "WatchNet-Diagnostic/1.0"})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            code = resp.status
            ctype = resp.headers.get("Content-Type", "")
            print(f"  HTTP Status: {code}")
            print(f"  Content-Type: {ctype}")
            is_mjpeg = ("multipart/x-mixed-replace" in ctype or "video" in ctype or "image/jpeg" in ctype)
            chunk = resp.read(2048)
            print(f"  Received {len(chunk)} bytes stream header")
            has_jpeg = (b"\xff\xd8" in chunk)
            print(f"  Contains JPEG SOI marker (FF D8): {has_jpeg}")
            http_video_ok = (code == 200 and (is_mjpeg or has_jpeg))
    except Exception as err:
        print(f"  HTTP /video Request Error: {err}")
    results["http_video_ok"] = http_video_ok
    print(f"-> Step 4 Result: {'VALID STREAM ENDPOINT' if http_video_ok else 'ENDPOINT FAILED'}")

    # 5. OpenCV VideoCapture Frame Decoding Test
    print(f"\n[STEP 5] OpenCV VideoCapture Frame Decoding with FFMPEG Backend...")
    cv_ok = False
    for backend_name, backend_flag in [("CAP_FFMPEG", cv2.CAP_FFMPEG), ("CAP_ANY", cv2.CAP_ANY)]:
        print(f"  Testing VideoCapture with {backend_name}...")
        t_start = time.time()
        cap = cv2.VideoCapture(VIDEO_URL, backend_flag)
        opened = cap.isOpened()
        open_time = time.time() - t_start
        print(f"    isOpened(): {opened} (took {open_time:.3f}s)")
        if opened:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                print(f"    First frame successfully decoded: {w}x{h} px")
                # Test dynamic frame arrival over 1 second
                frame_count = 0
                t_frames = time.time()
                while time.time() - t_frames < 1.0:
                    ok_f, f = cap.read()
                    if ok_f and f is not None:
                        frame_count += 1
                measured_fps = frame_count / (time.time() - t_frames)
                print(f"    Continuously received {frame_count} frames in 1.0s ({measured_fps:.1f} FPS)")
                cv_ok = True
                cap.release()
                break
            else:
                print("    cap.read() returned False or empty frame")
        cap.release()
    results["cv_ok"] = cv_ok
    print(f"-> Step 5 Result: {'DECODING SUCCESSFUL' if cv_ok else 'OPENCV DECODING FAILED'}")

    print("\n" + "=" * 70)
    print("DIAGNOSTIC SUMMARY & ROOT CAUSE CLASSIFICATION")
    print("=" * 70)
    for k, v in results.items():
        print(f"  {k:15}: {'PASS' if v else 'FAIL'}")

    return results

if __name__ == "__main__":
    run_diagnostics()
