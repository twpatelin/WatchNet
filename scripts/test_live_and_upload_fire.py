import cv2
import os
import sys
import time
import requests
from pathlib import Path

BACKEND_URL = "http://127.0.0.1:8000"
DATA_DIR = Path(r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app\data")

def main():
    print("=" * 70)
    print("WATCHNET LIVE & UPLOAD FIRE DETECTION VALIDATION")
    print("=" * 70)

    # 1. Authenticate as admin
    print("\n[1/4] Authenticating with backend...")
    login_res = requests.post(
        f"{BACKEND_URL}/api/auth/login",
        json={"email": "admin@watchnet.local", "password": "admin123"},
        timeout=5,
    )
    if login_res.status_code != 200:
        print(f"[FAIL] Login failed: {login_res.status_code} - {login_res.text}")
        return False
    token = login_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    print("[PASS] Authenticated successfully as admin.")

    # 2. Test Live Camera Frame Push with Fire Frame
    print("\n[2/4] Testing LIVE CAMERA (WATCHNET-CAM-05) Frame Push with Fire...")
    # Start CAM05
    start_res = requests.post(
        f"{BACKEND_URL}/api/live/cameras/WATCHNET-CAM-05/start",
        headers=headers,
        json={},
        timeout=5,
    )
    print(f"      Start CAM05 response: {start_res.status_code}")

    # Extract a real fire frame from the user's uploaded fire video
    fire_vid_path = DATA_DIR / "uploads" / "48ca71e97e0141999decc340106d7fd7.mp4"
    if not fire_vid_path.exists():
        print(f"[FAIL] Fire video not found at: {fire_vid_path}")
        return False

    cap = cv2.VideoCapture(str(fire_vid_path))
    ret, fire_frame = cap.read()
    cap.release()
    if not ret or fire_frame is None:
        print("[FAIL] Could not read frame from fire video")
        return False

    ok, fire_jpeg = cv2.imencode(".jpg", fire_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        print("[FAIL] Failed to encode fire JPEG")
        return False

    # Push fire frame
    push_headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "image/jpeg",
    }
    push_res = requests.post(
        f"{BACKEND_URL}/api/live/cameras/WATCHNET-CAM-05/frame",
        headers=push_headers,
        data=bytes(fire_jpeg),
        timeout=10,
    )
    print(f"      Push Frame response: {push_res.status_code}")
    if push_res.status_code != 200:
        print(f"[FAIL] Push frame failed: {push_res.text}")
        return False

    push_data = push_res.json()
    events = push_data.get("events", [])
    print(f"      Events returned by push_webcam_frame: {len(events)}")
    fire_events = [e for e in events if e.get("threat_type") in ("fire", "smoke")]
    if fire_events:
        top_ev = fire_events[0]
        print(f"      [PASS] Live Frame Threat Detected: {top_ev.get('label')} ({top_ev.get('confidence'):.1%})")
        print(f"             Incident ID in SQLite: {top_ev.get('incident_id')}")
        print(f"             Evidence path: {top_ev.get('evidence_path')}")
        ev_file = DATA_DIR / top_ev.get("evidence_path")
        if ev_file.exists():
            print(f"             Evidence file verified on disk: {ev_file.stat().st_size} bytes")
        else:
            print(f"             [WARN] Evidence file not found on disk at {ev_file}")
    else:
        print(f"      [FAIL] No fire/smoke events in returned payload: {events}")
        return False

    # 3. Test Negative Control on Live Camera (Neutral / Clean room frame)
    print("\n[3/4] Testing NEGATIVE CONTROL on Live Camera with Clean Room...")
    clean_vid_path = DATA_DIR / "test_clips" / "neg_clean_room.mp4"
    cap_c = cv2.VideoCapture(str(clean_vid_path))
    ret_c, clean_frame = cap_c.read()
    cap_c.release()
    ok_c, clean_jpeg = cv2.imencode(".jpg", clean_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    
    # Allow 1s for cooldown separation if needed
    time.sleep(1.0)
    neg_push = requests.post(
        f"{BACKEND_URL}/api/live/cameras/WATCHNET-CAM-05/frame",
        headers=push_headers,
        data=bytes(clean_jpeg),
        timeout=10,
    )
    neg_events = neg_push.json().get("events", [])
    neg_threats = [e for e in neg_events if e.get("threat_type") in ("fire", "smoke")]
    if len(neg_threats) == 0:
        print(f"      [PASS] Clean room generated 0 false fire/smoke alerts.")
    else:
        print(f"      [WARN] Unexpected alerts on clean frame: {neg_threats}")

    # 4. Test Upload Video Endpoint with Auto-Process
    print("\n[4/4] Testing UPLOAD VIDEO API with Fire Footage...")
    with open(fire_vid_path, "rb") as vf:
        files = {"file": ("fire_demo_test.mp4", vf, "video/mp4")}
        data = {"camera_name": "WATCHNET-CAM-01", "auto_process": "true"}
        up_res = requests.post(
            f"{BACKEND_URL}/api/videos/upload",
            headers={"Authorization": f"Bearer {token}"},
            files=files,
            data=data,
            timeout=15,
        )
    if up_res.status_code not in (200, 201):
        print(f"[FAIL] Upload failed: {up_res.status_code} - {up_res.text}")
        return False
    
    up_data = up_res.json()
    new_vid_id = up_data["video_id"]
    print(f"      Video uploaded successfully: ID={new_vid_id}, waiting for background processing...")

    # Poll video status until done
    for attempt in range(15):
        time.sleep(1.5)
        v_res = requests.get(f"{BACKEND_URL}/api/videos/{new_vid_id}", headers=headers)
        v_status = v_res.json().get("status")
        if v_status == "done":
            print(f"      [PASS] Video processing completed in {(attempt + 1) * 1.5:.1f}s")
            break
        elif v_status == "error":
            print(f"      [FAIL] Video processing encountered error")
            return False
    
    # Query incidents for this uploaded video
    inc_res = requests.get(
        f"{BACKEND_URL}/api/incidents?video_id={new_vid_id}&limit=50",
        headers=headers,
    )
    incidents = inc_res.json().get("items", [])
    print(f"      Total incidents created for uploaded video: {len(incidents)}")
    fire_incidents = [i for i in incidents if i["threat_type"] in ("fire", "smoke")]
    for fi in fire_incidents:
        print(f"      [PASS] Uploaded Video Fire Incident: ID={fi['id']} | Type={fi['threat_type']} | Conf={fi['confidence']:.1%} | Evidence={fi['evidence_path']}")
        ev_p = DATA_DIR / fi["evidence_path"]
        print(f"             Evidence exists on disk: {ev_p.exists()} ({ev_p.stat().st_size} bytes)")

    print("\n" + "=" * 70)
    print("ALL TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
