"""WatchNet — Quick pipeline verification script."""
import requests
import json
import time

base = "http://127.0.0.1:8000"

# Login
r = requests.post(f"{base}/api/auth/login",
                  json={"email": "admin@watchnet.local", "password": "admin123"})
token = r.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}
print(f"Login OK: {r.json()['user']['name']}")

# Wait for latest video to finish
for attempt in range(10):
    videos = requests.get(f"{base}/api/videos", headers=headers).json()
    processing = [v for v in videos if v["status"] == "processing"]
    if not processing:
        break
    print(f"  Waiting for {len(processing)} video(s) to finish processing...")
    time.sleep(3)

# Show all videos
videos = requests.get(f"{base}/api/videos", headers=headers).json()
print(f"\nVideos ({len(videos)}):")
for v in videos:
    print(f"  #{v['id']} {v['filename']} | status={v['status']} | "
          f"frames={v['frame_count']} | duration={v['duration_sec']}s | "
          f"camera={v['camera_name']}")

# Show incidents
data = requests.get(f"{base}/api/incidents", headers=headers,
                    params={"limit": 20}).json()
print(f"\nIncidents ({data['total']}):")
for inc in data["items"]:
    print(f"  #{inc['id']} {inc['threat_type']:10s} sev={inc['severity']:8s} "
          f"conf={inc['confidence']:.0%} t={inc['timestamp_sec']}s "
          f"cam={inc['camera_name']} ack={inc['acknowledged']}")
    if inc["evidence_path"]:
        print(f"       evidence: {inc['evidence_path']}")

# Stats
stats = requests.get(f"{base}/api/incidents/stats", headers=headers).json()
print("\nStats:")
print(json.dumps(stats, indent=2))
