import urllib.request
import urllib.parse
import json
import numpy as np
import cv2

def run():
    # 1. Login
    payload = json.dumps({'email': 'admin@watchnet.local', 'password': 'admin123'}).encode('utf-8')
    req = urllib.request.Request(
        'http://127.0.0.1:8000/api/auth/login',
        data=payload,
        headers={'Content-Type': 'application/json'}
    )
    with urllib.request.urlopen(req) as resp:
        res = json.loads(resp.read().decode())
        token = res.get('access_token') or res.get('token')
    print('SUCCESS: Authenticated as admin. Token obtained.')

    # 2. Query cameras list
    req2 = urllib.request.Request('http://127.0.0.1:8000/api/live/cameras', headers={'Authorization': f'Bearer {token}'})
    with urllib.request.urlopen(req2) as resp2:
        cams = json.loads(resp2.read().decode())
    print(f'SUCCESS: Retrieved {len(cams)} camera configurations:')
    for c in cams:
        print(f"  • {c.get('name')}: {c.get('label')} | Type={c.get('stream_type')} | Status={c.get('status')} | Active={c.get('is_active')}")

    # 3. Test sending a frame to WATCHNET-CAM-05 (Laptop Webcam endpoint)
    # Generate a dummy test frame
    test_img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(test_img, "WATCHNET LIVE TEST", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    _, buf = cv2.imencode('.jpg', test_img)
    frame_bytes = buf.tobytes()

    req3 = urllib.request.Request(
        'http://127.0.0.1:8000/api/live/cameras/WATCHNET-CAM-05/frame',
        data=frame_bytes,
        headers={'Content-Type': 'image/jpeg', 'Authorization': f'Bearer {token}'}
    )
    with urllib.request.urlopen(req3) as resp3:
        frame_res = json.loads(resp3.read().decode())
    print('SUCCESS: Pushed frame to WATCHNET-CAM-05 endpoint.')
    print(f"  Response: status={frame_res.get('status')}, camera={frame_res.get('camera')}, events={len(frame_res.get('events', []))}")

if __name__ == '__main__':
    run()
