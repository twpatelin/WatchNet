# WatchNet — Guide to Run on Another Laptop

**WatchNet: Intelligent Video Surveillance and Threat Detection System**  
**Final-Year B.E. Project Package**

This package contains the complete, self-contained WatchNet application ready to run on any other Windows laptop.

---

## 1. System Requirements

Ensure the target laptop has the following free prerequisites installed:

1. **Python 3.10 or 3.11 (64-bit)**
   - Download from [python.org](https://www.python.org/downloads/)
   - ⚠️ **IMPORTANT:** During installation, check the box:  
     **☑ Add python.exe to PATH**
2. **Node.js (v18, v20, or later LTS)**
   - Download from [nodejs.org](https://nodejs.org/)
   - Required for the React/Vite frontend server.
3. **Web Browser:** Google Chrome, Microsoft Edge, or Mozilla Firefox.

---

## 2. One-Time Setup (5 Minutes)

1. Extract the downloaded `watchnet-app` folder to any convenient location (e.g. `C:\WatchNet` or `C:\Users\<YourName>\watchnet-app`).
2. Open the extracted folder.
3. Double-click:
   ```
   setup_environment.bat
   ```
4. The setup assistant will automatically:
   - Create a Python virtual environment in `backend\venv\`.
   - Upgrade `pip` and install all backend requirements (FastAPI, PyTorch, OpenCV, Ultralytics YOLOv8, etc.).
   - Run `npm install` in `frontend\` to download all React modules.
   - Display `"Setup Complete!"` when finished.

---

## 3. Launching WatchNet (1-Click)

Whenever you want to run WatchNet:

1. Double-click:
   ```
   start_watchnet.bat
   ```
2. Two command prompt windows will open in the background:
   - **WatchNet Backend** (FastAPI server running at `http://127.0.0.1:8000`)
   - **WatchNet Frontend** (Vite development server running at `http://localhost:5173`)
3. WatchNet will automatically launch in your default web browser at:
   ```
   http://localhost:5173
   ```
4. **To stop WatchNet:** Simply close the two terminal windows.

---

## 4. Login Credentials

Use any of the pre-configured accounts (or click the quick-fill buttons on the login screen):

| Role | Email | Password | Access Level |
|:---|:---|:---|:---|
| **Admin** | `admin@watchnet.local` | `admin123` | Full control, live monitoring, incident acknowledgment |
| **Operator** | `operator@watchnet.local` | `operator123` | Monitoring & incident acknowledgment |
| **Viewer** | `viewer@watchnet.local` | `viewer123` | Read-only access |

---

## 5. Live Camera Setup Guide

### Camera Channel Responsibilities
- **WATCHNET-CAM-01:** Person Presence Detection ONLY.
- **WATCHNET-CAM-02 to 05:** Three Core Threats ONLY (Fire, Fall, and Restricted-Zone Intrusion). Normal pedestrians outside the zone are tracked on the HUD without false alarms.
- **WATCHNET-CAM-05:** Built-in Laptop Webcam.

### A. Testing Laptop Webcam (CAM-05)
1. On the **Live Monitoring** page, scroll to **WATCHNET-CAM-05**.
2. Click **Start Monitoring**.
3. Allow the browser camera permission when prompted. Live webcam video and AI detection start immediately!

### B. Testing Android Phones as IP Webcams (CAM-01 to CAM-04)
1. Install **IP Webcam** (by Pavel Khlebovich) from Google Play Store on your Android phone.
2. Connect both the laptop and phone to the **same Wi-Fi network** (or connect laptop to your phone's Mobile Hotspot).
3. Open IP Webcam on the phone, scroll to the bottom, and tap **"Start server"**.
4. The phone screen will display an IPv4 URL (e.g. `http://192.168.43.25:8080` or `http://10.x.x.x:8080`).
5. In WatchNet:
   - Click the ⚙️ (Settings) button on the camera card (e.g. CAM-02 or CAM-03).
   - In **Stream URL**, enter the URL shown on the phone (e.g. `http://192.168.43.25:8080/video`).
   - Click **Test Connection** (WatchNet auto-detects the stream format).
   - Click **Save Configuration**, then click **Start Monitoring**.
6. **If the phone video appears sideways:**
   - Click the **Quick Rotate button** on the camera card header (`0°` -> `90°` -> `180°` -> `270°`).
   - The stream snaps upright in 1 click, and AI models immediately begin processing upright coordinates!

---

## 6. Offline Testing Without Phones (Test Videos)

You can test all AI detection capabilities immediately using the included test clips in `data\test_clips\`:

1. Go to the **Videos** tab in WatchNet.
2. Drag and drop any clip from `data\test_clips\` into the upload area:
   - `pos_fire.mp4` — Validates genuine fire flame detection.
   - `pos_fall.mp4` — Validates person fall emergency detection.
   - `pos_smoke_dfire.mp4` — Validates smoke elimination (zero false smoke alerts).
   - `gundetection.mp4` — Validates weapon detection.
3. Click **Upload Video**.
4. The system processes the video and automatically generates incident cards with annotated evidence in the **Incidents** tab and updates the **Dashboard** charts.

---

## 7. Running the Automated Test Suite

To verify the installation on the new laptop, open a terminal in the project directory and run:

```powershell
# Activate backend virtual environment
.\backend\venv\Scripts\Activate.ps1

# Run active detectors & smoke elimination test
python scripts\test_active_detectors_no_smoke.py

# Run stream orientation & live telemetry test
python scripts\test_orientation_and_telemetry.py

# Run false positive immunity audit
python scripts\test_false_positive_immunity.py
```

All test suites should pass with `100% SUCCESS`.

---

## 8. Troubleshooting FAQs

- **Q: `'python'` or `'pip'` is not recognized in command prompt.**  
  *Fix:* Python was installed without checking "Add python.exe to PATH". Re-run the Python installer, select "Modify", and check "Add Python to environment variables".
- **Q: `'npm'` is not recognized.**  
  *Fix:* Install Node.js LTS from [nodejs.org](https://nodejs.org) and restart your command prompt.
- **Q: Camera card stays on "Connecting..." or "Buffering...".**  
  *Fix:* Ensure laptop and phone are on the exact same Wi-Fi network or mobile hotspot. Check that Windows Defender Firewall is not blocking Python or port 8080.
- **Q: Why does CAM-03 show "DETECTIONS: 0" when a person walks past?**  
  *Answer:* CAM-02 through CAM-05 monitor **Fire, Fall, and Restricted-Zone Intrusion**. Ordinary walking persons are tracked internally for HUD and telemetry (`AI Live: 1 Person Active · Perimeter Clear · Upright`), but do not create false security alarms unless they enter the restricted zone or fall down! CAM-01 is dedicated to Person Detection alerts.

---

**WatchNet Team — Ready for College Evaluation & Project Demonstration**
