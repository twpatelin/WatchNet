/**
 * WatchNet — Live Monitoring Page
 *
 * Architecture:
 *   WATCHNET-CAM-01 … 04  →  Android phones streaming via IP Webcam (MJPEG)
 *                              Frontend polls /api/live/cameras/{name}/snapshot
 *                              which the backend reads from the phone's stream URL.
 *
 *   WATCHNET-CAM-05        →  Laptop built-in webcam via getUserMedia.
 *                              Canvas captures frames at ~1fps and POSTs JPEG to
 *                              /api/live/cameras/{name}/frame for YOLO detection.
 *
 *   WebSocket /api/live/cameras/{name}/ws  →  real-time status + detection events.
 */
import { useState, useEffect, useRef, useCallback } from 'react';
import {
  Camera, Wifi, WifiOff, Play, Square, Settings, AlertTriangle,
  CheckCircle, XCircle, RefreshCw, Eye, Loader
} from 'lucide-react';
import { useAuth, isOperator } from '../auth.jsx';
import * as API from '../api.js';

// ─── Camera definitions ───────────────────────────────────────────────────
const CAMERAS = [
  { name: 'WATCHNET-CAM-01', label: 'Phone 1',       type: 'rtsp',        slot: 1 },
  { name: 'WATCHNET-CAM-02', label: 'Phone 2',       type: 'rtsp',        slot: 2 },
  { name: 'WATCHNET-CAM-03', label: 'Phone 3',       type: 'rtsp',        slot: 3 },
  { name: 'WATCHNET-CAM-04', label: 'Phone 4',       type: 'rtsp',        slot: 4 },
  { name: 'WATCHNET-CAM-05', label: 'Laptop Webcam', type: 'webcam_push', slot: 5 },
];

// ─── Severity colours ─────────────────────────────────────────────────────
const SEV = {
  critical: 'bg-red-600',
  high:     'bg-orange-500',
  medium:   'bg-yellow-500 text-black',
  low:      'bg-blue-500',
};

// ─── Per-camera hook ──────────────────────────────────────────────────────
function useCameraState(camMeta, dbCameras) {
  const db = dbCameras.find(c => c.name === camMeta.name) || {};

  const [running,   setRunning]   = useState(db.running   ?? false);
  const [connected, setConnected] = useState(db.connected ?? false);
  const [error,     setError]     = useState(db.error     ?? null);
  const [fps,       setFps]       = useState(0);
  const [events,    setEvents]    = useState([]);   // recent detections

  const addEvent = useCallback((ev) => {
    setEvents(prev => [ev, ...prev].slice(0, 8));
  }, []);

  return { running, setRunning, connected, setConnected, error, setError, fps, setFps, events, addEvent };
}

// ─── Main component ───────────────────────────────────────────────────────
export default function LiveMonitor() {
  const { user } = useAuth();
  const canEdit = isOperator(user);

  const [dbCameras, setDbCameras] = useState([]);
  const [loading,   setLoading]   = useState(true);

  const fetchCameras = useCallback(async () => {
    try {
      const data = await API.listCameras();
      setDbCameras(data);
    } catch (e) {
      console.error('Failed to load cameras:', e);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { fetchCameras(); }, [fetchCameras]);

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center">
        <Loader size={32} className="animate-spin text-accent" />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-bold text-slate-100 flex items-center gap-2">
            <Camera size={22} className="text-accent" />
            Live Monitoring
          </h2>
          <p className="text-slate-400 text-sm mt-1">
            {CAMERAS.length} camera sources — {dbCameras.filter(c => c.running).length} active
          </p>
        </div>
        <button
          onClick={fetchCameras}
          className="btn-secondary flex items-center gap-1 text-sm"
        >
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {/* Setup notice (shown until cameras are configured) */}
      {dbCameras.every(c => !c.source_url && c.source_type !== 'webcam_push') && (
        <SetupBanner />
      )}

      {/* Camera grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {CAMERAS.map(cam => (
          <CameraCard
            key={cam.name}
            camMeta={cam}
            dbCamera={dbCameras.find(c => c.name === cam.name) || {}}
            canEdit={canEdit}
            onRefresh={fetchCameras}
          />
        ))}
      </div>

      <IPWebcamGuide />
    </div>
  );
}

// ─── Setup banner ─────────────────────────────────────────────────────────
function SetupBanner() {
  return (
    <div className="rounded-lg border border-yellow-600/40 bg-yellow-900/20 p-4 text-sm text-yellow-300">
      <p className="font-semibold mb-1">Configure your cameras to start monitoring</p>
      <ol className="list-decimal list-inside space-y-1 text-yellow-200/80">
        <li>Install <strong>IP Webcam</strong> (by Pavel Khlebovich) on each Android phone.</li>
        <li>Start the server in the app and note the URL shown (e.g. <code>http://192.168.x.x:8080</code>).</li>
        <li>Click the gear icon on each camera card below and enter <code>http://&lt;phone-ip&gt;:8080/video</code>.</li>
        <li>Click <strong>Test</strong> to verify the connection, then <strong>Start</strong>.</li>
        <li>For the laptop webcam (CAM-05) — just click <strong>Start</strong> and allow browser camera access.</li>
      </ol>
    </div>
  );
}

// ─── CameraCard ───────────────────────────────────────────────────────────
function CameraCard({ camMeta, dbCamera, canEdit, onRefresh }) {
  const [running,    setRunning]    = useState(dbCamera.running   ?? false);
  const [connected,  setConnected]  = useState(dbCamera.connected ?? false);
  const [error,      setError]      = useState(dbCamera.error     ?? null);
  const [fps,        setFps]        = useState(dbCamera.fps       ?? 0);
  const [events,     setEvents]     = useState([]);
  const [showConfig, setShowConfig] = useState(false);
  const [sourceUrl,  setSourceUrl]  = useState(dbCamera.source_url ?? '');
  const [testing,    setTesting]    = useState(false);
  const [testResult, setTestResult] = useState(null);
  const [actionBusy, setActionBusy] = useState(false);

  const wsRef        = useRef(null);
  const snapshotRef  = useRef(null);   // <img> element for RTSP cameras
  const snapshotTimer = useRef(null);

  // ── WebSocket connection ─────────────────────────────────────────────
  const connectWs = useCallback(() => {
    if (wsRef.current) wsRef.current.close();
    const url = API.cameraWsUrl(camMeta.name);
    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onmessage = (e) => {
      try {
        const msg = JSON.parse(e.data);
        if (msg.type === 'status') {
          setConnected(msg.connected);
          setError(msg.error || null);
        } else if (msg.type === 'heartbeat') {
          setFps(msg.fps || 0);
          setConnected(true);
          setError(null);
        } else if (msg.type === 'detection') {
          setEvents(prev => [msg, ...prev].slice(0, 6));
        }
      } catch { /* ignore malformed */ }
    };

    ws.onerror = () => { ws.close(); };
    ws.onclose = () => {
      // Reconnect after 4s if camera is still running
      if (running) setTimeout(connectWs, 4000);
    };
  }, [camMeta.name, running]);

  // ── Snapshot polling (RTSP cameras only) ────────────────────────────
  const startSnapshotPoll = useCallback(() => {
    if (camMeta.type !== 'rtsp') return;
    snapshotTimer.current = setInterval(() => {
      if (snapshotRef.current) {
        // Cache-bust so the browser fetches fresh
        snapshotRef.current.src =
          `${API.snapshotUrl(camMeta.name)}?t=${Date.now()}`;
      }
    }, 1000);
  }, [camMeta.name, camMeta.type]);

  const stopSnapshotPoll = useCallback(() => {
    clearInterval(snapshotTimer.current);
  }, []);

  useEffect(() => {
    if (running) {
      connectWs();
      startSnapshotPoll();
    }
    return () => {
      wsRef.current?.close();
      stopSnapshotPoll();
    };
  }, [running]); // eslint-disable-line react-hooks/exhaustive-deps

  // ── Actions ──────────────────────────────────────────────────────────
  const handleTest = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      await API.updateCamera(camMeta.name, { source_url: sourceUrl });
      const res = await API.testCamera(camMeta.name);
      setTestResult(res);
    } catch (e) {
      setTestResult({ ok: false, error: e?.response?.data?.detail || String(e) });
    } finally {
      setTesting(false);
    }
  };

  const handleSaveUrl = async () => {
    try {
      await API.updateCamera(camMeta.name, { source_url: sourceUrl });
      setShowConfig(false);
      onRefresh();
    } catch (e) {
      alert('Save failed: ' + (e?.response?.data?.detail || e.message));
    }
  };

  const handleStart = async () => {
    setActionBusy(true);
    try {
      await API.startCamera(camMeta.name, sourceUrl || undefined);
      setRunning(true);
      setError(null);
    } catch (e) {
      setError(e?.response?.data?.detail || 'Failed to start');
    } finally {
      setActionBusy(false);
    }
  };

  const handleStop = async () => {
    setActionBusy(true);
    try {
      await API.stopCamera(camMeta.name);
      setRunning(false);
      setConnected(false);
      setError(null);
      wsRef.current?.close();
      stopSnapshotPoll();
    } catch (e) {
      setError(e?.response?.data?.detail || 'Failed to stop');
    } finally {
      setActionBusy(false);
    }
  };

  // ── Status indicator ─────────────────────────────────────────────────
  const statusIcon = !running
    ? <span className="flex items-center gap-1 text-slate-500 text-xs"><WifiOff size={12}/> Idle</span>
    : connected
      ? <span className="flex items-center gap-1 text-green-400 text-xs"><Wifi size={12}/> Live {fps > 0 && `· ${fps}fps`}</span>
      : <span className="flex items-center gap-1 text-yellow-400 text-xs"><Loader size={12} className="animate-spin"/> Connecting…</span>;

  return (
    <div className={`rounded-xl border bg-card overflow-hidden flex flex-col
      ${running && connected ? 'border-green-600/50' : running ? 'border-yellow-600/40' : 'border-slate-700'}`}>

      {/* Card header */}
      <div className="flex items-center justify-between px-3 py-2 bg-slate-800/60">
        <div className="flex items-center gap-2">
          <Camera size={15} className={running && connected ? 'text-green-400' : 'text-slate-500'} />
          <div>
            <p className="text-slate-100 text-sm font-semibold leading-none">{camMeta.name}</p>
            <p className="text-slate-400 text-xs">{camMeta.label}</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {statusIcon}
          {canEdit && (
            <button
              onClick={() => { setShowConfig(s => !s); setTestResult(null); }}
              className="p-1 rounded hover:bg-slate-700 text-slate-400 hover:text-white transition"
              title="Configure stream URL"
            >
              <Settings size={14} />
            </button>
          )}
        </div>
      </div>

      {/* Config panel */}
      {showConfig && (
        <div className="px-3 py-2 border-b border-slate-700 bg-slate-900/50 space-y-2 text-sm">
          {camMeta.type === 'rtsp' ? (
            <>
              <label className="block text-slate-300 text-xs mb-1">
                Stream URL <span className="text-slate-500">(from IP Webcam app)</span>
              </label>
              <input
                className="w-full bg-slate-800 border border-slate-600 rounded px-2 py-1 text-slate-100
                           text-xs focus:outline-none focus:border-accent"
                placeholder="http://192.168.x.x:8080/video"
                value={sourceUrl}
                onChange={e => { setSourceUrl(e.target.value); setTestResult(null); }}
              />
              <div className="flex gap-2">
                <button
                  onClick={handleTest}
                  disabled={testing || !sourceUrl}
                  className="btn-secondary text-xs flex items-center gap-1 disabled:opacity-40"
                >
                  {testing ? <Loader size={11} className="animate-spin"/> : <Eye size={11}/>}
                  {testing ? 'Testing…' : 'Test'}
                </button>
                <button onClick={handleSaveUrl} className="btn-primary text-xs">Save</button>
                <button onClick={() => setShowConfig(false)} className="btn-secondary text-xs">Cancel</button>
              </div>

              {testResult && (
                <div className={`text-xs rounded px-2 py-1 flex items-center gap-1
                  ${testResult.ok ? 'bg-green-900/40 text-green-300' : 'bg-red-900/40 text-red-300'}`}>
                  {testResult.ok
                    ? <><CheckCircle size={11}/> Connected! {testResult.resolution && `${testResult.resolution[0]}×${testResult.resolution[1]}`}</>
                    : <><XCircle size={11}/> {testResult.error}</>}
                </div>
              )}
            </>
          ) : (
            <p className="text-slate-400 text-xs">
              Laptop webcam — no URL needed. Click <strong>Start</strong> and allow camera access when prompted.
            </p>
          )}
        </div>
      )}

      {/* Error banner */}
      {error && (
        <div className="px-3 py-1 bg-red-900/30 text-red-300 text-xs flex items-center gap-1">
          <XCircle size={11}/> {error}
        </div>
      )}

      {/* Video feed */}
      <div className="relative bg-black aspect-video flex items-center justify-center">
        {camMeta.type === 'webcam_push' ? (
          <WebcamFeed camName={camMeta.name} running={running} />
        ) : (
          running ? (
            <img
              ref={snapshotRef}
              alt={`${camMeta.name} feed`}
              className="w-full h-full object-contain"
              onError={() => { /* retry handled by poll interval */ }}
            />
          ) : (
            <div className="flex flex-col items-center gap-2 text-slate-600">
              <Camera size={36} />
              <span className="text-xs">Not monitoring</span>
            </div>
          )
        )}

        {/* Detection overlay badge */}
        {events.length > 0 && events[0].type === 'detection' && (
          <div className="absolute top-2 left-2">
            <span className={`text-xs px-2 py-0.5 rounded font-bold uppercase
              ${SEV[events[0].severity] || 'bg-slate-600'} text-white`}>
              {events[0].threat_type} {Math.round(events[0].confidence * 100)}%
            </span>
          </div>
        )}
      </div>

      {/* Controls */}
      <div className="flex items-center gap-2 px-3 py-2 border-t border-slate-700 bg-slate-800/40">
        {!running ? (
          <button
            onClick={handleStart}
            disabled={actionBusy || (camMeta.type === 'rtsp' && !sourceUrl && !dbCamera.source_url)}
            className="btn-primary text-xs flex items-center gap-1 disabled:opacity-40"
          >
            {actionBusy ? <Loader size={11} className="animate-spin"/> : <Play size={11}/>}
            Start
          </button>
        ) : (
          <button
            onClick={handleStop}
            disabled={actionBusy}
            className="btn-secondary text-xs flex items-center gap-1"
          >
            {actionBusy ? <Loader size={11} className="animate-spin"/> : <Square size={11}/>}
            Stop
          </button>
        )}

        {camMeta.type === 'rtsp' && !sourceUrl && !dbCamera.source_url && (
          <span className="text-slate-500 text-xs">Configure URL first</span>
        )}
      </div>

      {/* Recent detections */}
      {events.length > 0 && (
        <div className="px-3 pb-2 space-y-1">
          <p className="text-xs text-slate-500 font-semibold uppercase tracking-wide">Recent</p>
          {events.slice(0, 3).map((ev, i) => (
            <div key={i} className="flex items-center gap-2 text-xs">
              <AlertTriangle size={10} className="text-orange-400 shrink-0"/>
              <span className="text-slate-300">
                {ev.threat_type} <span className="text-slate-500">{Math.round(ev.confidence * 100)}% · {ev.ts?.toFixed(1)}s</span>
              </span>
              <span className={`ml-auto text-xs px-1 rounded ${SEV[ev.severity] || 'bg-slate-600'} text-white`}>
                {ev.severity}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ─── WebcamFeed — laptop camera via getUserMedia ──────────────────────────
function WebcamFeed({ camName, running }) {
  const videoRef   = useRef(null);
  const canvasRef  = useRef(null);
  const streamRef  = useRef(null);
  const timerRef   = useRef(null);

  const [permError, setPermError] = useState(null);
  const [capturing, setCapturing] = useState(false);

  // Start capture when running = true
  useEffect(() => {
    if (!running) {
      stopCapture();
      return;
    }
    startCapture();
    return () => stopCapture();
  }, [running]); // eslint-disable-line react-hooks/exhaustive-deps

  const startCapture = async () => {
    setPermError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCapturing(true);

      // Push a JPEG frame to the backend every 2 seconds for detection
      timerRef.current = setInterval(() => sendFrame(), 2000);
    } catch (e) {
      if (e.name === 'NotAllowedError') {
        setPermError('Camera permission denied. Allow access in browser settings and click Start again.');
      } else if (e.name === 'NotFoundError') {
        setPermError('No webcam found. Check that a camera is connected and not in use by another app.');
      } else {
        setPermError(`Webcam error: ${e.message}`);
      }
    }
  };

  const stopCapture = () => {
    clearInterval(timerRef.current);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    setCapturing(false);
  };

  const sendFrame = () => {
    const video  = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2) return;

    canvas.width  = video.videoWidth  || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        API.pushWebcamFrame(camName, blob).catch(() => { /* no-op — backend may still be starting */ });
      },
      'image/jpeg',
      0.75,
    );
  };

  if (permError) {
    return (
      <div className="p-4 text-center text-xs text-red-300 flex flex-col items-center gap-2">
        <XCircle size={24} className="text-red-500"/>
        {permError}
      </div>
    );
  }

  if (!running) {
    return (
      <div className="flex flex-col items-center gap-2 text-slate-600">
        <Camera size={36} />
        <span className="text-xs">Click Start to activate webcam</span>
      </div>
    );
  }

  return (
    <div className="relative w-full h-full">
      <video
        ref={videoRef}
        muted
        playsInline
        className="w-full h-full object-contain"
      />
      {/* Hidden canvas used for frame extraction — never displayed */}
      <canvas ref={canvasRef} className="hidden" />
      {capturing && (
        <div className="absolute bottom-2 right-2 flex items-center gap-1
                        text-xs bg-black/60 text-green-400 rounded px-2 py-0.5">
          <span className="w-2 h-2 rounded-full bg-green-400 animate-pulse inline-block"/>
          Live
        </div>
      )}
    </div>
  );
}

// ─── IP Webcam setup guide ────────────────────────────────────────────────
function IPWebcamGuide() {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-lg border border-slate-700 bg-card">
      <button
        onClick={() => setOpen(o => !o)}
        className="w-full flex items-center justify-between px-4 py-3 text-left"
      >
        <span className="text-sm font-semibold text-slate-200">
          Android IP Webcam Setup Guide
        </span>
        <span className="text-slate-400 text-xs">{open ? 'Hide' : 'Show'}</span>
      </button>
      {open && (
        <div className="px-4 pb-4 text-sm text-slate-300 space-y-3 border-t border-slate-700 pt-3">
          <div>
            <p className="font-semibold text-slate-100 mb-1">1. Connect to the same network</p>
            <p className="text-slate-400">
              Phone 1 creates the mobile hotspot. Connect your laptop and all other phones to
              Phone 1's hotspot. All devices must be on the same subnet.
            </p>
          </div>
          <div>
            <p className="font-semibold text-slate-100 mb-1">2. Install IP Webcam</p>
            <p className="text-slate-400">
              Install <strong>IP Webcam</strong> by Pavel Khlebovich from the Google Play Store
              on each Android phone. It is free.
            </p>
          </div>
          <div>
            <p className="font-semibold text-slate-100 mb-1">3. Start the server</p>
            <p className="text-slate-400">
              Open IP Webcam → scroll to the bottom → tap <strong>Start server</strong>.
              The app shows the stream URL, e.g. <code className="bg-slate-800 px-1 rounded">http://192.168.43.x:8080</code>.
            </p>
          </div>
          <div>
            <p className="font-semibold text-slate-100 mb-1">4. Enter the stream URL in WatchNet</p>
            <p className="text-slate-400">
              The MJPEG stream is at: <code className="bg-slate-800 px-1 rounded">http://&lt;phone-ip&gt;:8080/video</code><br/>
              Click the gear icon on the camera card, enter this URL, click <strong>Test</strong>,
              then <strong>Save</strong>, then <strong>Start</strong>.
            </p>
          </div>
          <div>
            <p className="font-semibold text-slate-100 mb-1">5. Phone 1 hotspot + camera limitation</p>
            <p className="text-yellow-300 bg-yellow-900/20 border border-yellow-700/40 rounded p-2 text-xs">
              Some Android hotspot implementations block device-to-device communication on the same hotspot.
              If Phone 1's stream is unreachable from the laptop (while Phones 2–4 work), this is the cause.
              Workaround: connect Phone 1 to a different phone's hotspot for its stream,
              or test Phone 1's URL from another phone's browser first.
            </p>
          </div>
          <div>
            <p className="font-semibold text-slate-100 mb-1">6. Laptop webcam (CAM-05)</p>
            <p className="text-slate-400">
              No app required. Just click <strong>Start</strong> on the CAM-05 card and click
              <strong> Allow</strong> when the browser asks for camera access.
              Frames are captured at ~0.5fps and sent to the backend for detection.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
