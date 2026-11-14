/**
 * WatchNet — Live Camera Surveillance & Threat Monitoring
 *
 * Supports:
 *   WATCHNET-CAM-01 to 04: Android phones running IP Webcam (MJPEG / RTSP)
 *   WATCHNET-CAM-05: Laptop built-in webcam via browser getUserMedia + YOLO AI push
 *
 * Real-time Features:
 *   - Smooth MJPEG streaming (/stream) with snapshot fallback (/snapshot)
 *   - Real-time Threat Engine overlays (Perimeter Intrusion, Weapons, Flame, Loitering, Crowd)
 *   - Audio alert chime toggle for security evaluations
 *   - Stream URL auto-normalization & live testing
 */
import { useState, useEffect, useRef, useCallback, Component } from 'react';
import {
  Camera, Wifi, WifiOff, Play, Square, Settings, AlertTriangle,
  CheckCircle, XCircle, RefreshCw, Eye, Loader, Volume2, VolumeX, ShieldAlert,
  Edit3, Check, X, Trash2, Crosshair, MapPin, Search, Lock, User, Monitor, RotateCw
} from 'lucide-react';
import { useAuth, isOperator } from '../auth.jsx';
import * as API from '../api.js';

class LiveErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }
  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }
  componentDidCatch(error, errorInfo) {
    console.error("LiveMonitor render error:", error, errorInfo);
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="rounded-xl border border-red-200 bg-red-50 p-6 text-center space-y-3">
          <ShieldAlert size={36} className="text-red-600 mx-auto" />
          <h3 className="text-lg font-bold text-red-900">Live Surveillance View Encountered An Issue</h3>
          <p className="text-red-800 text-xs max-w-md mx-auto">
            {this.state.error?.message || "An unexpected error occurred while initializing camera monitors."}
          </p>
          <button
            onClick={() => this.setState({ hasError: false, error: null })}
            className="btn-secondary text-xs px-4 py-2 mt-2"
          >
            Retry Loading Cameras
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

// ─── Camera Definitions ───────────────────────────────────────────────────
const CAMERAS = [
  { name: 'WATCHNET-CAM-01', label: 'Phone 1 — Person Detection Only',        type: 'rtsp',        role: 'person_only',   slot: 1 },
  { name: 'WATCHNET-CAM-02', label: 'Phone 2 — Threats (Zone, Fall, Fire)',   type: 'rtsp',        role: 'threats', slot: 2 },
  { name: 'WATCHNET-CAM-03', label: 'Phone 3 — Threats (Zone, Fall, Fire)',   type: 'rtsp',        role: 'threats', slot: 3 },
  { name: 'WATCHNET-CAM-04', label: 'Phone 4 — Threats (Zone, Fall, Fire)',   type: 'rtsp',        role: 'threats', slot: 4 },
  { name: 'WATCHNET-CAM-05', label: 'Laptop Webcam (Zone, Fall, Fire)',       type: 'webcam_push', role: 'threats', slot: 5 },
];

const SEVERITY_STYLES = {
  critical: 'bg-red-600 text-white border-red-700',
  high:     'bg-amber-100 text-amber-900 border-amber-300',
  medium:   'bg-yellow-100 text-yellow-900 border-yellow-300',
  low:      'bg-emerald-100 text-emerald-800 border-emerald-300',
};

// ─── Web Audio Security Alert Chime ─────────────────────────────────────────
function playSecurityChime() {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = 'sine';
    osc.frequency.setValueAtTime(880, ctx.currentTime);         // A5
    osc.frequency.setValueAtTime(659.25, ctx.currentTime + 0.15); // E5

    gain.gain.setValueAtTime(0.18, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.40);

    osc.connect(gain);
    gain.connect(ctx.destination);

    osc.start();
    osc.stop(ctx.currentTime + 0.40);
  } catch {
    // Audio context may be restricted by browser policy until user interacts
  }
}

// ─── Main Live Monitoring Page ─────────────────────────────────────────────
export default function LiveMonitor() {
  return (
    <LiveErrorBoundary>
      <LiveMonitorContent />
    </LiveErrorBoundary>
  );
}

function LiveMonitorContent() {
  const { user } = useAuth();
  const canEdit = isOperator(user);

  const [dbCameras, setDbCameras] = useState([]);
  const [loading, setLoading] = useState(true);
  const [soundEnabled, setSoundEnabled] = useState(true);

  const fetchCameras = useCallback(async () => {
    try {
      const data = await API.listCameras();
      setDbCameras(Array.isArray(data) ? data : []);
    } catch (e) {
      console.error('Failed to load camera registry:', e);
      setDbCameras([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchCameras();
  }, [fetchCameras]);

  const onGlobalThreatAlert = useCallback((threat) => {
    if (soundEnabled && threat.severity && threat.severity !== 'low') {
      playSecurityChime();
    }
  }, [soundEnabled]);

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center">
        <Loader size={32} className="animate-spin text-accent" />
      </div>
    );
  }

  const activeCount = dbCameras.filter(c => c.running).length;

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 bg-white p-4 sm:p-5 rounded-xl border border-slate-200 shadow-sm">
        <div>
          <h1 className="text-xl font-bold text-slate-900 flex items-center gap-2">
            <Camera size={22} className="text-blue-600" />
            Live Camera Monitoring
          </h1>
          <p className="text-slate-600 text-xs sm:text-sm mt-1">
            {activeCount} of 5 cameras actively streaming — showing live person boxes, fire detection, fall monitoring, and restricted area alerts.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setSoundEnabled(!soundEnabled)}
            className={`text-xs flex items-center gap-1.5 px-3 py-1.5 rounded-lg border font-medium transition-colors ${
              soundEnabled ? 'bg-emerald-50 text-emerald-800 border-emerald-200' : 'bg-white text-slate-600 border-slate-300'
            }`}
            title="Toggle audio alert chime on threat detection"
          >
            {soundEnabled ? <Volume2 size={14} /> : <VolumeX size={14} />}
            Audio Alarm: {soundEnabled ? 'ON' : 'MUTED'}
          </button>
          <button
            onClick={fetchCameras}
            className="btn-secondary flex items-center gap-1 text-xs px-3 py-1.5"
          >
            <RefreshCw size={13} /> Refresh
          </button>
        </div>
      </div>

      {/* Setup Guide Banner */}
      <SetupBanner dbCameras={dbCameras} />

      {/* 5-Camera Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-5">
        {CAMERAS.map(cam => (
          <CameraCard
            key={cam.name}
            camMeta={cam}
            dbCamera={dbCameras.find(c => c.name === cam.name) || {}}
            canEdit={canEdit}
            onRefresh={fetchCameras}
            onThreatDetected={onGlobalThreatAlert}
          />
        ))}
      </div>

      {/* Detailed IP Webcam & Hotspot Instructions */}
      <IPWebcamGuide />
    </div>
  );
}

// ─── Setup Banner ─────────────────────────────────────────────────────────
function SetupBanner({ dbCameras }) {
  const allUnconfigured = dbCameras
    .filter(c => c.source_type === 'rtsp')
    .every(c => !c.source_url);

  if (!allUnconfigured) return null;

  return (
    <div className="rounded-xl border border-blue-200 bg-blue-50 p-4 text-sm text-blue-900">
      <div className="flex items-center gap-2 font-semibold text-blue-900 mb-1.5">
        <ShieldAlert size={16} className="text-blue-600" /> WatchNet CCTV Phone Setup (WebCap / IP Webcam)
      </div>
      <ol className="list-decimal list-inside space-y-1 text-xs text-blue-800 leading-relaxed">
        <li><strong>Laptop Webcam (CAM-05):</strong> Ready immediately. Click <strong>Start</strong> on CAM-05 and grant browser permission.</li>
        <li><strong>Android Phones (CAM-01 to 04):</strong> Launch <strong>WebCap</strong> (or <strong>IP Webcam</strong>) on your Android phone.</li>
        <li>Connect laptop and all phones to the same mobile hotspot / Wi-Fi network.</li>
        <li>In WebCap / IP Webcam, start the camera server. Note the displayed URL (e.g. <code>http://&lt;phone-ip&gt;:8080/video</code>).</li>
        <li>Click ⚙️ on the camera card, enter the URL, click <strong>Test Connection</strong> (WatchNet auto-detects WebCap&apos;s MJPEG stream!), and click <strong>Save</strong>.</li>
      </ol>
    </div>
  );
}

// ─── Polygon Self-Intersection & Geometry Helpers ───────────────────────────
function doSegmentsIntersect(p1, p2, p3, p4) {
  function ccw(a, b, c) {
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0]);
  }
  return (ccw(p1, p3, p4) !== ccw(p2, p3, p4)) && (ccw(p1, p2, p3) !== ccw(p1, p2, p4));
}

function checkPolygonSelfIntersection(points) {
  const n = points.length;
  if (n < 4) return false;
  for (let i = 0; i < n; i++) {
    const p1 = points[i];
    const p2 = points[(i + 1) % n];
    for (let j = i + 1; j < n; j++) {
      if (Math.abs(i - j) <= 1 || (i === 0 && j === n - 1)) continue;
      const p3 = points[j];
      const p4 = points[(j + 1) % n];
      if (doSegmentsIntersect(p1, p2, p3, p4)) {
        return true;
      }
    }
  }
  return false;
}

// ─── CameraCard Component ──────────────────────────────────────────────────
function CameraCard({ camMeta, dbCamera, canEdit, onRefresh, onThreatDetected }) {
  const isWebcamSlot = camMeta.name === 'WATCHNET-CAM-05' || camMeta.type === 'webcam_push';
  const isCam1 = camMeta.name === 'WATCHNET-CAM-01' || camMeta.role === 'person_only';

  const [status, setStatus] = useState('idle'); // 'idle' | 'connecting' | 'streaming' | 'degraded' | 'offline'
  const [errorMsg, setErrorMsg] = useState(null);
  const [fps, setFps] = useState(0);
  const [inferFps, setInferFps] = useState(0);
  const [events, setEvents] = useState([]);
  const [showConfig, setShowConfig] = useState(false);
  const [sourceUrl, setSourceUrl] = useState(dbCamera.source_url ?? '');
  const [location, setLocation] = useState(dbCamera.location ?? '');
  const [username, setUsername] = useState(dbCamera.username ?? '');
  const [password, setPassword] = useState('');
  const [hasPassword, setHasPassword] = useState(Boolean(dbCamera.has_password));
  const [showPassword, setShowPassword] = useState(false);
  const [deviceIndex, setDeviceIndex] = useState(
    dbCamera.device_index !== null && dbCamera.device_index !== undefined
      ? dbCamera.device_index
      : (isWebcamSlot ? 1 : null)
  );
  const [captureMode, setCaptureMode] = useState(
    isWebcamSlot
      ? (dbCamera.device_index !== null && dbCamera.device_index !== undefined ? 'directshow' : 'browser')
      : 'stream'
  );
  const [availableWebcams, setAvailableWebcams] = useState([]);
  const [discovering, setDiscovering] = useState(false);
  const [discoveredList, setDiscoveredList] = useState(null);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState(null);
  const [actionBusy, setActionBusy] = useState(false);
  const [useStream, setUseStream] = useState(true);
  const [rotation, setRotation] = useState(dbCamera.rotation || 0);
  const [telemetry, setTelemetry] = useState(dbCamera.telemetry || null);
  const [rotating, setRotating] = useState(false);

  useEffect(() => {
    if (dbCamera.source_url !== undefined) setSourceUrl(dbCamera.source_url || '');
    if (dbCamera.location !== undefined) setLocation(dbCamera.location || '');
    if (dbCamera.username !== undefined) setUsername(dbCamera.username || '');
    if (dbCamera.has_password !== undefined) setHasPassword(Boolean(dbCamera.has_password));
    if (dbCamera.rotation !== undefined) setRotation(dbCamera.rotation || 0);
    if (dbCamera.telemetry !== undefined) setTelemetry(dbCamera.telemetry || null);
    if (dbCamera.device_index !== undefined) {
      setDeviceIndex(dbCamera.device_index !== null ? dbCamera.device_index : (isWebcamSlot ? 1 : null));
      if (isWebcamSlot && dbCamera.device_index !== null) {
        setCaptureMode('directshow');
      }
    }
  }, [dbCamera, isWebcamSlot]);

  const handleRotate = async (step = 90) => {
    if (rotating) return;
    setRotating(true);
    try {
      const res = await API.rotateCamera(camMeta.name, null, step);
      const newRot = res.rotation !== undefined ? res.rotation : (rotation + step) % 360;
      setRotation(newRot);
      onRefresh?.();
    } catch (err) {
      console.error("Failed to rotate camera:", err);
    } finally {
      setRotating(false);
    }
  };

  const handleSetRotation = async (targetAngle) => {
    if (rotating) return;
    setRotating(true);
    try {
      const res = await API.rotateCamera(camMeta.name, targetAngle, null);
      const newRot = res.rotation !== undefined ? res.rotation : targetAngle;
      setRotation(newRot);
      onRefresh?.();
    } catch (err) {
      console.error("Failed to set camera rotation:", err);
    } finally {
      setRotating(false);
    }
  };

  // Fetch available DirectShow webcams when configuring CAM-05
  const fetchWebcams = useCallback(async () => {
    try {
      const res = await API.getAvailableWebcams();
      if (res?.devices && Array.isArray(res.devices)) {
        setAvailableWebcams(res.devices);
      }
    } catch (e) {
      console.warn("Could not probe DirectShow webcams:", e);
    }
  }, []);

  useEffect(() => {
    if (isWebcamSlot && showConfig) {
      fetchWebcams();
    }
  }, [isWebcamSlot, showConfig, fetchWebcams]);

  // Restricted Zone Interactive State
  const savedZone = dbCamera.restricted_zone || null;
  const [isDrawing, setIsDrawing] = useState(false);
  const [drawingPoints, setDrawingPoints] = useState([]);
  const [zoneSaving, setZoneSaving] = useState(false);
  const [zoneFeedback, setZoneFeedback] = useState(null);
  const videoBoxRef = useRef(null);
  const [dims, setDims] = useState({ x0: 0, y0: 0, width: 0, height: 0 });

  const wsRef = useRef(null);
  const imgRef = useRef(null);
  const pollTimer = useRef(null);
  const isRunningRef = useRef(false);

  // ── Dimension Normalization for Interactive Polygon Overlay ───────────────
  const computeMediaDims = useCallback(() => {
    const el = videoBoxRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;

    const media = el.querySelector('img') || el.querySelector('video');
    const naturalW = media ? (media.videoWidth || media.naturalWidth || 0) : 0;
    const naturalH = media ? (media.videoHeight || media.naturalHeight || 0) : 0;

    if (naturalW > 0 && naturalH > 0) {
      const mediaRatio = naturalW / naturalH;
      const boxRatio = rect.width / rect.height;
      if (mediaRatio > boxRatio) {
        const width = rect.width;
        const height = rect.width / mediaRatio;
        const y0 = (rect.height - height) / 2;
        return { x0: 0, y0, width, height };
      }
      const height = rect.height;
      const width = rect.height * mediaRatio;
      const x0 = (rect.width - width) / 2;
      return { x0, y0: 0, width, height };
    }
    return { x0: 0, y0: 0, width: rect.width, height: rect.height };
  }, []);

  const updateDims = useCallback(() => {
    const next = computeMediaDims();
    if (!next) return;
    setDims((prev) => {
      if (
        Math.abs(prev.x0 - next.x0) < 0.5 &&
        Math.abs(prev.y0 - next.y0) < 0.5 &&
        Math.abs(prev.width - next.width) < 0.5 &&
        Math.abs(prev.height - next.height) < 0.5
      ) {
        return prev;
      }
      return next;
    });
  }, [computeMediaDims]);

  useEffect(() => {
    updateDims();
    const el = videoBoxRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => updateDims());
    ro.observe(el);
    window.addEventListener('resize', updateDims);
    // Keep MJPEG/webcam dimensions synced whenever stream resolution or rotation changes
    const dimTimer = setInterval(updateDims, 1000);
    return () => {
      clearInterval(dimTimer);
      ro.disconnect();
      window.removeEventListener('resize', updateDims);
    };
  }, [updateDims]);

  // ── Interactive Polygon Drawing Handlers ─────────────────────────────────
  const handleStartDrawing = () => {
    updateDims();
    setIsDrawing(true);
    setDrawingPoints([]);
    setZoneFeedback({
      type: 'info',
      message: 'Click on the video to add polygon points. At least 3 points required.'
    });
  };

  const handleSaveZone = async () => {
    if (drawingPoints.length < 3) {
      setZoneFeedback({
        type: 'error',
        message: 'Cannot save: A polygon must have at least 3 points. Click on the video to add vertices.'
      });
      return;
    }

    if (checkPolygonSelfIntersection(drawingPoints)) {
      setZoneFeedback({
        type: 'error',
        message: 'Cannot save: Polygon edges cross or self-intersect. Please place vertices in sequential order.'
      });
      return;
    }

    setZoneSaving(true);
    setZoneFeedback(null);
    try {
      await API.updateCameraZone(camMeta.name, drawingPoints);
      setIsDrawing(false);
      setZoneFeedback({
        type: 'success',
        message: `Restricted zone saved (${drawingPoints.length} vertices) for ${camMeta.name}.`
      });
      onRefresh?.();
    } catch (err) {
      setZoneFeedback({
        type: 'error',
        message: err?.response?.data?.detail || 'Failed to save zone.'
      });
    } finally {
      setZoneSaving(false);
    }
  };

  const handleCancelDrawing = () => {
    setIsDrawing(false);
    setDrawingPoints([]);
    setZoneFeedback(null);
  };

  const handleClearZone = async () => {
    if (isDrawing) {
      setDrawingPoints([]);
      setZoneFeedback({
        type: 'info',
        message: 'Points cleared. Click on the video to start drawing again.'
      });
      return;
    }

    if (!savedZone || savedZone.length === 0) return;
    if (!window.confirm(`Clear the saved restricted zone for ${camMeta.name}?`)) return;

    setZoneSaving(true);
    try {
      await API.updateCameraZone(camMeta.name, []);
      setIsDrawing(false);
      setDrawingPoints([]);
      setZoneFeedback({
        type: 'success',
        message: `Restricted zone cleared for ${camMeta.name}.`
      });
      onRefresh?.();
    } catch (err) {
      setZoneFeedback({
        type: 'error',
        message: err?.response?.data?.detail || 'Failed to clear zone.'
      });
    } finally {
      setZoneSaving(false);
    }
  };

  const handleOverlayClick = (e) => {
    if (!isDrawing) return;
    const el = videoBoxRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const activeDims = computeMediaDims() || dims;

    const clickX = e.clientX - rect.left - activeDims.x0;
    const clickY = e.clientY - rect.top - activeDims.y0;

    if (activeDims.width <= 0 || activeDims.height <= 0) return;
    if (
      activeDims.width !== dims.width ||
      activeDims.height !== dims.height ||
      activeDims.x0 !== dims.x0 ||
      activeDims.y0 !== dims.y0
    ) {
      setDims(activeDims);
    }

    const normX = Math.max(0.0, Math.min(1.0, clickX / activeDims.width));
    const normY = Math.max(0.0, Math.min(1.0, clickY / activeDims.height));

    const newPt = [Math.round(normX * 10000) / 10000, Math.round(normY * 10000) / 10000];
    setDrawingPoints((prev) => {
      // Deduplicate consecutive identical clicks
      if (prev.length > 0) {
        const last = prev[prev.length - 1];
        if (Math.abs(newPt[0] - last[0]) < 0.005 && Math.abs(newPt[1] - last[1]) < 0.005) {
          return prev;
        }
      }
      const nextPts = [...prev, newPt];
      const hasCrossing = checkPolygonSelfIntersection(nextPts);
      if (hasCrossing) {
        setZoneFeedback({
          type: 'error',
          message: 'Warning: Polygon edges cross or self-intersect! Please draw vertices sequentially in clockwise or counter-clockwise order.'
        });
      } else if (nextPts.length >= 3) {
        setZoneFeedback({
          type: 'info',
          message: `${nextPts.length} points defined (valid simple polygon). Click "Save Zone" to store.`
        });
      } else {
        setZoneFeedback({
          type: 'info',
          message: `${nextPts.length} point${nextPts.length > 1 ? 's' : ''} added. Need at least 3 points to save.`
        });
      }
      return nextPts;
    });
  };

  // ── WebSocket Event Listener ──────────────────────────────────────────
  const connectWs = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.close();
    }
    const url = API.cameraWsUrl(camMeta.name);
    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onmessage = (e) => {
      try {
        const msg = JSON.parse(e.data);
        if (msg.type === 'status') {
          if (msg.status === 'STREAMING' || msg.connected) {
            setStatus('streaming');
            setErrorMsg(null);
          } else if (msg.status === 'DEGRADED') {
            setStatus('degraded');
            setErrorMsg(null);
          } else if (msg.status === 'CONNECTING') {
            setStatus('connecting');
            if (msg.error) setErrorMsg(msg.error);
          } else if (msg.status === 'OFFLINE' || msg.connected === false) {
            setStatus(isRunningRef.current ? 'offline' : 'idle');
            if (msg.error) setErrorMsg(msg.error);
          }
        } else if (msg.type === 'heartbeat') {
          const capFps = msg.capture_fps !== undefined ? msg.capture_fps : (msg.fps || 0);
          setFps(capFps);
          if (msg.inference_fps !== undefined) {
            setInferFps(msg.inference_fps);
          }
          if (msg.telemetry !== undefined) {
            setTelemetry(msg.telemetry);
          }
          if (msg.rotation !== undefined) {
            setRotation(msg.rotation);
          }
          if (msg.status === 'STREAMING') {
            setStatus('streaming');
            setErrorMsg(null);
          } else if (msg.status === 'DEGRADED') {
            setStatus('degraded');
            setErrorMsg(null);
          } else if (msg.status === 'OFFLINE') {
            setStatus('offline');
          }
        } else if (msg.type === 'detection') {
          setEvents(prev => [msg, ...prev].slice(0, 5));
          onThreatDetected?.(msg);
        }
      } catch {
        // Ignore parse error
      }
    };

    ws.onerror = () => { ws.close(); };
    ws.onclose = () => {
      if (isRunningRef.current) {
        setTimeout(connectWs, 3500);
      }
    };
  }, [camMeta.name, onThreatDetected]);

  // ── Fallback Snapshot Polling ──────────────────────────────────────────
  const startPolling = useCallback(() => {
    if (pollTimer.current) clearInterval(pollTimer.current);
    pollTimer.current = setInterval(() => {
      if (imgRef.current && isRunningRef.current) {
        imgRef.current.src = `${API.snapshotUrl(camMeta.name)}&_t=${Date.now()}`;
      }
    }, 1200);
  }, [camMeta.name]);

  const stopPolling = useCallback(() => {
    if (pollTimer.current) {
      clearInterval(pollTimer.current);
      pollTimer.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      isRunningRef.current = false;
      wsRef.current?.close();
      stopPolling();
    };
  }, [stopPolling]);

  // ── Action Handlers ────────────────────────────────────────────────────
  const handleTest = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      const payload = {
        url: sourceUrl || undefined,
        username: username || undefined,
        password: password || undefined,
        device_index: (captureMode === 'directshow' || (!isWebcamSlot && deviceIndex !== null)) ? deviceIndex : undefined,
      };
      const res = await API.testCamera(camMeta.name, payload);
      setTestResult(res);
      if (res.active_url && res.active_url !== sourceUrl && !res.active_url.startsWith('webcam:')) {
        setSourceUrl(res.active_url);
      }
    } catch (e) {
      setTestResult({ ok: false, error: e?.response?.data?.detail || String(e) });
    } finally {
      setTesting(false);
    }
  };

  const handleDiscover = async () => {
    setDiscovering(true);
    setDiscoveredList(null);
    try {
      const res = await API.discoverLocalCameras();
      setDiscoveredList(Array.isArray(res?.discovered) ? res.discovered : []);
    } catch (e) {
      setDiscoveredList([]);
    } finally {
      setDiscovering(false);
    }
  };

  const handleSaveUrl = async () => {
    try {
      const payload = {
        source_url: sourceUrl.trim(),
        location: location.trim(),
        username: username.trim(),
        password: password ? password : undefined,
        device_index: (captureMode === 'directshow' || (!isWebcamSlot && deviceIndex !== null)) ? deviceIndex : null,
        rotation: rotation,
        active: true,
      };
      await API.updateCamera(camMeta.name, payload);
      setShowConfig(false);
      setTestResult(null);
      if (password) setHasPassword(true);
      setPassword('');
      onRefresh();
    } catch (e) {
      alert('Save failed: ' + (e?.response?.data?.detail || e.message));
    }
  };

  const handleStart = async () => {
    setActionBusy(true);
    setEvents([]);
    try {
      const payload = {
        source_url: sourceUrl || undefined,
        username: username || undefined,
        password: password || undefined,
        device_index: (captureMode === 'directshow' || (!isWebcamSlot && deviceIndex !== null)) ? deviceIndex : undefined,
      };
      await API.startCamera(camMeta.name, payload);
      isRunningRef.current = true;
      setStatus((isWebcamSlot && captureMode === 'browser') ? 'streaming' : 'connecting');
      setErrorMsg(null);
      connectWs();
      if (!isWebcamSlot && !useStream) {
        startPolling();
      }
    } catch (e) {
      setStatus('offline');
      setErrorMsg(e?.response?.data?.detail || 'Failed to start camera');
    } finally {
      setActionBusy(false);
    }
  };

  const handleStop = async () => {
    setActionBusy(true);
    isRunningRef.current = false;
    try {
      await API.stopCamera(camMeta.name);
    } catch {
      // Best effort
    }
    wsRef.current?.close();
    stopPolling();
    setStatus('idle');
    setErrorMsg(null);
    setActionBusy(false);
  };

  const handleWebcamDetection = useCallback((newEvents) => {
    if (!newEvents || newEvents.length === 0) return;
    for (const ev of newEvents) {
      onThreatDetected?.(ev);
      setEvents(prev => {
        if (prev.some(x => x.incident_id === ev.incident_id)) return prev;
        return [ev, ...prev.slice(0, 19)];
      });
    }
    onRefresh?.();
  }, [onRefresh, onThreatDetected]);

  // 5-State Machine Resolution
  const running = status === 'connecting' || status === 'streaming' || status === 'degraded' || (status === 'offline' && isRunningRef.current);
  const isLive = status === 'streaming' || status === 'degraded';

  const displayState = (() => {
    if (!running) {
      const hasConfig = Boolean(
        sourceUrl ||
        dbCamera.source_url ||
        deviceIndex !== null ||
        (isWebcamSlot && captureMode === 'browser')
      );
      return hasConfig ? 'CONFIGURED' : 'OFFLINE';
    }
    if (status === 'streaming') return 'STREAMING';
    if (status === 'degraded') return 'DEGRADED';
    if (status === 'connecting') return 'CONNECTING';
    return 'OFFLINE';
  })();

  const statusBadge = {
    CONFIGURED: (
      <span className="flex items-center gap-1.5 text-blue-700 text-xs font-semibold" title="Configured and ready to monitor">
        <CheckCircle size={13} className="text-blue-600" /> CONFIGURED
      </span>
    ),
    CONNECTING: (
      <span className="flex items-center gap-1.5 text-amber-700 text-xs font-semibold" title="Establishing connection...">
        <Loader size={13} className="animate-spin text-amber-600" /> CONNECTING
      </span>
    ),
    STREAMING: (
      <span className="flex items-center gap-1.5 text-emerald-700 text-xs font-semibold" title="Active live stream">
        <span className="w-2 h-2 rounded-full bg-emerald-600 animate-pulse inline-block" /> STREAMING {fps > 0 ? `(${fps} FPS)` : ''}
      </span>
    ),
    DEGRADED: (
      <span className="flex items-center gap-1.5 text-amber-700 text-xs font-semibold" title="Slow or unstable stream">
        <span className="w-2 h-2 rounded-full bg-amber-500 inline-block" /> DEGRADED {fps > 0 ? `(${fps} FPS)` : ''}
      </span>
    ),
    OFFLINE: (
      <span className="flex items-center gap-1.5 text-slate-500 text-xs font-medium" title="Camera offline or stopped">
        <WifiOff size={13} /> OFFLINE
      </span>
    ),
  }[displayState] || (
    <span className="flex items-center gap-1.5 text-slate-500 text-xs font-medium">
      <WifiOff size={13} /> OFFLINE
    </span>
  );

  const hasCriticalAlert =
    (events.length > 0 && events[0]?.severity === 'critical') ||
    telemetry?.active_threat === 'fire' ||
    telemetry?.active_threat === 'fall_detected';

  const hasWarningAlert =
    !hasCriticalAlert &&
    ((events.length > 0 && ['high', 'medium'].includes(events[0]?.severity)) ||
      (telemetry?.threat_count || 0) > 0 ||
      displayState === 'DEGRADED');

  const cardBorder = hasCriticalAlert
    ? 'border-red-500 ring-2 ring-red-200 shadow-md'
    : hasWarningAlert
    ? 'border-amber-400 ring-1 ring-amber-200 shadow-sm'
    : displayState === 'STREAMING'
    ? 'border-emerald-300 shadow-sm'
    : 'border-slate-200 shadow-sm';

  return (
    <div className={`rounded-xl border bg-white overflow-hidden flex flex-col transition-all ${cardBorder}`}>
      {/* Header */}
      <div className="flex items-center justify-between px-3.5 py-2.5 bg-slate-50 border-b border-slate-200">
        <div className="flex items-center gap-2">
          <Camera size={16} className={isLive ? 'text-emerald-600' : 'text-slate-500'} />
          <div>
            <div className="flex items-center gap-1.5 flex-wrap">
              <p className="text-slate-900 text-sm font-semibold tracking-wide leading-none">{camMeta.name}</p>
              {location && (
                <span className="text-[10px] bg-blue-50 text-blue-700 border border-blue-200 px-1.5 py-0.5 rounded font-medium">
                  {location}
                </span>
              )}
              {isCam1 ? (
                <span className="text-[9px] bg-blue-50 text-blue-800 border border-blue-200 px-1.5 py-0.5 rounded font-bold uppercase tracking-wider">
                  Person Only
                </span>
              ) : (
                <span className="text-[9px] bg-amber-50 text-amber-800 border border-amber-200 px-1.5 py-0.5 rounded font-bold uppercase tracking-wider">
                  Threats
                </span>
              )}
            </div>
            <p className="text-slate-500 text-xs mt-0.5">{location || camMeta.label}</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {statusBadge}
          <button
            onClick={() => handleRotate(90)}
            disabled={rotating}
            className="px-2 py-1 rounded-lg bg-white hover:bg-slate-100 text-slate-700 hover:text-slate-900 transition flex items-center gap-1 text-[11px] font-mono border border-slate-300"
            title={`Click to rotate stream 90° clockwise (current: ${rotation}°)`}
          >
            <RotateCw size={12} className={rotating ? 'animate-spin text-blue-600' : ''} />
            <span>{rotation}°</span>
          </button>
          {canEdit && (
            <button
              onClick={() => { setShowConfig(!showConfig); setTestResult(null); }}
              className="p-1.5 rounded-lg bg-white hover:bg-slate-100 text-slate-600 hover:text-slate-900 border border-slate-300 transition"
              title="Camera Stream & Hardware Configuration"
            >
              <Settings size={14} />
            </button>
          )}
        </div>
      </div>

      {/* Stream & Device Config Drawer */}
      {showConfig && (
        <div className="px-3.5 py-3 border-b border-slate-200 bg-slate-50 space-y-3 text-xs">
          {/* Location & Orientation row */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            <div>
              <label className="block text-slate-700 font-medium mb-1">
                Room / Location Name
              </label>
              <input
                type="text"
                className="w-full bg-white border border-slate-300 rounded-lg px-2.5 py-1.5 text-slate-900 text-xs focus:outline-none focus:border-blue-600"
                placeholder="e.g. Living Room, Front Porch, Hallway"
                value={location}
                onChange={e => setLocation(e.target.value)}
              />
            </div>
            <div>
              <label className="block text-slate-700 font-medium mb-1 flex items-center gap-1">
                <RotateCw size={11} className={rotating ? 'animate-spin text-blue-600' : ''} />
                Orientation
              </label>
              <select
                className="w-full bg-white border border-slate-300 rounded-lg px-2 py-1.5 text-slate-900 text-xs focus:outline-none focus:border-blue-600 font-mono"
                value={rotation}
                onChange={e => handleSetRotation(parseInt(e.target.value, 10))}
                disabled={rotating}
              >
                <option value={0}>0° (Landscape)</option>
                <option value={90}>90° (Portrait Right)</option>
                <option value={180}>180° (Inverted)</option>
                <option value={270}>270° (Portrait Left)</option>
              </select>
            </div>
            <div>
              <label className="block text-slate-700 font-medium mb-1">
                Protocol / Hardware Mode
              </label>
              <div className="text-slate-700 bg-white border border-slate-300 rounded-lg px-2.5 py-1.5 text-xs truncate">
                {isWebcamSlot
                  ? (captureMode === 'directshow' ? `DirectShow Webcam (Index ${deviceIndex ?? 1})` : 'HTML5 Browser Webcam Push')
                  : testResult?.format
                  ? `✓ ${testResult.format}`
                  : 'Universal IP / MJPEG / RTSP (Auto)'}
              </div>
            </div>
          </div>

          {/* If CAM-05: DirectShow vs Browser Webcam options */}
          {isWebcamSlot ? (
            <div className="space-y-2 bg-white p-2.5 rounded-lg border border-slate-200">
              <label className="block text-slate-700 font-medium">Webcam Hardware &amp; Mode</label>
              <div className="flex items-center gap-4 text-xs">
                <label className="flex items-center gap-1.5 cursor-pointer text-slate-800">
                  <input
                    type="radio"
                    name={`webcam_mode_${camMeta.name}`}
                    value="directshow"
                    checked={captureMode === 'directshow'}
                    onChange={() => setCaptureMode('directshow')}
                  />
                  <span>DirectShow Hardware (OpenCV Backend)</span>
                </label>
                <label className="flex items-center gap-1.5 cursor-pointer text-slate-800">
                  <input
                    type="radio"
                    name={`webcam_mode_${camMeta.name}`}
                    value="browser"
                    checked={captureMode === 'browser'}
                    onChange={() => setCaptureMode('browser')}
                  />
                  <span>Browser Capture (HTML5 getUserMedia)</span>
                </label>
              </div>

              {captureMode === 'directshow' && (
                <div className="pt-1.5 flex items-center gap-3">
                  <div className="flex-1">
                    <label className="block text-slate-600 text-[11px] mb-1">DirectShow Device Index</label>
                    <select
                      className="w-full bg-white border border-slate-300 rounded-lg px-2 py-1 text-slate-900 text-xs focus:outline-none focus:border-blue-600"
                      value={deviceIndex ?? 1}
                      onChange={e => setDeviceIndex(parseInt(e.target.value, 10))}
                    >
                      {availableWebcams.length > 0 ? (
                        availableWebcams.map(dev => (
                          <option key={dev.index} value={dev.index}>
                            {dev.name} {dev.resolution ? `(${dev.resolution[0]}x${dev.resolution[1]})` : ''} {dev.ready ? '— Ready' : '— In Use'}
                          </option>
                        ))
                      ) : (
                        <>
                          <option value={1}>Device Index 1 (Host Built-in Webcam)</option>
                          <option value={0}>Device Index 0 (Primary)</option>
                          <option value={2}>Device Index 2</option>
                        </>
                      )}
                    </select>
                  </div>
                  <button
                    onClick={fetchWebcams}
                    className="btn-secondary text-xs px-2.5 py-1.5 mt-4 flex items-center gap-1"
                    title="Refresh available DirectShow webcams"
                  >
                    <RefreshCw size={11} /> Rescan
                  </button>
                </div>
              )}
            </div>
          ) : (
            /* For Phone Cameras (CAM-01 to 04) */
            <>
              <div>
                <div className="flex items-center justify-between mb-1">
                  <label className="text-slate-700 font-medium">
                    Stream URL <span className="text-slate-500 font-normal">(Any IP address, port, and endpoint)</span>
                  </label>
                  <button
                    onClick={handleDiscover}
                    disabled={discovering}
                    className="text-[11px] text-blue-600 hover:text-blue-700 flex items-center gap-1 font-medium disabled:opacity-50"
                    title="Scan local subnets / mobile hotspot for active IP Webcam phones"
                  >
                    {discovering ? <Loader size={11} className="animate-spin" /> : <Search size={11} />}
                    {discovering ? 'Scanning Local Subnets…' : 'Scan Local Cameras'}
                  </button>
                </div>
                <input
                  type="text"
                  className="w-full bg-white border border-slate-300 rounded-lg px-2.5 py-1.5 text-slate-900 font-mono text-xs focus:outline-none focus:border-blue-600"
                  placeholder="e.g. http://<phone-ip>:<port>/video or rtsp://<phone-ip>:<port>/h264"
                  value={sourceUrl}
                  onChange={e => { setSourceUrl(e.target.value); setTestResult(null); }}
                />
                <p className="text-slate-500 text-[11px] mt-1">
                  Zero hardcoded IPs: Enter any dynamic phone URL (e.g. <code>http://192.168.x.x:8080/video</code>). Works across Wi-Fi and mobile hotspots.
                </p>
              </div>

              {/* Discovered cameras suggestions pills */}
              {discoveredList && (
                <div className="p-2 rounded-lg bg-white border border-slate-200 text-xs">
                  <p className="font-semibold text-slate-800 mb-1 flex items-center gap-1">
                    <Search size={12} className="text-blue-600" />
                    Local Discovery Results:
                  </p>
                  {discoveredList.length > 0 ? (
                    <div className="flex flex-wrap gap-1.5 mt-1">
                      {discoveredList.map((dev, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => { setSourceUrl(dev.url); setTestResult(null); }}
                          className="bg-blue-50 hover:bg-blue-100 text-blue-800 border border-blue-200 text-[11px] px-2 py-0.5 rounded font-mono transition"
                          title="Click to use this URL"
                        >
                          + {dev.url} ({dev.type})
                        </button>
                      ))}
                    </div>
                  ) : (
                    <p className="text-slate-600 text-[11px]">
                      No active phone webcam servers detected on local subnet / hotspot. Ensure IP Webcam is running on your phone, then enter its URL above.
                    </p>
                  )}
                </div>
              )}

              {/* Optional Camera Authentication */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 bg-white p-2.5 rounded-lg border border-slate-200">
                <div>
                  <label className="block text-slate-600 text-[11px] mb-1 flex items-center gap-1">
                    <User size={11} /> Username <span className="text-slate-400">(Optional)</span>
                  </label>
                  <input
                    type="text"
                    className="w-full bg-white border border-slate-300 rounded-lg px-2.5 py-1 text-slate-900 text-xs focus:outline-none focus:border-blue-600"
                    placeholder="Optional username"
                    value={username}
                    onChange={e => setUsername(e.target.value)}
                  />
                </div>
                <div>
                  <label className="block text-slate-600 text-[11px] mb-1 flex items-center gap-1">
                    <Lock size={11} /> Password <span className="text-slate-400">(Optional)</span>
                  </label>
                  <div className="relative">
                    <input
                      type={showPassword ? "text" : "password"}
                      className="w-full bg-white border border-slate-300 rounded-lg px-2.5 py-1 pr-7 text-slate-900 text-xs focus:outline-none focus:border-blue-600"
                      placeholder={hasPassword ? "•••••••• (Saved)" : "Optional password"}
                      value={password}
                      onChange={e => setPassword(e.target.value)}
                    />
                    <button
                      type="button"
                      onClick={() => setShowPassword(!showPassword)}
                      className="absolute right-2 top-1.5 text-slate-500 hover:text-slate-900 text-[10px]"
                    >
                      {showPassword ? "Hide" : "Show"}
                    </button>
                  </div>
                </div>
              </div>
            </>
          )}

          {/* Test & Save Actions */}
          <div className="flex items-center gap-2 pt-1 flex-wrap">
            <button
              onClick={handleTest}
              disabled={testing || (!isWebcamSlot && !sourceUrl)}
              className="btn-secondary text-xs flex items-center gap-1.5 px-3 py-1.5 disabled:opacity-40"
            >
              {testing ? <Loader size={12} className="animate-spin" /> : <Eye size={12} />}
              {testing ? 'Testing…' : isWebcamSlot ? 'Test Webcam' : 'Test Connection'}
            </button>
            <button onClick={handleSaveUrl} className="btn-primary text-xs px-3 py-1.5">Save Configuration</button>
            <button onClick={() => setShowConfig(false)} className="btn-secondary text-xs px-3 py-1.5">Cancel</button>
          </div>

          {/* Test Diagnostic Result */}
          {testResult && (
            <div className={`p-2.5 rounded-lg text-xs flex items-start gap-2 border ${
              testResult.ok ? 'bg-emerald-50 text-emerald-900 border-emerald-200' : 'bg-red-50 text-red-900 border-red-200'
            }`}>
              {testResult.ok ? (
                <>
                  <CheckCircle size={15} className="shrink-0 mt-0.5 text-emerald-700" />
                  <div>
                    <p className="font-semibold text-emerald-900">{testResult.message || 'Stream verified successfully!'}</p>
                    <p className="text-[11px] text-emerald-800 mt-0.5">
                      Format: {testResult.format || 'Live MJPEG'} &nbsp;·&nbsp;
                      Resolution: {testResult.resolution?.[0]}×{testResult.resolution?.[1]} px &nbsp;·&nbsp;
                      {testResult.fps ? `FPS: ${testResult.fps} · ` : ''}
                      Latency: {testResult.latency_ms ? `${testResult.latency_ms} ms` : 'Verified'}
                    </p>
                  </div>
                </>
              ) : (
                <>
                  <XCircle size={15} className="shrink-0 mt-0.5 text-red-700" />
                  <div>
                    <p className="font-semibold text-red-900">Connection Failed</p>
                    <p className="text-[11px] text-red-800 mt-0.5">{testResult.error}</p>
                    {testResult.tried?.length > 1 && (
                      <p className="text-[10px] text-slate-600 mt-1">Tried endpoints: {testResult.tried.join(', ')}</p>
                    )}
                  </div>
                </>
              )}
            </div>
          )}
        </div>
      )}

      {/* Error Message Strip */}
      {errorMsg && (
        <div className="px-3 py-1.5 bg-red-50 text-red-800 text-xs flex items-start gap-1.5 border-b border-red-200">
          <AlertTriangle size={13} className="shrink-0 mt-0.5 text-red-600" />
          <span className="leading-tight">{errorMsg}</span>
        </div>
      )}

      {/* Video Stream Screen */}
      <div
        ref={videoBoxRef}
        className="relative bg-black aspect-video flex items-center justify-center overflow-hidden select-none"
      >
        {isWebcamSlot && captureMode === 'browser' ? (
          <WebcamFeed
            camName={camMeta.name}
            running={running}
            onActive={() => { setStatus('streaming'); setErrorMsg(null); updateDims(); }}
            onError={(msg) => { setStatus('offline'); setErrorMsg(msg); }}
            onDetection={handleWebcamDetection}
            onVideoReady={updateDims}
          />
        ) : running ? (
          useStream ? (
            <img
              src={API.streamUrl(camMeta.name)}
              alt={`${camMeta.name} Stream`}
              className="w-full h-full object-contain pointer-events-none"
              onLoad={updateDims}
              onError={() => {
                // If streaming response drops, toggle to snapshot polling fallback
                setUseStream(false);
                startPolling();
              }}
            />
          ) : (
            <img
              ref={imgRef}
              src={API.snapshotUrl(camMeta.name)}
              alt={`${camMeta.name} Snapshot`}
              className="w-full h-full object-contain pointer-events-none"
              onLoad={updateDims}
              onError={() => { /* Handled by interval */ }}
            />
          )
        ) : (
          <div className="flex flex-col items-center gap-2 text-slate-600">
            <Camera size={36} className="opacity-40" />
            <span className="text-xs font-mono uppercase tracking-widest text-slate-500">
              {displayState === 'CONFIGURED' ? 'Camera Configured (Standby)' : 'Camera Standby'}
            </span>
          </div>
        )}

        {/* Interactive Restricted Zone SVG Overlay */}
        {(() => {
          if (isCam1) return null;
          const activePoints = isDrawing ? drawingPoints : (savedZone || []);
          if (!isDrawing && (!activePoints || activePoints.length < 3)) return null;
          const isCrossing = isDrawing && checkPolygonSelfIntersection(activePoints);

          return (
            <svg
              className="absolute z-20"
              style={{
                left: `${dims.x0}px`,
                top: `${dims.y0}px`,
                width: `${dims.width}px`,
                height: `${dims.height}px`,
                pointerEvents: isDrawing ? 'auto' : 'none',
                cursor: isDrawing ? 'crosshair' : 'default',
              }}
              viewBox="0 0 1000 1000"
              preserveAspectRatio="none"
              onClick={handleOverlayClick}
            >
              {/* Completed polygon boundary & fill */}
              {activePoints.length >= 3 && (
                <polygon
                  points={activePoints.map(p => `${p[0] * 1000},${p[1] * 1000}`).join(' ')}
                  fill={isDrawing ? (isCrossing ? 'rgba(239, 68, 68, 0.45)' : 'rgba(239, 68, 68, 0.28)') : 'rgba(245, 158, 11, 0.22)'}
                  stroke={isDrawing ? (isCrossing ? '#dc2626' : '#ef4444') : '#f59e0b'}
                  strokeWidth={isCrossing ? '4.5' : '3.5'}
                  strokeDasharray={isDrawing ? '8 4' : 'none'}
                />
              )}

              {/* Incomplete 2-point connecting line */}
              {isDrawing && activePoints.length === 2 && (
                <line
                  x1={activePoints[0][0] * 1000}
                  y1={activePoints[0][1] * 1000}
                  x2={activePoints[1][0] * 1000}
                  y2={activePoints[1][1] * 1000}
                  stroke="#ef4444"
                  strokeWidth="3.5"
                  strokeDasharray="8 4"
                />
              )}

              {/* Vertex Markers */}
              {activePoints.map((p, idx) => (
                <g key={idx}>
                  <circle
                    cx={p[0] * 1000}
                    cy={p[1] * 1000}
                    r="15"
                    fill={isDrawing ? '#dc2626' : '#d97706'}
                    stroke="#ffffff"
                    strokeWidth="2.5"
                  />
                  <text
                    x={p[0] * 1000}
                    y={p[1] * 1000 + 4}
                    textAnchor="middle"
                    fill="#ffffff"
                    fontSize="11"
                    fontWeight="bold"
                    className="select-none pointer-events-none"
                  >
                    {idx + 1}
                  </text>
                </g>
              ))}
            </svg>
          );
        })()}

        {/* Drawing Prompt Tag on Top of Video */}
        {isDrawing && (
          <div className="absolute top-2 left-1/2 -translate-x-1/2 z-30 pointer-events-none">
            <span className={`text-[11px] px-3 py-1 rounded-full font-bold shadow-lg border backdrop-blur-sm ${
              drawingPoints.length < 3
                ? 'bg-amber-950/90 text-amber-200 border-amber-600/80 animate-pulse'
                : 'bg-emerald-950/90 text-emerald-200 border-emerald-600/80'
            }`}>
              {drawingPoints.length === 0
                ? 'Click on video to place polygon points'
                : drawingPoints.length < 3
                ? `${drawingPoints.length} point(s) placed — Add ${3 - drawingPoints.length} more`
                : `${drawingPoints.length} vertices — Ready to Save`}
            </span>
          </div>
        )}

        {/* Live Active Threat Overlay Tag */}
        {events.length > 0 && events[0].type === 'detection' && (
          <div className="absolute top-2.5 left-2.5 z-10 animate-bounce">
            <span className={`text-[11px] px-2.5 py-1 rounded-md font-bold uppercase tracking-wide border shadow-lg ${
              SEVERITY_STYLES[events[0].severity] || 'bg-red-600 text-white border-red-400'
            }`}>
              ! {events[0].label || events[0].threat_type} ({Math.round(events[0].confidence * 100)}%)
            </span>
          </div>
        )}

        {/* Connecting Indicator Pill */}
        {displayState === 'CONNECTING' && (
          <div className="absolute top-2.5 right-2.5 bg-black/80 backdrop-blur-sm border border-amber-500/50 px-2.5 py-1 rounded-md flex items-center gap-2 z-10 pointer-events-none shadow-md">
            <Loader size={13} className="animate-spin text-amber-400" />
            <span className="text-amber-200 text-[11px] font-medium tracking-wide">Connecting…</span>
          </div>
        )}
      </div>

      {/* Control Buttons */}
      <div className="flex items-center justify-between px-3.5 py-2.5 bg-slate-50 border-t border-slate-200">
        <div className="flex items-center gap-2">
          {!running ? (
            <button
              onClick={handleStart}
              disabled={actionBusy || (!isWebcamSlot && !sourceUrl && !dbCamera.source_url)}
              className="btn-primary text-xs flex items-center gap-1.5 px-3 py-1.5 disabled:opacity-40"
            >
              {actionBusy ? <Loader size={12} className="animate-spin" /> : <Play size={12} />}
              Start Monitoring
            </button>
          ) : (
            <button
              onClick={handleStop}
              disabled={actionBusy}
              className="bg-red-50 hover:bg-red-100 border border-red-200 text-red-800 font-medium rounded-lg text-xs flex items-center gap-1.5 px-3 py-1.5 transition-colors"
            >
              {actionBusy ? <Loader size={12} className="animate-spin" /> : <Square size={12} />}
              Stop
            </button>
          )}

          {!isWebcamSlot && !sourceUrl && !dbCamera.source_url && !running && (
            <span className="text-slate-500 text-[11px]">Click ⚙️ to enter phone URL</span>
          )}
        </div>

        {isLive && (
          <span className="text-[11px] text-slate-600 font-mono">
            {isWebcamSlot && captureMode === 'browser' ? 'AI Push: Active' : useStream ? 'MJPEG Stream' : 'Snapshot Poll'}
          </span>
        )}
      </div>

      {/* Critical Alert Banner (visually prominent when active) */}
      {hasCriticalAlert && (
        <div className="px-3.5 py-2 bg-red-600 text-white text-xs font-bold flex items-center justify-between gap-2">
          <span className="flex items-center gap-1.5">
            <ShieldAlert size={14} className="shrink-0" />
            CRITICAL THREAT ACTIVE: {events[0]?.label || telemetry?.summary || 'Immediate Attention Required'}
          </span>
          <span className="uppercase tracking-wider text-[10px] bg-white/20 px-2 py-0.5 rounded">
            CRITICAL
          </span>
        </div>
      )}

      {/* Simple Status & Detection Summary */}
      <div className="px-3.5 py-2.5 bg-white border-t border-slate-200 flex items-center justify-between gap-3 text-xs">
        <div className="flex items-center gap-2 min-w-0">
          <span
            className={`inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-bold shrink-0 ${
              hasCriticalAlert
                ? 'bg-red-600 text-white'
                : hasWarningAlert
                ? 'bg-amber-100 text-amber-900 border border-amber-300'
                : isLive
                ? 'bg-emerald-50 text-emerald-800 border border-emerald-200'
                : 'bg-slate-100 text-slate-600 border border-slate-200'
            }`}
          >
            {hasCriticalAlert ? 'CRITICAL' : hasWarningAlert ? 'WARNING' : isLive ? 'SAFE' : 'STANDBY'}
          </span>
          <span className="text-slate-800 font-medium truncate" title={telemetry?.summary}>
            {isLive
              ? (telemetry?.summary || (isCam1 ? 'Watching for people' : 'Area clear'))
              : displayState === 'CONFIGURED'
              ? 'Camera ready — press Start Monitoring'
              : 'Camera offline'}
          </span>
        </div>

        <span className="text-[11px] text-slate-500 shrink-0">
          {isCam1 ? 'People Detection' : (savedZone?.length >= 3 ? 'Fire · Fall · Area' : 'Fire · Fall')}
        </span>
      </div>

      {/* Zone Action Feedback Banner */}
      {zoneFeedback && (
        <div className={`px-3.5 py-2 text-xs flex items-center justify-between border-t transition-all ${
          zoneFeedback.type === 'error'
            ? 'bg-red-50 text-red-800 border-red-200'
            : zoneFeedback.type === 'success'
            ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
            : 'bg-amber-50 text-amber-800 border-amber-200'
        }`}>
          <div className="flex items-center gap-2">
            {zoneFeedback.type === 'error' ? <AlertTriangle size={14} className="text-red-600 shrink-0" />
             : zoneFeedback.type === 'success' ? <CheckCircle size={14} className="text-emerald-600 shrink-0" />
             : <Crosshair size={14} className="text-amber-700 shrink-0" />}
            <span>{zoneFeedback.message}</span>
          </div>
          <button
            onClick={() => setZoneFeedback(null)}
            className="text-slate-500 hover:text-slate-900 text-xs ml-2 p-0.5 rounded"
          >
            ✕
          </button>
        </div>
      )}

      {/* Role / Restricted Zone Control Toolbar */}
      {isCam1 ? (
        <div className="px-3.5 py-2.5 bg-slate-50 border-t border-slate-200 flex items-center justify-between text-xs">
          <div className="flex items-center gap-1.5 text-blue-800 font-medium">
            <Eye size={13} className="text-blue-600" />
            <span>Monitored: Person Presence (YOLOv8n)</span>
          </div>
          <span className="text-[10px] text-blue-800 bg-blue-50 px-2 py-0.5 rounded border border-blue-200 font-mono">
            Tracking &amp; Cooldown Active
          </span>
        </div>
      ) : (
        <div className="px-3.5 py-2.5 bg-slate-50 border-t border-slate-200 flex items-center justify-between gap-2 flex-wrap text-xs">
          <div className="flex items-center gap-1.5">
            <Crosshair size={13} className={isDrawing ? 'text-red-600 animate-pulse' : savedZone?.length >= 3 ? 'text-amber-600' : 'text-slate-400'} />
            <span className="text-slate-700 font-medium">
              {isDrawing
                ? `Drawing Zone (${drawingPoints.length} pts)`
                : savedZone?.length >= 3
                ? `Zone Active (${savedZone.length} vertices)`
                : 'No Zone Configured'}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            {!isDrawing ? (
              <>
                <button
                  onClick={handleStartDrawing}
                  className="btn-secondary text-[11px] px-2.5 py-1 flex items-center gap-1"
                  title="Draw a custom restricted polygon area on this camera"
                >
                  <Edit3 size={11} className="text-amber-600" />
                  Draw Zone
                </button>
                {savedZone?.length >= 3 && (
                  <button
                    onClick={handleClearZone}
                    disabled={zoneSaving}
                    className="bg-red-50 hover:bg-red-100 text-red-700 border border-red-200 rounded-lg text-[11px] px-2 py-1 flex items-center gap-1 transition-colors"
                    title="Clear the saved restricted zone"
                  >
                    <Trash2 size={11} />
                    Clear Zone
                  </button>
                )}
              </>
            ) : (
              <>
                <button
                  onClick={handleSaveZone}
                  disabled={zoneSaving || drawingPoints.length < 3 || checkPolygonSelfIntersection(drawingPoints)}
                  className="bg-emerald-600 hover:bg-emerald-700 disabled:opacity-40 disabled:cursor-not-allowed text-white text-[11px] px-2.5 py-1 rounded-lg font-medium flex items-center gap-1 transition shadow-xs"
                  title={checkPolygonSelfIntersection(drawingPoints) ? "Cannot save self-intersecting polygon" : "Save this restricted polygon"}
                >
                  {zoneSaving ? <Loader size={11} className="animate-spin" /> : <Check size={11} />}
                  Save Zone
                </button>
                <button
                  onClick={handleCancelDrawing}
                  disabled={zoneSaving}
                  className="btn-secondary text-[11px] px-2 py-1 flex items-center gap-1"
                  title="Cancel drawing without saving"
                >
                  <X size={11} />
                  Cancel Drawing
                </button>
                <button
                  onClick={handleClearZone}
                  disabled={zoneSaving || drawingPoints.length === 0}
                  className="bg-red-50 hover:bg-red-100 text-red-700 text-[11px] px-2 py-1 rounded-lg border border-red-200 flex items-center gap-1 transition disabled:opacity-40"
                  title="Clear in-progress points"
                >
                  <Trash2 size={11} />
                  Clear Zone
                </button>
              </>
            )}
          </div>
        </div>
      )}

      {/* Real-time Threat Event Log */}
      {events.length > 0 && (
        <div className="px-3.5 pb-3 pt-2 space-y-1.5 border-t border-slate-200 bg-white">
          <p className="text-[11px] font-semibold text-slate-600 uppercase tracking-wider">Recent AI Detections</p>
          {events.slice(0, 3).map((ev, i) => (
            <div key={i} className="flex items-center justify-between text-xs py-0.5">
              <span className="flex items-center gap-1.5 text-slate-800 font-medium truncate max-w-[200px]">
                <AlertTriangle size={11} className="text-amber-600 shrink-0" />
                {ev.label || ev.threat_type}
              </span>
              <span className={`text-[10px] px-1.5 py-0.5 rounded uppercase font-semibold border ${
                SEVERITY_STYLES[ev.severity] || 'bg-slate-100 text-slate-700 border-slate-200'
              }`}>
                {ev.severity} ({Math.round(ev.confidence * 100)}%)
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ─── WebcamFeed Component (Laptop Built-in Camera) ─────────────────────────
function WebcamFeed({ camName, running, onActive, onError, onDetection, onVideoReady }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const frameInterval = useRef(null);

  const [active, setActive] = useState(false);
  const [permError, setPermError] = useState(null);

  const stopCapture = useCallback(() => {
    if (frameInterval.current) {
      clearInterval(frameInterval.current);
      frameInterval.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setActive(false);
  }, []);

  const sendWebcamFrame = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2) return;

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      async blob => {
        if (!blob) return;
        try {
          const res = await API.pushWebcamFrame(camName, blob);
          if (res?.events && res.events.length > 0) {
            onDetection?.(res.events);
          }
        } catch {}
      },
      'image/jpeg',
      0.72
    );
  }, [camName, onDetection]);

  const startCapture = useCallback(async () => {
    setPermError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 20 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setActive(true);
      onActive?.();

      // Dispatch frame to backend every 400ms (~2.5 FPS) for YOLO & Threat Engine temporal tracking
      frameInterval.current = setInterval(sendWebcamFrame, 400);
    } catch (err) {
      let msg = 'Failed to access webcam.';
      if (err.name === 'NotAllowedError') {
        msg = 'Camera permission denied. Allow camera access in browser address bar.';
      } else if (err.name === 'NotFoundError') {
        msg = 'No physical webcam detected on this laptop.';
      }
      setPermError(msg);
      onError?.(msg);
    }
  }, [onActive, onError, sendWebcamFrame]);

  useEffect(() => {
    if (running) {
      startCapture();
    } else {
      stopCapture();
    }
    return () => stopCapture();
  }, [running, startCapture, stopCapture]);

  if (permError) {
    return (
      <div className="p-4 text-center text-xs text-red-300 flex flex-col items-center gap-2 max-w-xs">
        <XCircle size={28} className="text-red-500" />
        <p className="font-medium">{permError}</p>
      </div>
    );
  }

  if (!running) {
    return (
      <div className="flex flex-col items-center gap-2 text-slate-600">
        <Camera size={36} className="opacity-40" />
        <span className="text-xs font-mono uppercase tracking-widest text-slate-500">Webcam Standby</span>
      </div>
    );
  }

  return (
    <div className="relative w-full h-full">
      <video
        ref={videoRef}
        muted
        playsInline
        onLoadedMetadata={() => onVideoReady?.()}
        onResize={() => onVideoReady?.()}
        className="w-full h-full object-contain"
      />
      <canvas ref={canvasRef} className="hidden" />
      {active && (
        <div className="absolute bottom-2.5 right-2.5 flex items-center gap-1.5 text-[11px] bg-slate-900/80 text-green-400 font-mono px-2 py-0.5 rounded border border-green-800/40">
          <span className="w-1.5 h-1.5 rounded-full bg-green-400 animate-pulse" />
          AI Analyzing (~2.5 FPS)
        </div>
      )}
    </div>
  );
}

// ─── WebCap & Android IP Camera Setup Guide ────────────────────────────────
function IPWebcamGuide() {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between px-4 py-3.5 text-left hover:bg-slate-50 transition"
      >
        <span className="text-sm font-semibold text-slate-900 flex items-center gap-2">
          <Settings size={15} className="text-blue-600" />
          Android Phone Camera Integration (WebCap / IP Webcam) &amp; Hotspot Guide
        </span>
        <span className="text-slate-600 text-xs font-medium">{open ? 'Hide Guide ▲' : 'Show Guide ▼'}</span>
      </button>

      {open && (
        <div className="px-4 pb-5 text-xs text-slate-700 space-y-4 border-t border-slate-200 pt-4 bg-slate-50">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-1">
              <p className="font-semibold text-slate-900">Step 1: Network Connection (Local Wi-Fi or Hotspot)</p>
              <p className="text-slate-600 leading-relaxed">
                Turn on the <strong>Mobile Hotspot</strong> on one phone or connect all phones and the laptop to the same Wi-Fi router. All devices receive local IP addresses on the same subnet (e.g. <code>192.168.43.x</code> or <code>192.168.1.x</code>).
              </p>
            </div>

            <div className="space-y-1">
              <p className="font-semibold text-slate-900">Step 2: Start Camera Stream in WebCap</p>
              <p className="text-slate-600 leading-relaxed">
                Open <strong>WebCap</strong> (or <strong>IP Webcam</strong>) on each Android phone and start broadcasting. The phone will display its streaming URL (e.g. <code>http://&lt;phone-ip&gt;:8080/video</code>).
              </p>
            </div>

            <div className="space-y-1">
              <p className="font-semibold text-slate-900">Step 3: Test and Auto-Detect Stream in WatchNet</p>
              <p className="text-slate-600 leading-relaxed">
                Click ⚙️ on the corresponding camera card. Paste the URL shown on the phone. Click <strong>Test Connection</strong>. WatchNet automatically probes the phone, parses WebCap&apos;s video stream, and verifies connectivity.
              </p>
            </div>

            <div className="space-y-1">
              <p className="font-semibold text-slate-900">Step 4: Save &amp; Start Live Monitoring</p>
              <p className="text-slate-600 leading-relaxed">
                Optionally name your room/location (e.g. &quot;Living Room&quot;, &quot;Front Door&quot;). Click <strong>Save Configuration</strong>, then click <strong>Start</strong> to begin real-time surveillance and AI threat detection.
              </p>
            </div>
          </div>

          <div className="rounded-lg border border-blue-200 bg-blue-50 p-3 text-blue-900">
            <p className="font-bold mb-1">Android Hotspot &amp; Windows Mobile Hotspot (Recommended for zero network isolation):</p>
            <p className="text-blue-800 leading-relaxed mb-1.5">
              <strong>Campus/Corporate Wi-Fi Client Isolation:</strong> University or public Wi-Fi networks block direct phone-to-laptop connections (Error ETIMEDOUT).
            </p>
            <p className="text-blue-800 leading-relaxed">
              <strong>Quick Fix:</strong> Turn on <strong>Mobile Hotspot in Windows</strong> (Settings &gt; Network &amp; Internet &gt; Mobile Hotspot). Connect your phone to this hotspot. In IP Webcam / WebCap, note the new IP (typically <code>192.168.137.x:8080</code>) and enter it in WatchNet. This provides a direct, uninterrupted link with zero isolation!
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
