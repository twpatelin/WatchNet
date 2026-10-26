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
  Edit3, Check, X, Trash2, Crosshair, MapPin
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
        <div className="rounded-xl border border-red-800 bg-red-950/30 p-6 text-center space-y-3">
          <ShieldAlert size={36} className="text-red-400 mx-auto" />
          <h3 className="text-lg font-bold text-red-200">Live Surveillance View Encountered An Issue</h3>
          <p className="text-slate-300 text-xs max-w-md mx-auto">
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
  { name: 'WATCHNET-CAM-02', label: 'Phone 2 — Threats (Zone, Fall, Fire)',   type: 'rtsp',        role: 'three_threats', slot: 2 },
  { name: 'WATCHNET-CAM-03', label: 'Phone 3 — Threats (Zone, Fall, Fire)',   type: 'rtsp',        role: 'three_threats', slot: 3 },
  { name: 'WATCHNET-CAM-04', label: 'Phone 4 — Threats (Zone, Fall, Fire)',   type: 'rtsp',        role: 'three_threats', slot: 4 },
  { name: 'WATCHNET-CAM-05', label: 'Laptop Webcam (Zone, Fall, Fire)',       type: 'webcam_push', role: 'three_threats', slot: 5 },
];

const SEVERITY_STYLES = {
  critical: 'bg-red-600 text-white border-red-400',
  high:     'bg-orange-500 text-white border-orange-300',
  medium:   'bg-amber-500 text-black border-amber-300',
  low:      'bg-blue-600 text-white border-blue-400',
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
      <div className="flex flex-wrap items-center justify-between gap-4 bg-slate-900/60 p-4 rounded-xl border border-slate-800">
        <div>
          <h2 className="text-xl font-bold text-slate-100 flex items-center gap-2">
            <Camera size={22} className="text-accent" />
            Live Surveillance &amp; AI Threat Monitoring
          </h2>
          <p className="text-slate-400 text-xs mt-1">
            5 surveillance channels — {activeCount} cameras active. Threat Engine active: Zone Intrusion, Fall Detection, &amp; Fire Hazard.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setSoundEnabled(!soundEnabled)}
            className={`btn-secondary text-xs flex items-center gap-1.5 px-3 py-1.5 rounded-lg border ${
              soundEnabled ? 'text-green-400 border-green-800/60' : 'text-slate-400 border-slate-700'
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
    <div className="rounded-xl border border-blue-600/40 bg-blue-950/20 p-4 text-sm text-blue-200">
      <div className="flex items-center gap-2 font-semibold text-blue-300 mb-1.5">
        <ShieldAlert size={16} /> WatchNet CCTV Phone Setup (WebCap / IP Webcam)
      </div>
      <ol className="list-decimal list-inside space-y-1 text-xs text-blue-200/90 leading-relaxed">
        <li><strong>Laptop Webcam (CAM-05):</strong> Ready immediately. Click <strong>Start</strong> on CAM-05 and grant browser permission.</li>
        <li><strong>Android Phones (CAM-01 to 04):</strong> Launch <strong>WebCap</strong> (or <strong>IP Webcam</strong>) on your Android phone.</li>
        <li>Connect laptop and all phones to the same mobile hotspot / Wi-Fi network.</li>
        <li>In WebCap / IP Webcam, start the camera server. Note the displayed URL (e.g. <code>http://192.168.43.120:8080</code>).</li>
        <li>Click ⚙️ on the camera card, enter the URL, click <strong>Test Connection</strong> (WatchNet auto-detects WebCap's MJPEG stream!), and click <strong>Save</strong>.</li>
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
  const isWebcam = camMeta.type === 'webcam_push';
  const isCam1 = camMeta.name === 'WATCHNET-CAM-01' || camMeta.role === 'person_only';

  const [status, setStatus] = useState('idle'); // 'idle' | 'connecting' | 'live' | 'error'
  const [errorMsg, setErrorMsg] = useState(null);
  const [fps, setFps] = useState(0);
  const [events, setEvents] = useState([]);
  const [showConfig, setShowConfig] = useState(false);
  const [sourceUrl, setSourceUrl] = useState(dbCamera.source_url ?? '');
  const [location, setLocation] = useState(dbCamera.location ?? '');
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState(null);
  const [actionBusy, setActionBusy] = useState(false);
  const [useStream, setUseStream] = useState(true);

  useEffect(() => {
    if (dbCamera.source_url !== undefined) setSourceUrl(dbCamera.source_url || '');
    if (dbCamera.location !== undefined) setLocation(dbCamera.location || '');
  }, [dbCamera.source_url, dbCamera.location]);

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

  const running = status !== 'idle';
  const isLive = status === 'live';

  // ── Dimension Normalization for Interactive Polygon Overlay ───────────────
  const updateDims = useCallback(() => {
    const el = videoBoxRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;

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
        setDims({ x0: 0, y0, width, height });
      } else {
        const height = rect.height;
        const width = rect.height * mediaRatio;
        const x0 = (rect.width - width) / 2;
        setDims({ x0, y0: 0, width, height });
      }
    } else {
      setDims({ x0: 0, y0: 0, width: rect.width, height: rect.height });
    }
  }, []);

  useEffect(() => {
    updateDims();
    const el = videoBoxRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => updateDims());
    ro.observe(el);
    window.addEventListener('resize', updateDims);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', updateDims);
    };
  }, [updateDims]);

  // ── Interactive Polygon Drawing Handlers ─────────────────────────────────
  const handleStartDrawing = () => {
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

    const clickX = e.clientX - rect.left - dims.x0;
    const clickY = e.clientY - rect.top - dims.y0;

    if (dims.width <= 0 || dims.height <= 0) return;

    const normX = Math.max(0.0, Math.min(1.0, clickX / dims.width));
    const normY = Math.max(0.0, Math.min(1.0, clickY / dims.height));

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
          if (msg.connected) {
            setStatus('live');
            setErrorMsg(null);
          } else if (!isWebcam) {
            setStatus(isRunningRef.current ? 'connecting' : 'idle');
            if (msg.error) setErrorMsg(msg.error);
          }
        } else if (msg.type === 'heartbeat') {
          if (!isWebcam) setFps(msg.fps || 0);
          setStatus('live');
          setErrorMsg(null);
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
  }, [camMeta.name, isWebcam, onThreatDetected]);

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
      const res = await API.testCamera(camMeta.name, sourceUrl);
      setTestResult(res);
      if (res.active_url && res.active_url !== sourceUrl) {
        setSourceUrl(res.active_url);
      }
    } catch (e) {
      setTestResult({ ok: false, error: e?.response?.data?.detail || String(e) });
    } finally {
      setTesting(false);
    }
  };

  const handleSaveUrl = async () => {
    try {
      await API.updateCamera(camMeta.name, { source_url: sourceUrl, location: location });
      setShowConfig(false);
      setTestResult(null);
      onRefresh();
    } catch (e) {
      alert('Save failed: ' + (e?.response?.data?.detail || e.message));
    }
  };

  const handleStart = async () => {
    setActionBusy(true);
    setEvents([]);
    try {
      await API.startCamera(camMeta.name, sourceUrl || undefined);
      isRunningRef.current = true;
      setStatus(isWebcam ? 'live' : 'connecting');
      setErrorMsg(null);
      connectWs();
      if (!isWebcam && !useStream) {
        startPolling();
      }
    } catch (e) {
      setStatus('error');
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

  // Status visual badge
  const statusBadge = {
    idle:       <span className="flex items-center gap-1.5 text-slate-500 text-xs font-medium"><WifiOff size={13}/> Idle</span>,
    connecting: <span className="flex items-center gap-1.5 text-amber-400 text-xs font-medium"><Loader size={13} className="animate-spin"/> Connecting…</span>,
    live:       <span className="flex items-center gap-1.5 text-green-400 text-xs font-semibold"><span className="w-2 h-2 rounded-full bg-green-400 animate-pulse inline-block"/> Live {fps > 0 ? `(${fps} fps)` : ''}</span>,
    error:      <span className="flex items-center gap-1.5 text-red-400 text-xs font-medium"><XCircle size={13}/> Offline</span>,
  }[status];

  const cardBorder = isLive ? 'border-green-600/50 shadow-green-950/20'
                   : status === 'connecting' ? 'border-amber-600/40'
                   : status === 'error' ? 'border-red-600/40'
                   : 'border-slate-800';

  return (
    <div className={`rounded-xl border bg-slate-900/90 overflow-hidden flex flex-col shadow-lg transition-all ${cardBorder}`}>
      {/* Header */}
      <div className="flex items-center justify-between px-3.5 py-2.5 bg-slate-800/80 border-b border-slate-800">
        <div className="flex items-center gap-2">
          <Camera size={16} className={isLive ? 'text-green-400' : 'text-slate-400'} />
          <div>
            <div className="flex items-center gap-1.5 flex-wrap">
              <p className="text-slate-100 text-sm font-semibold tracking-wide leading-none">{camMeta.name}</p>
              {location && (
                <span className="text-[10px] bg-blue-900/40 text-blue-300 border border-blue-700/50 px-1.5 py-0.5 rounded font-medium">
                  {location}
                </span>
              )}
              {isCam1 ? (
                <span className="text-[9px] bg-blue-950/90 text-blue-300 border border-blue-600/60 px-1.5 py-0.5 rounded font-bold uppercase tracking-wider">
                  👤 Person Only
                </span>
              ) : (
                <span className="text-[9px] bg-amber-950/90 text-amber-300 border border-amber-600/60 px-1.5 py-0.5 rounded font-bold uppercase tracking-wider">
                  🛡️ Threats
                </span>
              )}
            </div>
            <p className="text-slate-400 text-xs mt-0.5">{location || camMeta.label}</p>
          </div>
        </div>
        <div className="flex items-center gap-2.5">
          {statusBadge}
          {canEdit && !isWebcam && (
            <button
              onClick={() => { setShowConfig(!showConfig); setTestResult(null); }}
              className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-400 hover:text-white transition"
              title="Camera Stream Configuration"
            >
              <Settings size={14} />
            </button>
          )}
        </div>
      </div>

      {/* Stream Config Drawer */}
      {showConfig && !isWebcam && (
        <div className="px-3.5 py-3 border-b border-slate-700/80 bg-slate-950/70 space-y-2.5 text-xs">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            <div>
              <label className="block text-slate-300 font-medium mb-1">
                Room / Location Name
              </label>
              <input
                type="text"
                className="w-full bg-slate-800 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100 text-xs focus:outline-none focus:border-accent"
                placeholder="e.g. Living Room, Front Porch"
                value={location}
                onChange={e => setLocation(e.target.value)}
              />
            </div>
            <div>
              <label className="block text-slate-300 font-medium mb-1">
                Stream Protocol / Format
              </label>
              <div className="text-slate-400 bg-slate-800/80 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs">
                {testResult?.format ? `✓ ${testResult.format}` : 'WebCap / MJPEG / RTSP (Auto)'}
              </div>
            </div>
          </div>

          <div>
            <label className="block text-slate-300 font-medium mb-1">
              Stream URL <span className="text-slate-500">(WebCap or IP Webcam on phone)</span>
            </label>
            <input
              type="text"
              className="w-full bg-slate-800 border border-slate-700 rounded-lg px-2.5 py-1.5 text-slate-100 font-mono text-xs focus:outline-none focus:border-accent"
              placeholder="http://192.168.43.120:8080/video or http://192.168.43.120:8080"
              value={sourceUrl}
              onChange={e => { setSourceUrl(e.target.value); setTestResult(null); }}
            />
            <p className="text-slate-500 text-[11px] mt-1">
              Paste the exact URL from WebCap or IP Webcam. Webpage URLs, <code>/video</code>, and RTSP are auto-resolved!
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={handleTest}
              disabled={testing || !sourceUrl}
              className="btn-secondary text-xs flex items-center gap-1.5 px-3 py-1 disabled:opacity-40"
            >
              {testing ? <Loader size={12} className="animate-spin" /> : <Eye size={12} />}
              {testing ? 'Testing…' : 'Test Connection'}
            </button>
            <button onClick={handleSaveUrl} className="btn-primary text-xs px-3 py-1">Save Configuration</button>
            <button onClick={() => setShowConfig(false)} className="btn-secondary text-xs px-3 py-1">Cancel</button>
          </div>

          {testResult && (
            <div className={`p-2.5 rounded-lg text-xs flex items-start gap-2 border ${
              testResult.ok ? 'bg-green-950/40 text-green-300 border-green-800/40' : 'bg-red-950/40 text-red-300 border-red-800/40'
            }`}>
              {testResult.ok ? (
                <>
                  <CheckCircle size={15} className="shrink-0 mt-0.5 text-green-400" />
                  <div>
                    <p className="font-semibold text-green-300">{testResult.message || 'Stream verified successfully!'}</p>
                    <p className="text-[11px] text-green-400/80 mt-0.5">
                      Format: {testResult.format || 'Live MJPEG'} &nbsp;·&nbsp; Resolution: {testResult.resolution?.[0]}×{testResult.resolution?.[1]} px
                    </p>
                  </div>
                </>
              ) : (
                <>
                  <XCircle size={15} className="shrink-0 mt-0.5 text-red-400" />
                  <span>{testResult.error}</span>
                </>
              )}
            </div>
          )}
        </div>
      )}

      {/* Error Message Strip */}
      {errorMsg && (
        <div className="px-3 py-1.5 bg-red-950/50 text-red-300 text-xs flex items-start gap-1.5 border-b border-red-900/40">
          <AlertTriangle size={13} className="shrink-0 mt-0.5 text-red-400" />
          <span className="leading-tight">{errorMsg}</span>
        </div>
      )}

      {/* Video Stream Screen */}
      <div
        ref={videoBoxRef}
        className="relative bg-black aspect-video flex items-center justify-center overflow-hidden select-none"
      >
        {isWebcam ? (
          <WebcamFeed
            camName={camMeta.name}
            running={running}
            onActive={() => { setStatus('live'); setErrorMsg(null); }}
            onError={(msg) => { setStatus('error'); setErrorMsg(msg); }}
            onDetection={handleWebcamDetection}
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
            <span className="text-xs font-mono uppercase tracking-widest text-slate-500">Camera Standby</span>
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

        {/* Connecting Spinner Overlay */}
        {status === 'connecting' && !isWebcam && (
          <div className="absolute inset-0 bg-black/75 flex flex-col items-center justify-center gap-2 z-10">
            <Loader size={26} className="animate-spin text-amber-400" />
            <span className="text-amber-200 text-xs font-medium">Connecting to IP Stream…</span>
          </div>
        )}
      </div>

      {/* Control Buttons */}
      <div className="flex items-center justify-between px-3.5 py-2.5 bg-slate-800/40 border-t border-slate-800">
        <div className="flex items-center gap-2">
          {!running ? (
            <button
              onClick={handleStart}
              disabled={actionBusy || (!isWebcam && !sourceUrl && !dbCamera.source_url)}
              className="btn-primary text-xs flex items-center gap-1.5 px-3 py-1.5 disabled:opacity-40"
            >
              {actionBusy ? <Loader size={12} className="animate-spin" /> : <Play size={12} />}
              Start Monitoring
            </button>
          ) : (
            <button
              onClick={handleStop}
              disabled={actionBusy}
              className="btn-secondary text-xs flex items-center gap-1.5 px-3 py-1.5 text-red-300 hover:text-white"
            >
              {actionBusy ? <Loader size={12} className="animate-spin" /> : <Square size={12} />}
              Stop
            </button>
          )}

          {!isWebcam && !sourceUrl && !dbCamera.source_url && !running && (
            <span className="text-slate-500 text-[11px]">Click ⚙️ to enter phone URL</span>
          )}
        </div>

        {isLive && (
          <span className="text-[11px] text-slate-400 font-mono">
            {isWebcam ? 'AI Push: Active' : useStream ? 'MJPEG Stream' : 'Snapshot Poll'}
          </span>
        )}
      </div>

      {/* AI Health & Detection Telemetry Diagnostics */}
      <div className="px-3.5 py-2 bg-slate-950/60 border-t border-slate-800/90 text-[11px] grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono">
        <div>
          <span className="text-slate-500 block text-[10px]">INFERENCE</span>
          <span className={running ? 'text-green-400 font-semibold' : 'text-slate-500'}>
            {running ? '● Active' : '○ Standby'}
          </span>
        </div>
        <div>
          <span className="text-slate-500 block text-[10px]">CAPTURE</span>
          <span className="text-slate-300">
            {isLive ? `${fps || 0} FPS` : (running ? 'Buffering...' : 'Offline')}
          </span>
        </div>
        <div>
          <span className="text-slate-500 block text-[10px]">DETECTIONS</span>
          <span className="text-slate-300">
            {events.length > 0 ? `${events.length} in session` : `${dbCamera.detections_count || 0} total`}
          </span>
        </div>
        <div>
          <span className="text-slate-500 block text-[10px]">ENGINES</span>
          <span className="text-slate-300 truncate block" title={(dbCamera.assigned_detectors || (isCam1 ? ['Person Presence'] : (savedZone?.length >= 3 ? ['Zone Intrusion', 'Fall', 'Fire'] : ['Fall Detection', 'Fire Detection', 'Zone Intrusion (Disabled)'] ))).join(', ')}>
            {isCam1 ? 'Person (YOLOv8n)' : (savedZone?.length >= 3 ? 'Zone · Fall · Fire' : 'Fall · Fire (No Zone)')}
          </span>
        </div>
      </div>

      {/* Zone Action Feedback Banner */}
      {zoneFeedback && (
        <div className={`px-3.5 py-2 text-xs flex items-center justify-between border-t transition-all ${
          zoneFeedback.type === 'error'
            ? 'bg-red-950/70 text-red-300 border-red-800/50'
            : zoneFeedback.type === 'success'
            ? 'bg-green-950/70 text-green-300 border-green-800/50'
            : 'bg-amber-950/70 text-amber-300 border-amber-800/50'
        }`}>
          <div className="flex items-center gap-2">
            {zoneFeedback.type === 'error' ? <AlertTriangle size={14} className="text-red-400 shrink-0" />
             : zoneFeedback.type === 'success' ? <CheckCircle size={14} className="text-green-400 shrink-0" />
             : <Crosshair size={14} className="text-amber-400 shrink-0" />}
            <span>{zoneFeedback.message}</span>
          </div>
          <button
            onClick={() => setZoneFeedback(null)}
            className="text-slate-400 hover:text-white text-xs ml-2 p-0.5 rounded"
          >
            ✕
          </button>
        </div>
      )}

      {/* Role / Restricted Zone Control Toolbar */}
      {isCam1 ? (
        <div className="px-3.5 py-2.5 bg-slate-900 border-t border-slate-800 flex items-center justify-between text-xs">
          <div className="flex items-center gap-1.5 text-blue-300 font-medium">
            <Eye size={13} className="text-blue-400" />
            <span>Monitored: Person Presence (YOLOv8n)</span>
          </div>
          <span className="text-[10px] text-blue-300 bg-blue-950/80 px-2 py-0.5 rounded border border-blue-800/60 font-mono">
            Tracking &amp; Cooldown Active
          </span>
        </div>
      ) : (
        <div className="px-3.5 py-2.5 bg-slate-900 border-t border-slate-800 flex items-center justify-between gap-2 flex-wrap text-xs">
          <div className="flex items-center gap-1.5">
            <Crosshair size={13} className={isDrawing ? 'text-red-400 animate-pulse' : savedZone?.length >= 3 ? 'text-amber-400' : 'text-slate-500'} />
            <span className="text-slate-300 font-medium">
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
                  className="btn-secondary text-[11px] px-2.5 py-1 flex items-center gap-1 border border-slate-700 text-slate-200 hover:text-white"
                  title="Draw a custom restricted polygon area on this camera"
                >
                  <Edit3 size={11} className="text-amber-400" />
                  Draw Zone
                </button>
                {savedZone?.length >= 3 && (
                  <button
                    onClick={handleClearZone}
                    disabled={zoneSaving}
                    className="btn-secondary text-[11px] px-2 py-1 flex items-center gap-1 text-red-400 hover:text-red-300 border border-red-950/60"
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
                  className="bg-green-700 hover:bg-green-600 disabled:opacity-40 disabled:cursor-not-allowed text-white text-[11px] px-2.5 py-1 rounded font-medium flex items-center gap-1 transition shadow-sm"
                  title={checkPolygonSelfIntersection(drawingPoints) ? "Cannot save self-intersecting polygon" : "Save this restricted polygon"}
                >
                  {zoneSaving ? <Loader size={11} className="animate-spin" /> : <Check size={11} />}
                  Save Zone
                </button>
                <button
                  onClick={handleCancelDrawing}
                  disabled={zoneSaving}
                  className="bg-slate-700 hover:bg-slate-600 text-slate-200 text-[11px] px-2 py-1 rounded flex items-center gap-1 transition"
                  title="Cancel drawing without saving"
                >
                  <X size={11} />
                  Cancel Drawing
                </button>
                <button
                  onClick={handleClearZone}
                  disabled={zoneSaving || drawingPoints.length === 0}
                  className="bg-red-950/70 hover:bg-red-900/80 text-red-300 text-[11px] px-2 py-1 rounded border border-red-800/40 flex items-center gap-1 transition disabled:opacity-40"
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
        <div className="px-3.5 pb-3 pt-1 space-y-1.5 border-t border-slate-800/80 bg-slate-950/40">
          <p className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Recent AI Detections</p>
          {events.slice(0, 3).map((ev, i) => (
            <div key={i} className="flex items-center justify-between text-xs py-0.5">
              <span className="flex items-center gap-1.5 text-slate-300 font-medium truncate max-w-[200px]">
                <AlertTriangle size={11} className="text-amber-400 shrink-0" />
                {ev.label || ev.threat_type}
              </span>
              <span className={`text-[10px] px-1.5 py-0.5 rounded uppercase font-semibold border ${
                SEVERITY_STYLES[ev.severity] || 'bg-slate-700 text-slate-200'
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
function WebcamFeed({ camName, running, onActive, onError, onDetection }) {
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
      <video ref={videoRef} muted playsInline className="w-full h-full object-contain" />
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
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 overflow-hidden">
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between px-4 py-3.5 text-left hover:bg-slate-800/40 transition"
      >
        <span className="text-sm font-semibold text-slate-200 flex items-center gap-2">
          <Settings size={15} className="text-accent" />
          Android Phone Camera Integration (WebCap / IP Webcam) &amp; Hotspot Guide
        </span>
        <span className="text-slate-400 text-xs font-medium">{open ? 'Hide Guide ▲' : 'Show Guide ▼'}</span>
      </button>

      {open && (
        <div className="px-4 pb-5 text-xs text-slate-300 space-y-4 border-t border-slate-800 pt-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-1">
              <p className="font-semibold text-slate-100">Step 1: Network Connection (Local Wi-Fi or Hotspot)</p>
              <p className="text-slate-400 leading-relaxed">
                Turn on the <strong>Mobile Hotspot</strong> on one phone or connect all phones and the laptop to the same Wi-Fi router. All devices receive local IP addresses on the same subnet (e.g. <code>192.168.43.x</code> or <code>192.168.1.x</code>).
              </p>
            </div>

            <div className="space-y-1">
              <p className="font-semibold text-slate-100">Step 2: Start Camera Stream in WebCap</p>
              <p className="text-slate-400 leading-relaxed">
                Open <strong>WebCap</strong> (or <strong>IP Webcam</strong>) on each Android phone and start broadcasting. The phone will display its streaming URL (e.g. <code>http://192.168.43.123:8080</code>).
              </p>
            </div>

            <div className="space-y-1">
              <p className="font-semibold text-slate-100">Step 3: Test and Auto-Detect Stream in WatchNet</p>
              <p className="text-slate-400 leading-relaxed">
                Click ⚙️ on the corresponding camera card. Paste the URL shown on the phone. Click <strong>Test Connection</strong>. WatchNet automatically probes the phone, parses WebCap's video stream, and verifies connectivity.
              </p>
            </div>

            <div className="space-y-1">
              <p className="font-semibold text-slate-100">Step 4: Save &amp; Start Live Monitoring</p>
              <p className="text-slate-400 leading-relaxed">
                Optionally name your room/location (e.g. "Living Room", "Front Door"). Click <strong>Save Configuration</strong>, then click <strong>Start</strong> to begin real-time surveillance and AI threat detection.
              </p>
            </div>
          </div>

          <div className="rounded-lg border border-blue-800/40 bg-blue-950/20 p-3 text-blue-200">
            <p className="font-bold mb-1">Android Hotspot Tip (Client Isolation Avoidance):</p>
            <p className="text-slate-300 leading-relaxed">
              If Phone 1 provides the mobile hotspot, some Android security versions restrict the laptop from accessing Phone 1 directly while allowing access to Phones 2, 3, and 4. If this happens, use a non-camera phone (or Wi-Fi router) to host the hotspot so the laptop and all camera phones are regular Wi-Fi clients.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
