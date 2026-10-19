import { useState, useCallback, useRef, useEffect } from 'react';
import {
  Upload, Video, Loader2, CheckCircle, XCircle, Clock,
  Play, Trash2, RefreshCw, AlertCircle, FolderOpen
} from 'lucide-react';
import * as API from '../api.js';
import { useAuth, isOperator } from '../auth.jsx';

// ---- Status pill ----
const STATUS_STYLE = {
  pending:    'bg-slate-700 text-slate-300',
  processing: 'bg-yellow-700 text-yellow-100',
  done:       'bg-green-700 text-green-100',
  error:      'bg-red-700 text-red-200',
};
const STATUS_ICON = {
  pending:    <Clock size={12} />,
  processing: <Loader2 size={12} className="animate-spin" />,
  done:       <CheckCircle size={12} />,
  error:      <XCircle size={12} />,
};

function StatusPill({ status }) {
  return (
    <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium ${STATUS_STYLE[status] || STATUS_STYLE.pending}`}>
      {STATUS_ICON[status]} {status}
    </span>
  );
}

// ---- Video row ----
function VideoRow({ video, onProcess, onDelete, canOperate }) {
  const [confirming, setConfirming] = useState(false);
  const fmt = (s) => {
    if (!s) return '—';
    const m = Math.floor(s / 60), sec = Math.floor(s % 60);
    return `${m}:${String(sec).padStart(2, '0')}`;
  };
  const fmtDate = (iso) => {
    if (!iso) return '—';
    try { return new Date(iso).toLocaleString('en-IN', { hour12: true }); } catch { return iso; }
  };

  return (
    <div className="bg-slate-800 border border-slate-700 rounded-lg p-4">
      <div className="flex items-start gap-3">
        <div className="w-10 h-10 bg-slate-700 rounded-lg flex items-center justify-center flex-shrink-0">
          <Video size={18} className="text-slate-400" />
        </div>
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-white font-medium text-sm truncate max-w-xs">{video.filename}</span>
            <StatusPill status={video.status} />
            {video.test_mode && video.test_mode !== 'all' && (
              <span className="text-[11px] px-2 py-0.5 rounded font-mono font-medium border bg-indigo-900/40 border-indigo-500/50 text-indigo-300">
                🎯 {video.test_mode === 'fall_detected' ? 'Test: Fall Detection' : video.test_mode === 'zone_intrusion' ? 'Test: Zone Intrusion' : `Test: ${video.test_mode}`}
              </span>
            )}
          </div>
          <div className="text-xs text-slate-400 mt-1 flex flex-wrap gap-x-3 gap-y-0.5">
            <span>📷 {video.camera_name || 'Unknown Camera'}</span>
            {video.location && <span>📍 {video.location}</span>}
            <span>⏱ {fmt(video.duration_sec)}</span>
            {video.frame_count > 0 && <span>🎞 {video.frame_count} frames</span>}
            <span>📅 {fmtDate(video.uploaded_at)}</span>
          </div>
        </div>
        {canOperate && (
          <div className="flex items-center gap-1 flex-shrink-0">
            {(video.status === 'pending' || video.status === 'error' || video.status === 'done') && (
              <button
                onClick={() => onProcess(video.id, video.test_mode)}
                className="p-1.5 rounded hover:bg-slate-700 text-slate-400 hover:text-green-400 transition-colors"
                title="Run / Re-run processing"
              >
                <RefreshCw size={15} />
              </button>
            )}
            {confirming ? (
              <div className="flex items-center gap-1">
                <button
                  onClick={() => { onDelete(video.id); setConfirming(false); }}
                  className="text-xs bg-red-700 hover:bg-red-600 text-white px-2 py-1 rounded"
                >
                  Delete
                </button>
                <button
                  onClick={() => setConfirming(false)}
                  className="text-xs text-slate-400 hover:text-white px-2 py-1"
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                onClick={() => setConfirming(true)}
                className="p-1.5 rounded hover:bg-slate-700 text-slate-400 hover:text-red-400 transition-colors"
                title="Delete video"
              >
                <Trash2 size={15} />
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

// ---- Upload dropzone ----
function UploadZone({ onUploaded }) {
  const fileRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [cameraName, setCameraName] = useState('Main Camera');
  const [location, setLocation] = useState('');
  const [testMode, setTestMode] = useState('all');
  const [error, setError] = useState(null);
  const [success, setSuccess] = useState(null);

  const handleFile = async (file) => {
    if (!file) return;
    setError(null); setSuccess(null); setUploading(true); setProgress(0);
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('camera_name', cameraName || 'Main Camera');
      fd.append('location', location);
      fd.append('test_mode', testMode);
      fd.append('auto_process', 'true');
      const result = await API.uploadVideo(fd, setProgress);
      const modeLabel = testMode === 'fall_detected' ? 'Fall Detection' : testMode === 'zone_intrusion' ? 'Zone Intrusion' : testMode === 'fire' ? 'Fire Hazard' : 'All Detectors';
      setSuccess(`✓ Video uploaded (ID ${result.video_id}) with [${modeLabel}] test mode. Analysis running.`);
      onUploaded?.();
    } catch (err) {
      setError(err?.response?.data?.detail || err.message || 'Upload failed.');
    } finally {
      setUploading(false);
      setProgress(0);
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  const onDrop = (e) => {
    e.preventDefault(); setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  };

  return (
    <div className="bg-surface border border-slate-700 rounded-xl p-5">
      <h3 className="text-white font-semibold mb-4 flex items-center gap-2">
        <Upload size={16} className="text-accent" />
        Upload Video for Analysis
      </h3>

      {/* Camera metadata & Test Mode */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mb-4">
        <div>
          <label className="block text-xs text-slate-400 mb-1">Camera Name</label>
          <input
            value={cameraName}
            onChange={e => setCameraName(e.target.value)}
            className="w-full bg-slate-800 border border-slate-600 text-white text-sm rounded-lg px-3 py-2 focus:outline-none focus:border-accent"
            placeholder="e.g. Gate Camera"
          />
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1">Location (optional)</label>
          <input
            value={location}
            onChange={e => setLocation(e.target.value)}
            className="w-full bg-slate-800 border border-slate-600 text-white text-sm rounded-lg px-3 py-2 focus:outline-none focus:border-accent"
            placeholder="e.g. Main Entrance"
          />
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1 font-medium text-accent">Evaluation / Test Mode</label>
          <select
            value={testMode}
            onChange={e => setTestMode(e.target.value)}
            className="w-full bg-slate-800 border border-accent/60 text-white text-sm rounded-lg px-3 py-2 focus:outline-none focus:border-accent font-medium"
          >
            <option value="all">🌐 All Detectors (Standard Pipeline)</option>
            <option value="fall_detected">🤸 Person Fall Detection (YOLOv8-Pose)</option>
            <option value="zone_intrusion">🛡️ Restricted Zone Intrusion (Polygon Geofence)</option>
            <option value="fire">🔥 Fire Detection (Flame Classifier)</option>
          </select>
        </div>
      </div>

      {/* Dropzone */}
      <div
        onDragOver={e => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => !uploading && fileRef.current?.click()}
        className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-colors ${
          dragging
            ? 'border-accent bg-accent/10'
            : 'border-slate-600 hover:border-slate-500 hover:bg-slate-800/50'
        } ${uploading ? 'cursor-not-allowed opacity-60' : ''}`}
      >
        <input
          ref={fileRef}
          type="file"
          accept="video/*,.mp4,.avi,.mov,.mkv,.webm"
          className="hidden"
          onChange={e => handleFile(e.target.files[0])}
        />
        {uploading ? (
          <div className="space-y-3">
            <Loader2 size={28} className="text-accent mx-auto animate-spin" />
            <p className="text-slate-300 text-sm">Uploading… {progress}%</p>
            <div className="w-full bg-slate-700 rounded-full h-2 max-w-xs mx-auto">
              <div
                className="bg-accent h-2 rounded-full transition-all duration-300"
                style={{ width: `${progress}%` }}
              />
            </div>
          </div>
        ) : (
          <div className="space-y-2">
            <FolderOpen size={28} className="text-slate-500 mx-auto" />
            <p className="text-slate-300 text-sm font-medium">Drop video here or click to browse</p>
            <p className="text-slate-500 text-xs">MP4, AVI, MOV, MKV, WebM — up to 500 MB</p>
          </div>
        )}
      </div>

      {error && (
        <div className="mt-3 bg-red-900/30 border border-red-700 text-red-300 rounded-lg px-4 py-2.5 text-sm flex items-start gap-2">
          <AlertCircle size={15} className="flex-shrink-0 mt-0.5" /> {error}
        </div>
      )}
      {success && (
        <div className="mt-3 bg-green-900/30 border border-green-700 text-green-300 rounded-lg px-4 py-2.5 text-sm">
          {success}
        </div>
      )}
    </div>
  );
}

// ---- Main VideoManager ----
export default function VideoManager() {
  const { user } = useAuth();
  const canOperate = isOperator(user);
  const [videos, setVideos] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    setLoading(true); setError(null);
    try {
      const data = await API.listVideos();
      setVideos(data);
    } catch (err) {
      setError(err?.response?.data?.detail || 'Failed to load videos.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  // Auto-refresh every 5s when any video is processing
  useEffect(() => {
    const anyProcessing = videos.some(v => v.status === 'processing');
    if (!anyProcessing) return;
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, [videos, load]);

  const handleProcess = async (id, testMode) => {
    try {
      await API.processVideo(id, testMode);
      load();
    } catch (err) {
      alert(err?.response?.data?.detail || 'Failed to start processing.');
    }
  };

  const handleDelete = async (id) => {
    try {
      await API.deleteVideo(id);
      setVideos(vs => vs.filter(v => v.id !== id));
    } catch (err) {
      alert(err?.response?.data?.detail || 'Failed to delete video.');
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-white">Video Management</h2>
          <p className="text-slate-400 text-sm mt-1">Upload and manage surveillance footage</p>
        </div>
        <button
          onClick={load}
          disabled={loading}
          className="flex items-center gap-2 text-sm text-slate-400 hover:text-white border border-slate-700 rounded-lg px-3 py-2"
        >
          <RefreshCw size={14} className={loading ? 'animate-spin' : ''} /> Refresh
        </button>
      </div>

      {canOperate && <UploadZone onUploaded={load} />}

      {/* Video list */}
      <div className="bg-surface border border-slate-700 rounded-xl p-5">
        <h3 className="text-white font-semibold mb-4 flex items-center gap-2">
          <Video size={16} className="text-accent" />
          Videos ({videos.length})
        </h3>

        {loading ? (
          <div className="text-center py-10">
            <Loader2 size={24} className="text-accent animate-spin mx-auto mb-2" />
            <p className="text-slate-400 text-sm">Loading videos…</p>
          </div>
        ) : error ? (
          <div className="text-red-400 text-sm text-center py-8">{error}</div>
        ) : videos.length === 0 ? (
          <div className="text-center py-10">
            <Video size={28} className="text-slate-600 mx-auto mb-2" />
            <p className="text-slate-400 text-sm">No videos uploaded yet.</p>
            {canOperate && (
              <p className="text-slate-500 text-xs mt-1">Use the upload zone above to add footage.</p>
            )}
          </div>
        ) : (
          <div className="space-y-3">
            {videos.map(v => (
              <VideoRow
                key={v.id}
                video={v}
                onProcess={handleProcess}
                onDelete={handleDelete}
                canOperate={canOperate}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
