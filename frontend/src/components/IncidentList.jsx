import { useState, useEffect, useCallback } from 'react';
import {
  AlertTriangle, CheckCircle, Filter, RefreshCw,
  ChevronLeft, ChevronRight, X, Loader2, Image as ImgIcon,
  ZoomIn, Video, Download, Layers
} from 'lucide-react';
import * as API from '../api.js';
import { ThreatBadge, SeverityBadge } from './Dashboard.jsx';
import { useAuth, isOperator } from '../auth.jsx';

const OPERATIONAL_THREAT_OPTIONS = [
  { value: '', label: 'All Supported Threats' },
  { value: 'person_detected', label: 'Person Presence (Camera 1 Only)' },
  { value: 'zone_intrusion', label: 'Restricted Zone Intrusion (Cameras 2–5)' },
  { value: 'fall_detected', label: 'Person Fall Detected (Cameras 2–5)' },
  { value: 'fire', label: 'Active Fire Hazard (Cameras 2–5)' },
];

const ARCHIVED_THREAT_OPTIONS = [
  { value: '', label: 'All Threats (Historical & Legacy)' },
  { value: 'person_detected', label: 'Person Presence' },
  { value: 'zone_intrusion', label: 'Zone Intrusion' },
  { value: 'fall_detected', label: 'Fall Detected' },
  { value: 'fire', label: 'Fire Hazard' },
  { value: 'smoke', label: 'Smoke Plume (Legacy / Discontinued)' },
  { value: 'firearm', label: 'Firearm (Legacy Disabled)' },
  { value: 'weapon', label: 'Edged Weapon (Legacy Disabled)' },
  { value: 'violence', label: 'Physical Fight (Legacy Disabled)' },
  { value: 'loitering', label: 'Loitering (Legacy Disabled)' },
  { value: 'crowd_gathering', label: 'Crowd Gathering (Legacy Disabled)' },
];
const SEVERITIES = ['', 'critical', 'high', 'medium', 'low'];

function formatTime(sec) {
  if (sec == null) return '—';
  const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}
function formatDate(iso) {
  if (!iso) return '—';
  try { return new Date(iso).toLocaleString('en-IN', { hour12: true }); } catch { return iso; }
}

function EvidenceMissingNotice({ title = 'Evidence file no longer available' }) {
  return (
    <div className="py-14 px-6 text-center text-slate-300 space-y-2">
      <ImgIcon size={30} className="text-slate-500 mx-auto" aria-hidden="true" />
      <p className="text-sm font-semibold text-white">{title}</p>
      <p className="text-xs text-slate-400 max-w-sm mx-auto">
        The media file was removed from active storage, while this incident record and its detection metadata remain preserved in the database.
      </p>
    </div>
  );
}

// ---- Evidence modal with Frame & Video Evidence ----
function EvidenceModal({ incident, onClose, onAcknowledged }) {
  const [acked, setAcked] = useState(incident?.acknowledged === 1);
  const [notes, setNotes] = useState(incident?.notes || '');
  const [saving, setSaving] = useState(false);
  const hasVideo = Boolean(incident?.video_path && incident?.video_status !== 'failed' && incident?.video_exists !== false);
  const [activeTab, setActiveTab] = useState(hasVideo ? 'video' : 'annotated');
  const [videoError, setVideoError] = useState(false);
  const [annotatedError, setAnnotatedError] = useState(false);
  const [rawError, setRawError] = useState(false);
  const { user } = useAuth();
  const canOp = isOperator(user);

  const save = async () => {
    setSaving(true);
    try {
      await API.acknowledgeIncident(incident.id, notes);
      setAcked(true);
      onAcknowledged?.();
    } catch (err) {
      alert(err?.response?.data?.detail || 'Failed to acknowledge.');
    } finally {
      setSaving(false);
    }
  };

  if (!incident) return null;

  const isRecording = incident.video_status === 'recording';
  const hasRaw = Boolean(incident.raw_evidence_path) && incident.raw_evidence_exists !== false && !rawError;
  const hasAnnotated = Boolean(incident.evidence_path) && incident.evidence_exists !== false && !annotatedError;
  const canDownloadFrame = activeTab === 'raw' ? hasRaw : hasAnnotated;

  let zoneCoordsSummary = null;
  if (incident.zone_info) {
    try {
      const parsedZone = JSON.parse(incident.zone_info);
      if (Array.isArray(parsedZone)) {
        zoneCoordsSummary = `${parsedZone.length} polygon points configured`;
      }
    } catch {
      zoneCoordsSummary = incident.zone_info;
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/50 backdrop-blur-xs" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="evidence-modal-title"
        className="bg-white border border-slate-200 rounded-2xl max-w-3xl w-full shadow-2xl max-h-[92vh] overflow-y-auto"
        onClick={e => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between p-5 border-b border-slate-200">
          <div className="flex items-center gap-2 flex-wrap">
            <AlertTriangle size={18} className="text-red-600" aria-hidden="true" />
            <h3 id="evidence-modal-title" className="text-slate-900 font-semibold text-base">
              Incident #{incident.id}
            </h3>
            <ThreatBadge type={incident.threat_type} />
            <SeverityBadge sev={incident.severity} />
            {hasVideo ? (
              <span className="inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-50 text-emerald-800 border border-emerald-200">
                <Video size={11} className="text-emerald-700" aria-hidden="true" />
                Video Evidence Ready ({incident.video_duration_sec ? `${incident.video_duration_sec}s` : 'Clip'})
              </span>
            ) : isRecording ? (
              <span className="inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200">
                <Loader2 size={11} className="animate-spin text-amber-700" aria-hidden="true" />
                Buffering Video Evidence…
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-700 border border-slate-200">
                <ImgIcon size={11} aria-hidden="true" />
                Frame Evidence
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close evidence dialog"
            className="text-slate-500 hover:text-slate-900 hover:bg-slate-100 p-1.5 rounded-lg transition-colors"
          >
            <X size={20} aria-hidden="true" />
          </button>
        </div>

        {/* Media Viewport & Mode Tabs */}
        <div className="p-5">
          {/* Media Mode Tabs */}
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3 border-b border-slate-200 pb-3">
            <div className="flex items-center gap-1 bg-slate-100 p-1 rounded-lg border border-slate-200">
              <button
                type="button"
                onClick={() => { setActiveTab('annotated'); setVideoError(false); }}
                className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5 transition-all ${
                  activeTab === 'annotated' ? 'bg-white text-slate-900 shadow-xs border border-slate-200' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Layers size={13} aria-hidden="true" />
                Annotated Frame
              </button>

              <button
                type="button"
                onClick={() => { setActiveTab('raw'); setVideoError(false); }}
                className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5 transition-all ${
                  activeTab === 'raw' ? 'bg-white text-slate-900 shadow-xs border border-slate-200' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <ImgIcon size={13} aria-hidden="true" />
                Raw Original Frame
              </button>

              <button
                type="button"
                onClick={() => { setActiveTab('video'); setVideoError(false); }}
                className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5 transition-all ${
                  activeTab === 'video' ? 'bg-white text-slate-900 shadow-xs border border-slate-200' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Video size={13} aria-hidden="true" />
                Video Evidence Clip
                {hasVideo && <span className="w-1.5 h-1.5 rounded-full bg-emerald-600" />}
              </button>
            </div>

            {/* Direct Media Actions */}
            <div className="flex items-center gap-2">
              {canDownloadFrame && (
                <a
                  href={API.downloadEvidenceUrl(incident.id, activeTab === 'raw')}
                  target="_blank"
                  rel="noreferrer"
                  download
                  className="btn-secondary text-xs flex items-center gap-1.5 px-3 py-1.5"
                  title="Download displayed evidence frame"
                >
                  <Download size={13} aria-hidden="true" />
                  Download Frame
                </a>
              )}
              {hasVideo && (
                <a
                  href={API.downloadVideoUrl(incident.id)}
                  target="_blank"
                  rel="noreferrer"
                  download
                  className="bg-emerald-50 hover:bg-emerald-100 border border-emerald-200 text-emerald-800 text-xs font-medium flex items-center gap-1.5 px-3 py-1.5 rounded-lg transition-colors"
                  title="Download full incident video recording"
                >
                  <Video size={13} aria-hidden="true" />
                  Download Video
                </a>
              )}
            </div>
          </div>

          {/* Active Media Container (dark canvas strictly for video/evidence contrast) */}
          <div className="mb-5 bg-slate-950 rounded-xl overflow-hidden border border-slate-200 flex items-center justify-center min-h-[260px] max-h-[460px]">
            {activeTab === 'video' ? (
              hasVideo && !videoError ? (
                <div className="w-full flex flex-col items-center">
                  <video
                    key={incident.video_path}
                    controls
                    autoPlay
                    playsInline
                    className="w-full max-h-[420px] object-contain"
                    onError={() => setVideoError(true)}
                  >
                    <source src={API.videoUrl(incident.video_path, incident.id)} type={incident.video_path?.endsWith('.webm') ? 'video/webm' : 'video/mp4'} />
                    <source src={API.videoUrl(incident.video_path)} type={incident.video_path?.endsWith('.webm') ? 'video/webm' : 'video/mp4'} />
                    Your browser does not support HTML5 video playback.
                  </video>
                  <div className="w-full bg-slate-900 px-4 py-1.5 flex items-center justify-between text-[11px] text-slate-300 border-t border-slate-800">
                    <span>Clip: {incident.video_path.split('/').pop()}</span>
                    <span>Duration: {incident.video_duration_sec ? `${incident.video_duration_sec}s` : 'Full incident'} (Pre + Post Event)</span>
                  </div>
                </div>
              ) : isRecording ? (
                <div className="py-16 text-center text-slate-300 space-y-2">
                  <Loader2 size={26} className="animate-spin text-blue-400 mx-auto" />
                  <p className="text-sm font-medium text-white">Recording incident video clip…</p>
                  <p className="text-xs text-slate-400">Buffering pre-event frames and writing post-event footage in background.</p>
                </div>
              ) : (
                <EvidenceMissingNotice
                  title={
                    incident.video_path && incident.video_exists === false
                      ? 'Evidence file no longer available'
                      : 'Video Evidence Not Available'
                  }
                />
              )
            ) : activeTab === 'raw' ? (
              hasRaw ? (
                <img
                  src={API.evidenceUrl(incident.raw_evidence_path)}
                  alt="Raw Original Frame"
                  className="w-full max-h-[440px] object-contain"
                  onError={() => setRawError(true)}
                />
              ) : (
                <EvidenceMissingNotice />
              )
            ) : (
              hasAnnotated ? (
                <img
                  src={API.evidenceUrl(incident.evidence_path)}
                  alt="Annotated Evidence"
                  className="w-full max-h-[440px] object-contain"
                  onError={() => setAnnotatedError(true)}
                />
              ) : (
                <EvidenceMissingNotice />
              )
            )}
          </div>

          {/* Details Grid */}
          <div className="grid grid-cols-2 md:grid-cols-3 gap-3 text-sm mb-5">
            {[
              ['Source', incident.source === 'live' ? 'Live Camera Stream' : 'Recorded Feed'],
              ['Camera / Feed', incident.video_filename ? `${incident.camera_name} (${incident.video_filename})` : incident.camera_name],
              ['Timestamp', formatTime(incident.timestamp_sec)],
              ['Confidence', `${(incident.confidence * 100).toFixed(1)}%`],
              ['Frame Number', `#${incident.frame_number}`],
              ['Detected At', formatDate(incident.created_at)],
              ['Video Status', incident.video_status === 'ready' ? `Ready (${incident.video_duration_sec}s)` : (incident.video_status === 'recording' ? 'Recording…' : 'None')],
              ['Restricted Zone', zoneCoordsSummary || 'None / Not Applicable'],
              ['Details', incident.notes || 'Automated Threat Detection'],
            ].map(([label, val]) => (
              <div key={label} className="bg-slate-50 rounded-lg p-3 border border-slate-200">
                <div className="text-xs text-slate-500">{label}</div>
                <div className="text-slate-900 font-medium mt-0.5 truncate text-xs sm:text-sm" title={String(val)}>{val || '—'}</div>
              </div>
            ))}
          </div>

          {/* Acknowledge Action */}
          {canOp && !acked && (
            <div className="border border-slate-200 rounded-xl p-4 bg-slate-50">
              <label htmlFor="ack-notes-input" className="block text-sm text-slate-800 mb-2 font-medium">
                Add resolution notes and acknowledge this incident:
              </label>
              <textarea
                id="ack-notes-input"
                value={notes}
                onChange={e => setNotes(e.target.value)}
                rows={2}
                placeholder="Incident resolution / observation notes…"
                className="w-full bg-white border border-slate-300 text-slate-900 text-sm rounded-lg px-3 py-2 focus:outline-none focus:border-blue-600 mb-3 resize-y"
              />
              <button
                type="button"
                onClick={save}
                disabled={saving}
                className="flex items-center gap-2 bg-emerald-600 hover:bg-emerald-700 text-white text-sm px-4 py-2 rounded-lg transition-colors disabled:opacity-60 font-medium shadow-xs"
              >
                {saving ? <Loader2 size={14} className="animate-spin" aria-hidden="true" /> : <CheckCircle size={14} aria-hidden="true" />}
                Acknowledge Incident
              </button>
            </div>
          )}
          {acked && (
            <div className="flex items-center gap-2 text-emerald-800 text-sm bg-emerald-50 border border-emerald-200 px-3.5 py-2.5 rounded-lg font-medium">
              <CheckCircle size={16} className="text-emerald-700" aria-hidden="true" />
              Acknowledged by Operator
              {incident.notes && <span className="text-slate-700 font-normal ml-2">— {incident.notes}</span>}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// ---- Incident Table Row ----
function IncidentRow({ inc, onOpen }) {
  const isLive = inc.source === 'live';
  const hasVideo = Boolean(inc.video_path && inc.video_status !== 'failed' && inc.video_exists !== false);
  const hasFrame = Boolean(inc.evidence_path && inc.evidence_exists !== false);
  const hasThumb = Boolean(inc.thumbnail_path && inc.thumbnail_exists !== false);

  return (
    <tr
      className="border-b border-slate-100 hover:bg-slate-50 cursor-pointer transition-colors"
      onClick={() => onOpen(inc)}
    >
      <td className="px-4 py-3">
        <div className="flex items-center gap-2">
          {inc.acknowledged ? (
            <CheckCircle size={14} className="text-emerald-600 flex-shrink-0" title="Acknowledged" />
          ) : (
            <span className="w-2 h-2 bg-red-600 rounded-full flex-shrink-0" title="Pending Review" />
          )}
          <span className="text-slate-800 text-sm font-mono font-medium">#{inc.id}</span>
        </div>
      </td>
      <td className="px-4 py-3">
        <ThreatBadge type={inc.threat_type} />
      </td>
      <td className="px-4 py-3">
        <SeverityBadge sev={inc.severity} />
      </td>
      <td className="px-4 py-3">
        <span className={`inline-flex items-center text-[11px] px-2 py-0.5 rounded font-mono font-semibold ${isLive ? 'bg-red-50 text-red-700 border border-red-200' : 'bg-slate-100 text-slate-700 border border-slate-200'}`}>
          {isLive ? 'LIVE' : 'ARCHIVE'}
        </span>
      </td>
      <td className="px-4 py-3 text-slate-800 text-sm max-w-xs truncate" title={inc.video_filename || inc.camera_name}>
        {inc.video_filename ? (
          <div>
            <div className="font-medium text-slate-900 truncate">{inc.video_filename}</div>
            <div className="text-[11px] text-slate-500">{inc.camera_name}</div>
          </div>
        ) : (
          inc.camera_name || '—'
        )}
      </td>
      <td className="px-4 py-3 text-slate-600 text-sm tabular-nums">{formatTime(inc.timestamp_sec)}</td>
      <td className="px-4 py-3 text-slate-700 text-sm font-medium tabular-nums">{(inc.confidence * 100).toFixed(0)}%</td>
      <td className="px-4 py-3 text-slate-500 text-xs tabular-nums">{formatDate(inc.created_at)}</td>
      <td className="px-4 py-3">
        {hasVideo ? (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-50 text-emerald-800 border border-emerald-200" title={`Video recording (${inc.video_duration_sec}s) + Frame Evidence`}>
            <Video size={11} className="text-emerald-700 shrink-0" aria-hidden="true" />
            Video + Frame
          </span>
        ) : hasFrame ? (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-slate-100 text-slate-700 border border-slate-200" title="Image evidence frame only">
            <ImgIcon size={11} className="text-slate-500 shrink-0" aria-hidden="true" />
            Frame Only
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-slate-100 text-slate-500 border border-slate-200" title="Evidence file no longer available">
            Removed
          </span>
        )}
      </td>
      <td className="px-4 py-3">
        {hasThumb ? (
          <img
            src={API.thumbnailUrl(inc.thumbnail_path)}
            alt={`Evidence thumbnail #${inc.id}`}
            className="w-12 h-8 object-cover rounded border border-slate-200"
            onError={e => { e.target.style.display = 'none'; }}
          />
        ) : (
          <span className="text-[11px] text-slate-400">No file</span>
        )}
      </td>
      <td className="px-4 py-3 text-right">
        <button
          type="button"
          className="text-slate-500 hover:text-blue-600 p-1 rounded"
          aria-label={`View incident #${inc.id} details`}
          title="View details, frame and video evidence"
        >
          <ZoomIn size={15} aria-hidden="true" />
        </button>
      </td>
    </tr>
  );
}

// ---- Main IncidentList ----
export default function IncidentList() {
  const [scope, setScope] = useState('operational');
  const [incidents, setIncidents] = useState([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState(null);
  const [filters, setFilters] = useState({
    threat_type: '', severity: '', source: '', acknowledged: '',
  });
  const [page, setPage] = useState(0);
  const PAGE_SIZE = 20;

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const params = {
        scope,
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
      };
      if (filters.threat_type) params.threat_type = filters.threat_type;
      if (filters.severity)    params.severity    = filters.severity;
      if (filters.source)      params.source      = filters.source;
      if (filters.acknowledged !== '') params.acknowledged = filters.acknowledged === 'true';
      const data = await API.listIncidents(params);
      setIncidents(data.items || []);
      setTotal(data.total || 0);
    } catch (err) {
      console.error('Failed to load incidents', err);
    } finally {
      setLoading(false);
    }
  }, [scope, filters, page]);

  useEffect(() => { load(); }, [load]);

  const totalPages = Math.ceil(total / PAGE_SIZE);
  const threatOptions = scope === 'operational' ? OPERATIONAL_THREAT_OPTIONS : ARCHIVED_THREAT_OPTIONS;

  return (
    <div className="space-y-5">
      {/* Header with Scope Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Incident History &amp; Evidence Log</h1>
          <p className="text-slate-600 text-sm mt-1">
            {scope === 'operational'
              ? `${total} operational incidents recorded from live CCTV surveillance`
              : `${total} archived / legacy records preserved in SQLite database`}
          </p>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          {/* Scope Segmented Control */}
          <div className="bg-slate-100 border border-slate-200 rounded-lg p-1 flex items-center gap-1 text-xs">
            <button
              type="button"
              onClick={() => { setScope('operational'); setFilters(f => ({ ...f, threat_type: '' })); setPage(0); }}
              className={`px-3 py-1.5 rounded-md font-medium transition-all ${
                scope === 'operational'
                  ? 'bg-white text-blue-700 shadow-xs border border-slate-200'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Operational Incidents
            </button>
            <button
              type="button"
              onClick={() => { setScope('archived'); setFilters(f => ({ ...f, threat_type: '' })); setPage(0); }}
              className={`px-3 py-1.5 rounded-md font-medium transition-all ${
                scope === 'archived'
                  ? 'bg-white text-slate-900 shadow-xs border border-slate-200'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Archived / Legacy (Audit)
            </button>
          </div>

          <button
            type="button"
            onClick={load}
            disabled={loading}
            className="btn-secondary flex items-center gap-1.5 text-sm px-3 py-1.5"
          >
            <RefreshCw size={14} className={loading ? 'animate-spin' : ''} aria-hidden="true" />
            Refresh
          </button>
        </div>
      </div>

      {/* Filters */}
      <div className="bg-slate-50 border border-slate-200 rounded-xl px-4 py-3 flex items-center gap-3 flex-wrap">
        <Filter size={14} className="text-slate-500" aria-hidden="true" />
        <select
          aria-label="Filter by threat category"
          value={filters.threat_type}
          onChange={e => { setFilters(f => ({ ...f, threat_type: e.target.value })); setPage(0); }}
          className="bg-white border border-slate-300 text-slate-800 text-sm rounded-lg px-3 py-1.5 focus:outline-none focus:border-blue-600"
        >
          {threatOptions.map(opt => (
            <option key={opt.value} value={opt.value}>{opt.label}</option>
          ))}
        </select>
        <select
          aria-label="Filter by severity"
          value={filters.severity}
          onChange={e => { setFilters(f => ({ ...f, severity: e.target.value })); setPage(0); }}
          className="bg-white border border-slate-300 text-slate-800 text-sm rounded-lg px-3 py-1.5 focus:outline-none focus:border-blue-600"
        >
          {SEVERITIES.map(s => (
            <option key={s} value={s}>{s ? s.charAt(0).toUpperCase() + s.slice(1) : 'All Severities'}</option>
          ))}
        </select>
        <select
          aria-label="Filter by source"
          value={filters.source}
          onChange={e => { setFilters(f => ({ ...f, source: e.target.value })); setPage(0); }}
          className="bg-white border border-slate-300 text-slate-800 text-sm rounded-lg px-3 py-1.5 focus:outline-none focus:border-blue-600"
        >
          <option value="">All Sources</option>
          <option value="live">Live Stream</option>
          <option value="upload">Archived Upload</option>
        </select>
        <select
          aria-label="Filter by review status"
          value={filters.acknowledged}
          onChange={e => { setFilters(f => ({ ...f, acknowledged: e.target.value })); setPage(0); }}
          className="bg-white border border-slate-300 text-slate-800 text-sm rounded-lg px-3 py-1.5 focus:outline-none focus:border-blue-600"
        >
          <option value="">All Status</option>
          <option value="false">Unacknowledged</option>
          <option value="true">Acknowledged</option>
        </select>
        {(filters.threat_type || filters.severity || filters.source || filters.acknowledged) && (
          <button
            type="button"
            onClick={() => { setFilters({ threat_type: '', severity: '', source: '', acknowledged: '' }); setPage(0); }}
            className="text-xs text-slate-600 hover:text-slate-900 flex items-center gap-1 font-medium"
          >
            <X size={12} aria-hidden="true" /> Clear
          </button>
        )}
      </div>

      {/* Table */}
      <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
        <div tabIndex={0} role="region" aria-label="Incidents table" className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead className="bg-slate-50 border-b border-slate-200">
              <tr className="text-left text-xs font-semibold text-slate-600">
                {['ID', 'Threat', 'Severity', 'Source', 'Camera / Feed', 'Time', 'Conf.', 'Detected At', 'Evidence', 'Thumb', ''].map(h => (
                  <th key={h || 'action'} scope="col" className="px-4 py-3">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {loading ? (
                <tr><td colSpan={11} className="text-center py-12">
                  <Loader2 size={22} className="text-blue-600 animate-spin mx-auto mb-2" />
                  <p className="text-slate-600 text-sm">Loading incidents…</p>
                </td></tr>
              ) : incidents.length === 0 ? (
                <tr><td colSpan={11} className="text-center py-14">
                  <CheckCircle size={28} className="text-emerald-600 mx-auto mb-2" />
                  <p className="text-slate-800 font-medium text-sm">No incidents found.</p>
                  <p className="text-slate-500 text-xs mt-1">
                    {Object.values(filters).some(Boolean)
                      ? 'Try clearing the filters.'
                      : 'Start live monitoring cameras to detect and record threats.'}
                  </p>
                </td></tr>
              ) : (
                incidents.map(inc => (
                  <IncidentRow key={inc.id} inc={inc} onOpen={setSelected} />
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        {totalPages > 1 && (
          <div className="flex items-center justify-between px-4 py-3 bg-slate-50 border-t border-slate-200">
            <span className="text-xs text-slate-600 tabular-nums">
              Page {page + 1} of {totalPages} &nbsp;·&nbsp; {total} incidents
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setPage(p => Math.max(0, p - 1))}
                disabled={page === 0}
                aria-label="Previous page"
                className="btn-secondary p-1.5 disabled:opacity-40"
              >
                <ChevronLeft size={15} aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => setPage(p => Math.min(totalPages - 1, p + 1))}
                disabled={page >= totalPages - 1}
                aria-label="Next page"
                className="btn-secondary p-1.5 disabled:opacity-40"
              >
                <ChevronRight size={15} aria-hidden="true" />
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Evidence modal */}
      {selected && (
        <EvidenceModal
          incident={selected}
          onClose={() => setSelected(null)}
          onAcknowledged={load}
        />
      )}
    </div>
  );
}
