import { useState, useEffect, useCallback, useRef } from 'react';
import {
  AlertTriangle, CheckCircle, Eye, Filter, RefreshCw,
  ChevronLeft, ChevronRight, X, Loader2, Image as ImgIcon,
  ZoomIn, Video, Download, Layers, Play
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
const SEVERITIES   = ['', 'critical', 'high', 'medium', 'low'];

function formatTime(sec) {
  if (sec == null) return '—';
  const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}
function formatDate(iso) {
  if (!iso) return '—';
  try { return new Date(iso).toLocaleString('en-IN', { hour12: true }); } catch { return iso; }
}

// ---- Evidence modal with Frame & Video Evidence ----
function EvidenceModal({ incident, onClose }) {
  const [acked, setAcked] = useState(incident?.acknowledged === 1);
  const [notes, setNotes] = useState(incident?.notes || '');
  const [saving, setSaving] = useState(false);
  const [activeTab, setActiveTab] = useState(incident?.video_path ? 'video' : 'annotated');
  const [videoError, setVideoError] = useState(false);
  const { user } = useAuth();
  const canOp = isOperator(user);

  const save = async () => {
    setSaving(true);
    try {
      await API.acknowledgeIncident(incident.id, notes);
      setAcked(true);
    } catch (err) {
      alert(err?.response?.data?.detail || 'Failed to acknowledge.');
    } finally {
      setSaving(false);
    }
  };

  if (!incident) return null;

  const hasVideo = Boolean(incident.video_path && incident.video_status !== 'failed');
  const isRecording = incident.video_status === 'recording';
  const hasRaw = Boolean(incident.raw_evidence_path);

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
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-sm" onClick={onClose}>
      <div
        className="bg-surface border border-slate-700 rounded-2xl max-w-3xl w-full shadow-2xl max-h-[92vh] overflow-y-auto"
        onClick={e => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between p-5 border-b border-slate-700">
          <div className="flex items-center gap-2 flex-wrap">
            <AlertTriangle size={18} className="text-red-400" />
            <h3 className="text-white font-semibold text-base">Incident #{incident.id}</h3>
            <ThreatBadge type={incident.threat_type} />
            <SeverityBadge sev={incident.severity} />
            {hasVideo ? (
              <span className="inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-950/80 text-emerald-300 border border-emerald-700/60">
                <Video size={11} className="text-emerald-400" />
                Video Evidence Ready ({incident.video_duration_sec ? `${incident.video_duration_sec}s` : 'Clip'})
              </span>
            ) : isRecording ? (
              <span className="inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded bg-amber-950/80 text-amber-300 border border-amber-700/60 animate-pulse">
                <Loader2 size={11} className="animate-spin text-amber-400" />
                Buffering Video Evidence…
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700">
                <ImgIcon size={11} />
                Frame Evidence
              </span>
            )}
          </div>
          <button onClick={onClose} className="text-slate-400 hover:text-white transition-colors">
            <X size={20} />
          </button>
        </div>

        {/* Media Viewport & Mode Tabs */}
        <div className="p-5">
          {/* Media Mode Tabs */}
          <div className="flex items-center justify-between mb-3 border-b border-slate-800 pb-2.5">
            <div className="flex items-center gap-1.5 bg-slate-900/80 p-1 rounded-lg border border-slate-800">
              <button
                onClick={() => { setActiveTab('annotated'); setVideoError(false); }}
                className={`px-3 py-1 rounded-md text-xs font-medium flex items-center gap-1.5 transition-all ${
                  activeTab === 'annotated' ? 'bg-accent text-white shadow' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Layers size={13} />
                Annotated Frame
              </button>

              <button
                onClick={() => { setActiveTab('raw'); setVideoError(false); }}
                className={`px-3 py-1 rounded-md text-xs font-medium flex items-center gap-1.5 transition-all ${
                  activeTab === 'raw' ? 'bg-accent text-white shadow' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <ImgIcon size={13} />
                Raw Original Frame
              </button>

              <button
                onClick={() => { setActiveTab('video'); setVideoError(false); }}
                className={`px-3 py-1 rounded-md text-xs font-medium flex items-center gap-1.5 transition-all ${
                  activeTab === 'video' ? 'bg-accent text-white shadow' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Video size={13} />
                Video Evidence Clip
                {hasVideo && <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />}
              </button>
            </div>

            {/* Direct Media Actions */}
            <div className="flex items-center gap-2">
              <a
                href={API.downloadEvidenceUrl(incident.id, activeTab === 'raw')}
                target="_blank"
                rel="noreferrer"
                download
                className="btn-secondary text-xs flex items-center gap-1.5 px-2.5 py-1 rounded-lg border border-slate-700 text-slate-300 hover:text-white"
                title="Download displayed evidence frame"
              >
                <Download size={13} />
                Download Frame
              </a>
              {hasVideo && (
                <a
                  href={API.downloadVideoUrl(incident.id)}
                  target="_blank"
                  rel="noreferrer"
                  download
                  className="bg-emerald-900/60 hover:bg-emerald-800/80 border border-emerald-700/60 text-emerald-200 text-xs flex items-center gap-1.5 px-2.5 py-1 rounded-lg transition-colors"
                  title="Download full incident video recording"
                >
                  <Video size={13} />
                  Download Video
                </a>
              )}
            </div>
          </div>

          {/* Active Media Container */}
          <div className="mb-5 bg-black/90 rounded-xl overflow-hidden border border-slate-700 flex items-center justify-center min-h-[260px] max-h-[460px]">
            {activeTab === 'video' ? (
              hasVideo && !videoError ? (
                <div className="w-full flex flex-col items-center">
                  <video
                    key={incident.video_path}
                    controls
                    autoPlay
                    playsInline
                    className="w-full max-h-[440px] object-contain rounded-lg"
                    onError={() => setVideoError(true)}
                  >
                    <source src={API.videoUrl(incident.video_path, incident.id)} type={incident.video_path?.endsWith('.webm') ? 'video/webm' : 'video/mp4'} />
                    <source src={API.videoUrl(incident.video_path)} type={incident.video_path?.endsWith('.webm') ? 'video/webm' : 'video/mp4'} />
                    Your browser does not support HTML5 video playback.
                  </video>
                  <div className="w-full bg-slate-900 px-4 py-1.5 flex items-center justify-between text-[11px] text-slate-400 border-t border-slate-800">
                    <span>Clip: {incident.video_path.split('/').pop()}</span>
                    <span>Duration: {incident.video_duration_sec ? `${incident.video_duration_sec}s` : 'Full incident'} (Pre + Post Event)</span>
                  </div>
                </div>
              ) : isRecording ? (
                <div className="py-16 text-center text-slate-400 space-y-2">
                  <Loader2 size={26} className="animate-spin text-accent mx-auto" />
                  <p className="text-sm font-medium text-slate-200">Recording incident video clip…</p>
                  <p className="text-xs text-slate-500">Buffering pre-event frames and writing post-event footage in background.</p>
                </div>
              ) : (
                <div className="py-16 text-center text-slate-400 space-y-1">
                  <Video size={28} className="text-slate-600 mx-auto mb-1" />
                  <p className="text-sm font-medium text-slate-300">Video Evidence Not Available</p>
                  <p className="text-xs text-slate-500">
                    {incident.video_status === 'failed'
                      ? 'Video clip encoding encountered an issue. Image evidence frame is preserved.'
                      : 'This incident was recorded before video recording was enabled or buffer was unavailable.'}
                  </p>
                  <button
                    onClick={() => setActiveTab('annotated')}
                    className="mt-2 text-xs text-accent hover:underline font-medium"
                  >
                    View Captured Evidence Frame →
                  </button>
                </div>
              )
            ) : activeTab === 'raw' ? (
              hasRaw ? (
                <img
                  src={API.evidenceUrl(incident.raw_evidence_path)}
                  alt="Raw Original Frame"
                  className="w-full max-h-[440px] object-contain rounded-lg"
                  onError={e => {
                    e.target.parentNode.innerHTML = '<p class="text-slate-500 text-sm py-12 text-center">Raw evidence image file not found on disk</p>';
                  }}
                />
              ) : (
                <img
                  src={API.evidenceUrl(incident.evidence_path)}
                  alt="Evidence Frame"
                  className="w-full max-h-[440px] object-contain rounded-lg"
                />
              )
            ) : (
              incident.evidence_path ? (
                <img
                  src={API.evidenceUrl(incident.evidence_path)}
                  alt="Annotated Evidence"
                  className="w-full max-h-[440px] object-contain rounded-lg"
                  onError={e => {
                    e.target.parentNode.innerHTML = '<p class="text-slate-500 text-sm py-12 text-center">Annotated evidence frame not found on disk</p>';
                  }}
                />
              ) : (
                <div className="py-16 text-center text-slate-500 text-sm">
                  No evidence frame captured
                </div>
              )
            )}
          </div>

          {/* Details Grid */}
          <div className="grid grid-cols-2 md:grid-cols-3 gap-3 text-sm mb-5">
            {[
              ['Source', incident.source === 'live' ? '🔴 Live Camera Stream' : '📁 Video Upload Analysis'],
              ['Camera / Feed', incident.video_filename ? `${incident.camera_name} (${incident.video_filename})` : incident.camera_name],
              ['Timestamp', formatTime(incident.timestamp_sec)],
              ['Confidence', `${(incident.confidence * 100).toFixed(1)}%`],
              ['Frame Number', `#${incident.frame_number}`],
              ['Detected At', formatDate(incident.created_at)],
              ['Video Status', incident.video_status === 'ready' ? `Ready (${incident.video_duration_sec}s)` : (incident.video_status === 'recording' ? 'Recording…' : 'None')],
              ['Restricted Zone', zoneCoordsSummary || 'None / Not Applicable'],
              ['Details', incident.notes || 'Automated Threat Detection'],
            ].map(([label, val]) => (
              <div key={label} className="bg-slate-800/80 rounded-lg p-3 border border-slate-700/60">
                <div className="text-xs text-slate-400">{label}</div>
                <div className="text-white font-medium mt-0.5 truncate text-xs sm:text-sm" title={String(val)}>{val || '—'}</div>
              </div>
            ))}
          </div>

          {/* Acknowledge Action */}
          {canOp && !acked && (
            <div className="border border-slate-700 rounded-xl p-4 bg-slate-900/40">
              <p className="text-sm text-slate-300 mb-2 font-medium">Add notes and acknowledge this threat incident:</p>
              <textarea
                value={notes}
                onChange={e => setNotes(e.target.value)}
                rows={2}
                placeholder="Incident resolution / observation notes…"
                className="w-full bg-slate-800 border border-slate-600 text-white text-sm rounded-lg px-3 py-2 focus:outline-none focus:border-accent mb-3 resize-none"
              />
              <button
                onClick={save}
                disabled={saving}
                className="flex items-center gap-2 bg-green-700 hover:bg-green-600 text-white text-sm px-4 py-2 rounded-lg transition-colors disabled:opacity-60 font-medium"
              >
                {saving ? <Loader2 size={14} className="animate-spin" /> : <CheckCircle size={14} />}
                Acknowledge Incident
              </button>
            </div>
          )}
          {acked && (
            <div className="flex items-center gap-2 text-green-400 text-sm bg-green-950/40 border border-green-800/50 px-3.5 py-2.5 rounded-lg">
              <CheckCircle size={16} /> Acknowledged by Operator
              {incident.notes && <span className="text-slate-300 ml-2">— {incident.notes}</span>}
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
  const hasVideo = Boolean(inc.video_path && inc.video_status !== 'failed');

  return (
    <tr
      className="border-b border-slate-800 hover:bg-slate-800/60 cursor-pointer transition-colors"
      onClick={() => onOpen(inc)}
    >
      <td className="px-4 py-3">
        <div className="flex items-center gap-2">
          {inc.acknowledged ? (
            <CheckCircle size={14} className="text-green-500 flex-shrink-0" />
          ) : (
            <span className="w-2 h-2 bg-red-500 rounded-full flex-shrink-0 animate-pulse" />
          )}
          <span className="text-slate-300 text-sm font-mono">#{inc.id}</span>
        </div>
      </td>
      <td className="px-4 py-3">
        <ThreatBadge type={inc.threat_type} />
      </td>
      <td className="px-4 py-3">
        <SeverityBadge sev={inc.severity} />
      </td>
      <td className="px-4 py-3">
        <span className={`inline-flex items-center text-[11px] px-1.5 py-0.5 rounded font-mono font-medium ${isLive ? 'bg-red-950/70 text-red-300 border border-red-700/60' : 'bg-slate-700 text-slate-300'}`}>
          {isLive ? '🔴 LIVE' : '📁 UPLOAD'}
        </span>
      </td>
      <td className="px-4 py-3 text-slate-300 text-sm max-w-xs truncate" title={inc.video_filename || inc.camera_name}>
        {inc.video_filename ? (
          <div>
            <div className="font-medium text-white truncate">{inc.video_filename}</div>
            <div className="text-[11px] text-slate-400">{inc.camera_name}</div>
          </div>
        ) : (
          inc.camera_name || '—'
        )}
      </td>
      <td className="px-4 py-3 text-slate-400 text-sm">{formatTime(inc.timestamp_sec)}</td>
      <td className="px-4 py-3 text-slate-400 text-sm font-medium">{(inc.confidence * 100).toFixed(0)}%</td>
      <td className="px-4 py-3 text-slate-500 text-xs">{formatDate(inc.created_at)}</td>
      <td className="px-4 py-3">
        {hasVideo ? (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-950/80 text-emerald-300 border border-emerald-700/60 shadow-sm" title={`Video recording (${inc.video_duration_sec}s) + Frame Evidence`}>
            <Video size={11} className="text-emerald-400 shrink-0" />
            Video + Frame
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-slate-800 text-slate-400 border border-slate-700/60" title="Image evidence frame only">
            <ImgIcon size={11} className="text-slate-400 shrink-0" />
            Frame Only
          </span>
        )}
      </td>
      <td className="px-4 py-3">
        {inc.thumbnail_path && (
          <img
            src={API.thumbnailUrl(inc.thumbnail_path)}
            alt="thumb"
            className="w-12 h-8 object-cover rounded border border-slate-700"
            onError={e => { e.target.style.display = 'none'; }}
          />
        )}
      </td>
      <td className="px-4 py-3">
        <button className="text-slate-400 hover:text-accent" title="View details, frame and video evidence">
          <ZoomIn size={15} />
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
          <h2 className="text-2xl font-bold text-white">Incident History &amp; Evidence Log</h2>
          <p className="text-slate-400 text-sm mt-1">
            {scope === 'operational'
              ? `${total} operational incidents recorded from live CCTV surveillance`
              : `${total} archived / legacy records preserved in SQLite database`}
          </p>
        </div>

        <div className="flex items-center gap-2">
          {/* Scope Segmented Control */}
          <div className="bg-slate-900 border border-slate-700 rounded-lg p-1 flex items-center gap-1 text-xs">
            <button
              onClick={() => { setScope('operational'); setFilters(f => ({ ...f, threat_type: '' })); setPage(0); }}
              className={`px-3 py-1.5 rounded-md font-medium transition-all ${
                scope === 'operational'
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              Operational Incidents
            </button>
            <button
              onClick={() => { setScope('archived'); setFilters(f => ({ ...f, threat_type: '' })); setPage(0); }}
              className={`px-3 py-1.5 rounded-md font-medium transition-all ${
                scope === 'archived'
                  ? 'bg-slate-700 text-slate-100 shadow-sm'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              Archived / Legacy (Audit)
            </button>
          </div>

          <button
            onClick={load}
            disabled={loading}
            className="flex items-center gap-2 text-sm text-slate-400 hover:text-white border border-slate-700 rounded-lg px-3 py-1.5"
          >
            <RefreshCw size={14} className={loading ? 'animate-spin' : ''} /> Refresh
          </button>
        </div>
      </div>

      {/* Filters */}
      <div className="bg-surface border border-slate-700 rounded-xl px-4 py-3 flex items-center gap-3 flex-wrap">
        <Filter size={14} className="text-slate-400" />
        <select
          value={filters.threat_type}
          onChange={e => { setFilters(f => ({ ...f, threat_type: e.target.value })); setPage(0); }}
          className="bg-slate-800 border border-slate-600 text-slate-300 text-sm rounded-lg px-3 py-1.5 focus:outline-none focus:border-accent"
        >
          {threatOptions.map(opt => (
            <option key={opt.value} value={opt.value}>{opt.label}</option>
          ))}
        </select>
        <select
          value={filters.severity}
          onChange={e => { setFilters(f => ({ ...f, severity: e.target.value })); setPage(0); }}
          className="bg-slate-800 border border-slate-600 text-slate-300 text-sm rounded-lg px-3 py-1.5 focus:outline-none focus:border-accent"
        >
          {SEVERITIES.map(s => (
            <option key={s} value={s}>{s ? s.charAt(0).toUpperCase() + s.slice(1) : 'All Severities'}</option>
          ))}
        </select>
        <select
          value={filters.source}
          onChange={e => { setFilters(f => ({ ...f, source: e.target.value })); setPage(0); }}
          className="bg-slate-800 border border-slate-600 text-slate-300 text-sm rounded-lg px-3 py-1.5 focus:outline-none focus:border-accent"
        >
          <option value="">All Sources</option>
          <option value="upload">📁 Video Upload</option>
          <option value="live">🔴 Live Stream</option>
        </select>
        <select
          value={filters.acknowledged}
          onChange={e => { setFilters(f => ({ ...f, acknowledged: e.target.value })); setPage(0); }}
          className="bg-slate-800 border border-slate-600 text-slate-300 text-sm rounded-lg px-3 py-1.5 focus:outline-none focus:border-accent"
        >
          <option value="">All Status</option>
          <option value="false">Unacknowledged</option>
          <option value="true">Acknowledged</option>
        </select>
        {(filters.threat_type || filters.severity || filters.source || filters.acknowledged) && (
          <button
            onClick={() => { setFilters({ threat_type: '', severity: '', source: '', acknowledged: '' }); setPage(0); }}
            className="text-xs text-slate-400 hover:text-white flex items-center gap-1"
          >
            <X size={12} /> Clear
          </button>
        )}
      </div>

      {/* Table */}
      <div className="bg-surface border border-slate-700 rounded-xl overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead className="border-b border-slate-700">
              <tr className="text-left text-xs text-slate-400">
                {['ID', 'Threat', 'Severity', 'Source', 'Camera / Feed', 'Time', 'Conf.', 'Detected At', 'Evidence', 'Thumb', ''].map(h => (
                  <th key={h} className="px-4 py-3 font-medium">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {loading ? (
                <tr><td colSpan={11} className="text-center py-12">
                  <Loader2 size={22} className="text-accent animate-spin mx-auto mb-2" />
                  <p className="text-slate-400 text-sm">Loading incidents…</p>
                </td></tr>
              ) : incidents.length === 0 ? (
                <tr><td colSpan={11} className="text-center py-14">
                  <CheckCircle size={28} className="text-green-600 mx-auto mb-2" />
                  <p className="text-slate-400 text-sm">No incidents found.</p>
                  <p className="text-slate-500 text-xs mt-1">
                    {Object.values(filters).some(Boolean)
                      ? 'Try clearing the filters.'
                      : 'Upload and process a video to begin detection.'}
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
          <div className="flex items-center justify-between px-4 py-3 border-t border-slate-700">
            <span className="text-xs text-slate-400">
              Page {page + 1} of {totalPages} &nbsp;·&nbsp; {total} incidents
            </span>
            <div className="flex items-center gap-2">
              <button
                onClick={() => setPage(p => Math.max(0, p - 1))}
                disabled={page === 0}
                className="p-1.5 rounded border border-slate-700 text-slate-400 hover:text-white disabled:opacity-40"
              >
                <ChevronLeft size={15} />
              </button>
              <button
                onClick={() => setPage(p => Math.min(totalPages - 1, p + 1))}
                disabled={page >= totalPages - 1}
                className="p-1.5 rounded border border-slate-700 text-slate-400 hover:text-white disabled:opacity-40"
              >
                <ChevronRight size={15} />
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Evidence modal */}
      {selected && (
        <EvidenceModal incident={selected} onClose={() => setSelected(null)} />
      )}
    </div>
  );
}
