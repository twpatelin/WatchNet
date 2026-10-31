import { useState, useEffect, useCallback } from 'react';
import {
  AlertTriangle, CheckCircle, Activity, Video,
  TrendingUp, Eye, Clock, RefreshCw, ShieldCheck, Flame, UserCheck, AlertOctagon, Info,
  Camera, Wifi, WifiOff, MapPin, ChevronRight, Shield
} from 'lucide-react';
import * as API from '../api.js';
import { thumbnailUrl } from '../api.js';

// ---- Stat card ----
function StatCard({ label, value, icon: Icon, color = 'text-accent', sub }) {
  return (
    <div className="bg-surface border border-slate-700 rounded-xl p-5">
      <div className="flex items-center justify-between mb-3">
        <span className="text-slate-400 text-sm">{label}</span>
        <Icon size={18} className={color} />
      </div>
      <div className={`text-3xl font-bold ${color}`}>{value ?? '—'}</div>
      {sub && <div className="text-slate-500 text-xs mt-1">{sub}</div>}
    </div>
  );
}

// ---- Threat type badge ----
const THREAT_COLORS = {
  fire:              'bg-red-700 text-red-100',
  smoke:             'bg-slate-600 text-slate-100',
  firearm:           'bg-rose-900 text-rose-100',
  weapon:            'bg-red-900 text-red-200',
  violence:          'bg-purple-700 text-purple-100',
  zone_intrusion:    'bg-amber-700 text-amber-100',
  fall_detected:     'bg-orange-600 text-orange-100',
  loitering:         'bg-yellow-700 text-yellow-100',
  crowd_gathering:   'bg-indigo-700 text-indigo-100',
  vehicle_intrusion: 'bg-blue-800 text-blue-100',
  person:            'bg-cyan-700 text-cyan-100',
  person_detected:   'bg-cyan-700 text-cyan-100',
  vehicle:           'bg-indigo-700 text-indigo-100',
};
export function ThreatBadge({ type }) {
  const cls = THREAT_COLORS[type] || 'bg-slate-600 text-slate-200';
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium ${cls}`}>
      {type?.replace(/_/g, ' ')?.toUpperCase()}
    </span>
  );
}

// ---- Severity badge ----
const SEV_COLORS = {
  critical: 'bg-red-600 text-white',
  high:     'bg-orange-500 text-white',
  medium:   'bg-yellow-500 text-black',
  low:      'bg-slate-600 text-white',
};
export function SeverityBadge({ sev }) {
  const cls = SEV_COLORS[sev] || 'bg-slate-600 text-white';
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-semibold ${cls}`}>
      {sev?.toUpperCase()}
    </span>
  );
}

// ---- Recent incident row ----
function IncidentRow({ inc, onNavigate }) {
  const isLive = inc.source === 'live';
  const hasVideo = Boolean(inc.video_path && inc.video_status !== 'failed');
  return (
    <div
      onClick={() => onNavigate && onNavigate('incidents')}
      className="flex items-center gap-3 py-2.5 border-b border-slate-800 last:border-0 hover:bg-slate-800/40 px-2 rounded-lg cursor-pointer transition-colors"
      title="Click to view in Incident Log"
    >
      {/* Thumbnail */}
      {inc.thumbnail_path ? (
        <img
          src={thumbnailUrl(inc.thumbnail_path)}
          alt="Evidence"
          className="w-14 h-10 object-cover rounded border border-slate-700 flex-shrink-0"
          onError={(e) => { e.target.style.display = 'none'; }}
        />
      ) : (
        <div className="w-14 h-10 bg-slate-800 rounded border border-slate-700 flex-shrink-0 flex items-center justify-center">
          <Eye size={14} className="text-slate-600" />
        </div>
      )}

      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-2 flex-wrap">
          <ThreatBadge type={inc.threat_type} />
          <SeverityBadge sev={inc.severity} />
          <span className={`text-[10px] px-1.5 py-0.5 rounded font-mono font-medium ${isLive ? 'bg-red-950/70 text-red-300 border border-red-700/60' : 'bg-slate-700 text-slate-300'}`}>
            {isLive ? '🔴 LIVE' : '📁 UPLOAD'}
          </span>
          {hasVideo && (
            <span className="text-[10px] px-1.5 py-0.5 rounded font-mono font-medium bg-emerald-950/80 text-emerald-300 border border-emerald-700/60 flex items-center gap-1">
              📹 Clip
            </span>
          )}
          {inc.acknowledged ? (
            <CheckCircle size={12} className="text-green-500" title="Acknowledged" />
          ) : (
            <span className="w-2 h-2 bg-red-500 rounded-full animate-pulse" title="Unacknowledged" />
          )}
        </div>
        <div className="text-xs text-slate-400 mt-0.5 truncate">
          {inc.video_filename ? `Video: ${inc.video_filename}` : (inc.camera_name || 'Camera')} &nbsp;·&nbsp; {formatTime(inc.timestamp_sec)} &nbsp;·&nbsp;
          {(inc.confidence * 100).toFixed(0)}% confidence
        </div>
      </div>

      <div className="text-xs text-slate-500 flex-shrink-0">
        {formatDate(inc.created_at)}
      </div>
    </div>
  );
}

function formatTime(sec) {
  if (sec == null) return '—';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

function formatDate(iso) {
  if (!iso) return '';
  try {
    return new Date(iso).toLocaleString('en-IN', { hour12: true, hour: '2-digit', minute: '2-digit' });
  } catch { return iso; }
}

export default function Dashboard({ onNavigate }) {
  const [stats, setStats] = useState(null);
  const [recent, setRecent] = useState([]);
  const [cameras, setCameras] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [backendOk, setBackendOk] = useState(null);

  const refresh = useCallback(async () => {
    setLoading(true); setError(null);
    try {
      const [s, inc, cams] = await Promise.all([
        API.getStats(),
        API.listIncidents({ limit: 10, offset: 0 }),
        API.listCameras().catch(() => []),
      ]);
      setStats(s);
      setRecent(inc.items || []);
      setCameras(Array.isArray(cams) ? cams : []);
      setBackendOk(true);
    } catch (err) {
      setError('Cannot connect to WatchNet backend. Make sure it is running on port 8000.');
      setBackendOk(false);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  if (error) {
    return (
      <div className="bg-red-900/30 border border-red-700 rounded-xl p-6 text-center">
        <AlertTriangle size={28} className="text-red-400 mx-auto mb-3" />
        <p className="text-red-300 font-medium">{error}</p>
        <button onClick={refresh} className="mt-4 btn-primary text-sm px-4 py-2 bg-accent rounded-lg text-white">
          Retry
        </button>
      </div>
    );
  }

  const onlineCamsCount = cameras.filter(c => c.running && c.connected).length;
  const configuredCamsCount = cameras.filter(c => c.source_url || c.source_type === 'webcam_push').length;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-2xl font-bold text-white">WatchNet Surveillance &amp; Threat Detection Dashboard</h2>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-emerald-950/80 text-emerald-300 border border-emerald-700/60 font-semibold flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              SYSTEM ACTIVE
            </span>
          </div>
          <p className="text-slate-400 text-sm mt-1">
            WatchNet: Intelligent Video Surveillance and Threat Detection System
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => onNavigate('live')}
            className="btn-primary flex items-center gap-1.5 text-xs px-3.5 py-2 bg-blue-600 hover:bg-blue-500 rounded-lg text-white font-medium"
          >
            <Camera size={14} /> Open Live Monitoring
          </button>
          <button
            onClick={refresh}
            disabled={loading}
            className="flex items-center gap-2 text-sm text-slate-400 hover:text-white border border-slate-700 rounded-lg px-3 py-2"
          >
            <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
            Refresh
          </button>
        </div>
      </div>

      {/* Active Capabilities Banner */}
      <div className="bg-surface border border-slate-700/80 rounded-xl p-5 shadow-lg">
        <div className="flex items-center justify-between pb-3 border-b border-slate-700/60 mb-4">
          <div className="flex items-center gap-2.5">
            <ShieldCheck size={20} className="text-emerald-400" />
            <h3 className="text-base font-semibold text-white">
              WatchNet Threat Detection Engine — Multi-Camera Architecture
            </h3>
          </div>
          <span className="text-xs bg-emerald-500/20 text-emerald-300 font-medium px-2.5 py-1 rounded-full border border-emerald-500/30">
            Validated Pipeline
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {/* Capability 1 */}
          <div className="bg-slate-800/70 border border-slate-700/70 rounded-lg p-3.5 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-amber-400 flex items-center gap-1.5">
                <AlertOctagon size={15} /> 1. Person &amp; Zone Intrusion
              </span>
              <span className="text-[10px] font-bold bg-amber-900/60 text-amber-200 px-2 py-0.5 rounded border border-amber-600/50">
                ACTIVE
              </span>
            </div>
            <p className="text-xs text-slate-300 font-medium">Cam 1: Person Only | Cams 2–4: Zone</p>
            <p className="text-[11px] text-slate-400 leading-relaxed">
              Camera 1 monitors person presence with tracking and cooldown. Cameras 2–4 evaluate foot position against interactive perimeter polygons.
            </p>
          </div>

          {/* Capability 2 */}
          <div className="bg-slate-800/70 border border-slate-700/70 rounded-lg p-3.5 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-orange-400 flex items-center gap-1.5">
                <UserCheck size={15} /> 2. Fall Detection
              </span>
              <span className="text-[10px] font-bold bg-orange-900/60 text-orange-200 px-2 py-0.5 rounded border border-orange-600/50">
                ACTIVE (CAMS 2–4)
              </span>
            </div>
            <p className="text-xs text-slate-300 font-medium">YOLOv8-Pose 17-Keypoint Posture</p>
            <p className="text-[11px] text-slate-400 leading-relaxed">
              Torso angle &gt;= 58°, prone aspect ratio &gt;= 1.15, bottom-crop desk sitting rejection, &amp; multi-frame temporal confirmation.
            </p>
          </div>

          {/* Capability 3 */}
          <div className="bg-slate-800/70 border border-slate-700/70 rounded-lg p-3.5 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-red-400 flex items-center gap-1.5">
                <Flame size={15} /> 3. Fire Hazard Detection
              </span>
              <span className="text-[10px] font-bold bg-red-900/60 text-red-200 px-2 py-0.5 rounded border border-red-600/50">
                ACTIVE (CAMS 2–5)
              </span>
            </div>
            <p className="text-xs text-slate-300 font-medium">Dedicated YOLOv8 Flame Detection</p>
            <p className="text-[11px] text-slate-400 leading-relaxed">
              Neural flame detection with multi-frame temporal confirmation and chromatic fallback. Zero false alerts on normal indoor scenes.
            </p>
          </div>
        </div>

        <div className="mt-3.5 flex items-center gap-2 text-[11px] text-slate-400 bg-slate-900/40 px-3 py-2 rounded-md border border-slate-800">
          <Info size={13} className="text-slate-400 flex-shrink-0" />
          <span>
            <strong>WatchNet Engine:</strong> Dedicated models run locally on your laptop without cloud latency. Camera 1 detects person presence; Cameras 2–5 independently monitor zone intrusion, falls, and fire hazards.
          </span>
        </div>
      </div>

      {/* CCTV Channels Matrix */}
      <div className="bg-surface border border-slate-700 rounded-xl p-5 shadow-lg">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <Camera size={18} className="text-accent" />
              WatchNet CCTV Channels
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              {onlineCamsCount} of {cameras.length} camera feeds streaming live &nbsp;·&nbsp; {configuredCamsCount} cameras configured
            </p>
          </div>
          <button
            onClick={() => onNavigate('live')}
            className="text-xs text-accent hover:underline flex items-center gap-1"
          >
            Manage Channels &amp; Zones <ChevronRight size={14} />
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
          {cameras.map(cam => {
            const isLive = cam.running && cam.connected;
            const isConnecting = cam.running && !cam.connected;
            const hasZone = cam.restricted_zone && Array.isArray(cam.restricted_zone) && cam.restricted_zone.length >= 3;
            const isCam1 = cam.name === 'WATCHNET-CAM-01' || cam.cam_id === 'CAM01';

            return (
              <div
                key={cam.id || cam.name}
                onClick={() => onNavigate('live')}
                className="bg-slate-800/80 hover:bg-slate-800 border border-slate-700 hover:border-slate-600 rounded-lg p-3 cursor-pointer transition flex flex-col justify-between space-y-2.5"
              >
                <div>
                  <div className="flex items-center justify-between mb-1">
                    <span className="font-semibold text-xs text-slate-200 truncate">{cam.name}</span>
                    {isLive ? (
                      <span className="w-2 h-2 rounded-full bg-green-400 animate-pulse" title="Streaming Live" />
                    ) : isConnecting ? (
                      <span className="w-2 h-2 rounded-full bg-amber-400 animate-spin" title="Connecting" />
                    ) : (
                      <span className="w-2 h-2 rounded-full bg-slate-600" title="Standby" />
                    )}
                  </div>
                  <p className="text-[11px] text-slate-400 truncate">
                    {cam.location || (cam.source_type === 'webcam_push' ? 'Laptop Webcam' : 'Phone Stream')}
                  </p>
                </div>

                <div className="space-y-1 pt-1 border-t border-slate-700/60 text-[10px]">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-500">Role</span>
                    <span className={isCam1 ? 'text-blue-400 font-semibold' : 'text-amber-300 font-semibold'}>
                      {isCam1 ? '👤 Person Only' : '🛡️ Threats (Zone, Fall, Fire)'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-slate-500">Status</span>
                    <span className={isLive ? 'text-green-400 font-semibold' : isConnecting ? 'text-amber-400 font-medium' : 'text-slate-400'}>
                      {isLive ? `Live (${cam.fps || 0} fps)` : isConnecting ? 'Connecting…' : 'Standby'}
                    </span>
                  </div>
                  {!isCam1 && (
                    <div className="flex items-center justify-between">
                      <span className="text-slate-500">Zone</span>
                      <span className={hasZone ? 'text-amber-300 font-medium' : 'text-slate-500'}>
                        {hasZone ? '🛡️ Protected' : 'Not Configured'}
                      </span>
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Stat cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard
          label="Total Incidents"
          value={stats?.total_incidents}
          icon={AlertTriangle}
          color="text-red-400"
          sub="all time"
        />
        <StatCard
          label="Unacknowledged"
          value={stats?.unacknowledged}
          icon={Activity}
          color={stats?.unacknowledged > 0 ? 'text-orange-400' : 'text-green-400'}
          sub="need review"
        />
        <StatCard
          label="Last 24 Hours"
          value={stats?.last_24h}
          icon={Clock}
          color="text-yellow-400"
          sub="new alerts"
        />
        <StatCard
          label="Active CCTV Feeds"
          value={`${onlineCamsCount}/${cameras.length}`}
          icon={Camera}
          color={onlineCamsCount > 0 ? 'text-green-400' : 'text-slate-400'}
          sub={`${configuredCamsCount} configured`}
        />
      </div>

      {/* By threat type — strictly 4 operational categories */}
      <div className="bg-surface border border-slate-700 rounded-xl p-5">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-white font-semibold flex items-center gap-2">
            <TrendingUp size={16} className="text-accent" />
            Detections by Threat Type
          </h3>
          <span className="text-[11px] text-emerald-400 font-mono bg-emerald-950/60 border border-emerald-800/60 px-2 py-0.5 rounded">
            4 Operational Categories Active
          </span>
        </div>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3.5">
          {[
            { key: 'person_detected', label: 'Person Presence', role: 'Camera 1 Only' },
            { key: 'zone_intrusion',  label: 'Zone Intrusion',  role: 'Cameras 2–5' },
            { key: 'fall_detected',   label: 'Fall Detected',   role: 'Cameras 2–5' },
            { key: 'fire',            label: 'Fire Hazard',     role: 'Cameras 2–5' },
          ].map(({ key, label, role }) => {
            const count = stats?.by_type?.[key] ?? 0;
            return (
              <div key={key} className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-4 text-center space-y-1.5">
                <div className="flex items-center justify-center">
                  <ThreatBadge type={key} />
                </div>
                <div className="text-2xl font-bold text-white pt-1">{count}</div>
                <div className="text-[10px] text-slate-400 font-medium">{role}</div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Recent incidents */}
      <div className="bg-surface border border-slate-700 rounded-xl p-5">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-white font-semibold flex items-center gap-2">
            <AlertTriangle size={16} className="text-accent" />
            Recent Incidents
          </h3>
          <button
            onClick={() => onNavigate('incidents')}
            className="text-xs text-accent hover:underline"
          >
            View all →
          </button>
        </div>
        {loading ? (
          <div className="text-slate-500 text-center py-8 text-sm">Loading…</div>
        ) : recent.length === 0 ? (
          <div className="text-center py-10">
            <CheckCircle size={28} className="text-green-500 mx-auto mb-2" />
            <p className="text-slate-400 text-sm">No incidents detected yet.</p>
            <p className="text-slate-500 text-xs mt-1">Start live cameras to begin surveillance and threat detection.</p>
            <button
              onClick={() => onNavigate('live')}
              className="mt-4 bg-accent hover:bg-blue-600 text-white text-sm px-4 py-2 rounded-lg inline-flex items-center gap-1.5"
            >
              <Camera size={14} /> Open Live Monitoring
            </button>
          </div>
        ) : (
          <div>
            {recent.map((inc) => <IncidentRow key={inc.id} inc={inc} onNavigate={onNavigate} />)}
          </div>
        )}
      </div>
    </div>
  );
}
