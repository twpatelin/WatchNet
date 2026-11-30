import { useState, useEffect, useCallback } from 'react';
import {
  AlertTriangle, CheckCircle, Activity, RefreshCw,
  ShieldCheck, Camera, ChevronRight, BellRing, Clock,
  ShieldAlert, Flame, Users, ImageOff, Phone
} from 'lucide-react';
import * as API from '../api.js';
import { thumbnailUrl } from '../api.js';

// ---- Plain-English Threat Category Display (exported for IncidentList & EvidenceManager) ----
const THREAT_LABELS = {
  fire:              'Fire Detected',
  smoke:             'Smoke (Legacy)',
  firearm:           'Weapon (Legacy)',
  weapon:            'Weapon (Legacy)',
  violence:          'Altercation (Legacy)',
  zone_intrusion:    'Restricted Area Entry',
  fall_detected:     'Person Fall Detected',
  loitering:         'Loitering (Legacy)',
  crowd_gathering:   'Crowd (Legacy)',
  vehicle_intrusion: 'Vehicle (Legacy)',
  person:            'Person Detected',
  person_detected:   'Person Detected',
  vehicle:           'Vehicle',
};

const THREAT_COLORS = {
  fire:              'bg-red-50 text-red-800 border border-red-200',
  smoke:             'bg-slate-100 text-slate-700 border border-slate-300',
  firearm:           'bg-red-100 text-red-900 border border-red-300',
  weapon:            'bg-red-100 text-red-900 border border-red-300',
  violence:          'bg-amber-50 text-amber-800 border border-amber-200',
  zone_intrusion:    'bg-amber-50 text-amber-900 border border-amber-300',
  fall_detected:     'bg-red-50 text-red-800 border border-red-200',
  loitering:         'bg-yellow-50 text-yellow-900 border border-yellow-300',
  crowd_gathering:   'bg-slate-100 text-slate-800 border border-slate-300',
  vehicle_intrusion: 'bg-amber-50 text-amber-800 border border-amber-200',
  person:            'bg-blue-50 text-blue-800 border border-blue-200',
  person_detected:   'bg-blue-50 text-blue-800 border border-blue-200',
  vehicle:           'bg-slate-100 text-slate-800 border border-slate-300',
};

export function ThreatBadge({ type }) {
  const cls = THREAT_COLORS[type] || 'bg-slate-100 text-slate-700 border border-slate-200';
  const text = THREAT_LABELS[type] || type?.replace(/_/g, ' ') || 'Alert';
  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium ${cls}`}>
      {text}
    </span>
  );
}

// ---- Severity badge (exported for IncidentList & EvidenceManager) ----
const SEV_COLORS = {
  critical: 'bg-red-600 text-white border border-red-700',
  high:     'bg-amber-100 text-amber-900 border border-amber-300',
  medium:   'bg-yellow-100 text-yellow-900 border border-yellow-300',
  low:      'bg-emerald-100 text-emerald-800 border border-emerald-300',
};

export function SeverityBadge({ sev }) {
  const norm = (sev || '').toLowerCase();
  const cls = SEV_COLORS[norm] || 'bg-slate-100 text-slate-700 border border-slate-300';
  const label = norm === 'critical' ? 'CRITICAL' : (norm === 'high' || norm === 'medium') ? 'WARNING' : 'SAFE';
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-semibold ${cls}`} title={`Severity: ${sev}`}>
      {label}
    </span>
  );
}

// ---- Status Mapping Helper ----
function mapSeverityToStatus(severity) {
  const s = (severity || '').toLowerCase();
  if (s === 'critical') return 'CRITICAL';
  if (s === 'high' || s === 'medium' || s === 'warning') return 'WARNING';
  return 'SAFE';
}

function StatusPill({ level, small = false }) {
  const norm = (level || 'SAFE').toUpperCase();
  const styles = {
    SAFE:     'bg-emerald-50 text-emerald-800 border border-emerald-200',
    NORMAL:   'bg-emerald-50 text-emerald-800 border border-emerald-200',
    WARNING:  'bg-amber-50 text-amber-900 border border-amber-300',
    CRITICAL: 'bg-red-600 text-white border border-red-700',
  }[norm] || 'bg-slate-100 text-slate-700 border border-slate-200';

  const Icon = norm === 'CRITICAL' ? ShieldAlert : norm === 'WARNING' ? AlertTriangle : ShieldCheck;
  return (
    <span className={`inline-flex items-center gap-1 rounded-full font-semibold ${styles} ${small ? 'px-2 py-0.5 text-[11px]' : 'px-2.5 py-1 text-xs'}`}>
      <Icon size={small ? 11 : 13} aria-hidden="true" />
      <span>{norm}</span>
    </span>
  );
}

function SimpleCard({ label, value, sub, icon: Icon, tone = 'neutral' }) {
  const toneStyles = {
    neutral:  { card: 'bg-white border-slate-200', icon: 'bg-blue-50 text-blue-600', val: 'text-slate-900' },
    people:   { card: 'bg-white border-slate-200', icon: 'bg-sky-50 text-sky-700', val: 'text-slate-900' },
    fire:     { card: 'bg-white border-red-200',   icon: 'bg-red-50 text-red-600', val: 'text-red-700' },
    other:    { card: 'bg-white border-amber-200', icon: 'bg-amber-50 text-amber-700', val: 'text-amber-800' },
  }[tone];

  return (
    <div className={`rounded-xl border p-5 shadow-sm ${toneStyles.card}`}>
      <div className="flex items-center justify-between gap-2 mb-2.5">
        <span className="text-slate-600 text-sm font-medium">{label}</span>
        <div className={`w-9 h-9 rounded-lg flex items-center justify-center ${toneStyles.icon}`}>
          <Icon size={18} aria-hidden="true" />
        </div>
      </div>
      <div className={`text-3xl font-bold tabular-nums tracking-tight ${toneStyles.val}`}>
        {value ?? '—'}
      </div>
      {sub && <p className="text-slate-500 text-xs mt-1">{sub}</p>}
    </div>
  );
}

function formatDate(iso) {
  if (!iso) return '—';
  try {
    return new Date(iso).toLocaleString('en-IN', {
      hour12: true,
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return iso;
  }
}

export default function Dashboard({ onNavigate, onConfigurePhone }) {
  const [stats, setStats] = useState(null);
  const [recent, setRecent] = useState([]);
  const [criticalIncidents, setCriticalIncidents] = useState([]);
  const [cameras, setCameras] = useState([]);
  const [smsInfo, setSmsInfo] = useState(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState(null);
  const [lastUpdated, setLastUpdated] = useState(null);

  const refresh = useCallback(async (isInitial = false) => {
    if (isInitial) setLoading(true);
    else setRefreshing(true);
    setError(null);
    try {
      const [s, inc, critInc, cams, sms] = await Promise.all([
        API.getStats(),
        API.listIncidents({ limit: 8, offset: 0 }),
        API.listIncidents({ severity: 'critical', limit: 5, offset: 0 }),
        API.listCameras().catch(() => []),
        API.getSmsStatus(4).catch(() => null),
      ]);
      setStats(s);
      setRecent(inc.items || []);
      setCriticalIncidents(critInc.items || []);
      setCameras(Array.isArray(cams) ? cams : []);
      setSmsInfo(sms);
      setLastUpdated(new Date());
    } catch (err) {
      if (err?.response?.status === 401) {
        return;
      }
      if (!err?.response || err.response.status >= 502) {
        setError('Cannot connect to WatchNet backend. Make sure it is running on port 8000.');
      } else {
        setError(err?.response?.data?.detail || err?.message || 'Failed to load dashboard data.');
      }
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    refresh(true);
    const timer = setInterval(() => refresh(false), 12000);
    return () => clearInterval(timer);
  }, [refresh]);

  if (error && !stats) {
    return (
      <div role="alert" className="bg-red-50 border border-red-200 rounded-xl p-6 text-center max-w-lg mx-auto my-8">
        <AlertTriangle size={28} className="text-red-600 mx-auto mb-3" aria-hidden="true" />
        <p className="text-red-900 font-medium text-sm">{error}</p>
        <button
          type="button"
          onClick={() => refresh(true)}
          className="mt-4 btn-primary text-sm px-4 py-2"
        >
          Retry Connection
        </button>
      </div>
    );
  }

  // ---- Derive Clear Status From Real Backend Data ----
  const onlineCamsCount = cameras.filter((c) => c.running && c.connected).length;
  const unackCrit = stats?.unacknowledged_by_severity?.critical ?? 0;
  const unackWarn =
    (stats?.unacknowledged_by_severity?.high ?? 0) +
    (stats?.unacknowledged_by_severity?.medium ?? 0);

  const cameraRows = cameras.map((cam) => {
    const lastSev = (cam.last_incident?.severity || '').toLowerCase();
    const activeThreat = cam.telemetry?.active_threat;
    const isDegraded = cam.running && cam.connection_status === 'DEGRADED';

    let camStatus = 'SAFE';
    if (lastSev === 'critical' || activeThreat === 'fire' || activeThreat === 'fall_detected') {
      camStatus = 'CRITICAL';
    } else if (lastSev === 'high' || lastSev === 'medium' || isDegraded || (cam.telemetry?.threat_count || 0) > 0) {
      camStatus = 'WARNING';
    }
    return { cam, camStatus };
  });

  const liveCriticalCam = cameraRows.find((r) => r.camStatus === 'CRITICAL');
  const liveWarningCam = cameraRows.find((r) => r.camStatus === 'WARNING');

  let overallLevel = 'SAFE';
  if (liveCriticalCam || unackCrit > 0) {
    overallLevel = 'CRITICAL';
  } else if (liveWarningCam || unackWarn > 0) {
    overallLevel = 'WARNING';
  }

  const bannerTheme = {
    SAFE: {
      wrap: 'bg-emerald-50 border-emerald-200',
      iconWrap: 'bg-emerald-600 text-white',
      title: 'text-emerald-950',
      desc: 'text-emerald-900',
      badge: 'GREEN – SAFE',
      headline: 'Everything Is Safe',
      message: 'The system is operating normally.',
      Icon: ShieldCheck,
    },
    WARNING: {
      wrap: 'bg-amber-50 border-amber-300',
      iconWrap: 'bg-amber-500 text-white',
      title: 'text-amber-950',
      desc: 'text-amber-900',
      badge: 'YELLOW – WARNING',
      headline: 'Warning — Please Check',
      message: 'An unusual condition has been detected. Please check.',
      Icon: AlertTriangle,
    },
    CRITICAL: {
      wrap: 'bg-red-50 border-red-300',
      iconWrap: 'bg-red-600 text-white',
      title: 'text-red-950',
      desc: 'text-red-900',
      badge: 'RED – CRITICAL',
      headline: 'Critical Threat Detected',
      message: 'A serious threat has been detected. Immediate attention is required.',
      Icon: ShieldAlert,
    },
  }[overallLevel];

  const peopleCount = stats?.by_type?.person_detected ?? 0;
  const fireCount = stats?.by_type?.fire ?? 0;
  const otherThreatCount = (stats?.by_type?.fall_detected ?? 0) + (stats?.by_type?.zone_intrusion ?? 0);

  const gw = smsInfo?.gateway || {};

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Security Overview
          </h1>
          <p className="text-slate-600 text-sm mt-0.5">
            At-a-glance safety status from your live surveillance cameras
          </p>
        </div>

        <div className="flex items-center gap-2.5 flex-wrap">
          {lastUpdated && (
            <span className="text-xs text-slate-500 tabular-nums hidden sm:inline">
              Updated {lastUpdated.toLocaleTimeString('en-IN', { hour12: true, hour: '2-digit', minute: '2-digit' })}
            </span>
          )}
          <button
            type="button"
            onClick={() => onNavigate('live')}
            className="btn-primary flex items-center gap-1.5 text-sm px-3.5 py-2"
          >
            <Camera size={15} aria-hidden="true" />
            Live Monitoring
          </button>
          <button
            type="button"
            onClick={() => refresh(false)}
            disabled={loading || refreshing}
            className="btn-secondary flex items-center gap-1.5 text-sm px-3.5 py-2"
          >
            <RefreshCw size={14} className={refreshing ? 'animate-spin' : ''} aria-hidden="true" />
            Refresh
          </button>
        </div>
      </div>

      {/* 1. Overall System Status */}
      <section
        aria-label="Overall system status"
        className={`rounded-2xl border p-5 flex flex-wrap items-center justify-between gap-4 shadow-sm ${bannerTheme.wrap}`}
      >
        <div className="flex items-center gap-4">
          <div className={`w-12 h-12 rounded-xl flex items-center justify-center flex-shrink-0 ${bannerTheme.iconWrap}`}>
            <bannerTheme.Icon size={24} aria-hidden="true" />
          </div>
          <div>
            <div className="flex items-center gap-2.5 flex-wrap">
              <span className="text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-white/90 border border-slate-200 text-slate-900 tracking-wide">
                {bannerTheme.badge}
              </span>
              <h2 className={`text-lg font-bold ${bannerTheme.title}`}>
                {bannerTheme.headline}
              </h2>
            </div>
            <p className={`text-sm mt-1 ${bannerTheme.desc}`}>
              {bannerTheme.message}
              {overallLevel !== 'SAFE' && (unackCrit > 0 || unackWarn > 0) && (
                <span className="ml-2 font-medium">
                  ({unackCrit} unreviewed critical, {unackWarn} warning alert{unackWarn === 1 ? '' : 's'})
                </span>
              )}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {(unackCrit > 0 || unackWarn > 0) && (
            <button
              type="button"
              onClick={() => onNavigate('incidents')}
              className="bg-white hover:bg-slate-50 text-slate-900 border border-slate-300 text-xs font-semibold px-3.5 py-2 rounded-lg shadow-xs flex items-center gap-1.5"
            >
              Review Alerts ({stats?.unacknowledged ?? 0})
              <ChevronRight size={14} aria-hidden="true" />
            </button>
          )}
        </div>
      </section>

      {/* 2. Key Figures */}
      <section aria-label="Security counts" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <SimpleCard
          label="Cameras Being Monitored"
          value={cameras.length || 5}
          sub={`${onlineCamsCount} active live stream(s)`}
          icon={Camera}
          tone="neutral"
        />
        <SimpleCard
          label="People Detected"
          value={peopleCount}
          sub="Recorded person presence events"
          icon={Users}
          tone="people"
        />
        <SimpleCard
          label="Fire Alerts"
          value={fireCount}
          sub="Active visible flame detections"
          icon={Flame}
          tone="fire"
        />
        <SimpleCard
          label="Other Threat Alerts"
          value={otherThreatCount}
          sub="Falls & restricted-area entries"
          icon={AlertTriangle}
          tone="other"
        />
      </section>

      {/* 3. Recent Critical Alerts + Monitored Cameras */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Recent Critical Alerts */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl shadow-sm flex flex-col justify-between overflow-hidden">
          <div>
            <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <BellRing size={17} className="text-red-600" aria-hidden="true" />
                <h2 className="text-base font-semibold text-slate-900">Recent Critical Alerts</h2>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('incidents')}
                className="text-xs text-blue-600 hover:underline font-medium"
              >
                See All
              </button>
            </div>

            {criticalIncidents.length === 0 ? (
              <div className="px-5 py-10 text-center">
                <CheckCircle size={26} className="text-emerald-600 mx-auto mb-2" aria-hidden="true" />
                <p className="text-sm font-medium text-slate-800">No critical alerts recorded</p>
                <p className="text-xs text-slate-500 mt-1">
                  Urgent threats like fire or person falls will appear here immediately.
                </p>
              </div>
            ) : (
              <ul className="divide-y divide-slate-100">
                {criticalIncidents.map((inc) => (
                  <li
                    key={inc.id}
                    onClick={() => onNavigate('incidents')}
                    className="px-5 py-3.5 hover:bg-slate-50 cursor-pointer flex items-center justify-between gap-3 transition-colors"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <ThreatBadge type={inc.threat_type} />
                        {!inc.acknowledged && (
                          <span className="text-[10px] font-bold uppercase text-red-700 bg-red-50 border border-red-200 px-1.5 py-0.5 rounded">
                            New
                          </span>
                        )}
                      </div>
                      <div className="text-xs text-slate-600 mt-1 truncate">
                        {inc.camera_name} · {formatDate(inc.created_at)}
                      </div>
                    </div>
                    <StatusPill level="CRITICAL" small />
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* Concise Critical SMS Status Footer */}
          <div className="px-5 py-3.5 bg-slate-50 border-t border-slate-200 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="text-slate-700">
              <span className="font-semibold">Critical SMS Alerts:</span>{' '}
              <span className={gw.ready ? 'text-emerald-700 font-semibold' : 'text-amber-800 font-medium'}>
                {gw.ready ? 'Active' : 'Not Configured'}
              </span>{' '}
              · {smsInfo?.registered_recipients_count ?? 0} number(s)
            </div>
            <div className="flex items-center gap-3">
              {onConfigurePhone && (
                <button
                  type="button"
                  onClick={onConfigurePhone}
                  className="text-blue-600 hover:underline font-medium flex items-center gap-1"
                >
                  <Phone size={12} /> My Phone
                </button>
              )}
              <button
                type="button"
                onClick={() => onNavigate('settings')}
                className="text-slate-700 hover:text-slate-900 font-medium underline"
              >
                SMS Settings
              </button>
            </div>
          </div>
        </section>

        {/* Cameras Overview */}
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Camera size={17} className="text-blue-600" aria-hidden="true" />
              <h2 className="text-base font-semibold text-slate-900">Cameras Being Monitored</h2>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('live')}
              className="text-xs text-blue-600 font-medium hover:underline flex items-center gap-1"
            >
              Open Live View <ChevronRight size={14} aria-hidden="true" />
            </button>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-xs font-semibold text-slate-600">
                  <th className="px-5 py-3">Camera</th>
                  <th className="px-4 py-3">Protection</th>
                  <th className="px-4 py-3">Connection</th>
                  <th className="px-5 py-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-sm">
                {cameraRows.map(({ cam, camStatus }) => {
                  const isLive = cam.running && cam.connected;
                  const isCam1 = cam.name === 'WATCHNET-CAM-01' || cam.cam_id === 'CAM01';
                  return (
                    <tr
                      key={cam.id || cam.name}
                      onClick={() => onNavigate('live')}
                      className="hover:bg-slate-50 cursor-pointer transition-colors"
                    >
                      <td className="px-5 py-3 font-medium text-slate-900 whitespace-nowrap">
                        <div>{cam.name}</div>
                        <div className="text-xs font-normal text-slate-500">
                          {cam.location || (cam.source_type === 'webcam_push' ? 'Laptop Camera' : 'Phone Camera')}
                        </div>
                      </td>
                      <td className="px-4 py-3 text-xs text-slate-700 whitespace-nowrap">
                        {isCam1 ? 'People Detection' : 'Fire, Fall & Restricted Area'}
                      </td>
                      <td className="px-4 py-3 text-xs whitespace-nowrap">
                        {isLive ? (
                          <span className="inline-flex items-center gap-1.5 text-emerald-700 font-semibold">
                            <span className="w-2 h-2 rounded-full bg-emerald-600" />
                            Live Now
                          </span>
                        ) : cam.running ? (
                          <span className="text-amber-700 font-medium">Connecting…</span>
                        ) : (
                          <span className="text-slate-500">
                            {cam.connection_status === 'CONFIGURED' ? 'Ready to Start' : 'Off'}
                          </span>
                        )}
                      </td>
                      <td className="px-5 py-3 whitespace-nowrap">
                        <StatusPill level={camStatus} small />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* 4. Recent Incidents */}
      <section className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Activity size={17} className="text-blue-600" aria-hidden="true" />
            <h2 className="text-base font-semibold text-slate-900">Recent Incidents</h2>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('incidents')}
            className="text-xs text-blue-600 font-medium hover:underline flex items-center gap-1"
          >
            View All Incidents <ChevronRight size={14} aria-hidden="true" />
          </button>
        </div>

        {loading ? (
          <div className="text-slate-500 text-center py-10 text-sm">Loading recent incidents…</div>
        ) : recent.length === 0 ? (
          <div className="text-center py-10 px-4">
            <CheckCircle size={28} className="text-emerald-600 mx-auto mb-2" aria-hidden="true" />
            <p className="text-slate-800 font-medium text-sm">No incidents recorded yet.</p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-xs font-semibold text-slate-600">
                  <th className="px-5 py-3">Snapshot</th>
                  <th className="px-4 py-3">Event Type</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3">Camera</th>
                  <th className="px-4 py-3">Time</th>
                  <th className="px-5 py-3 text-right">Review</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-sm">
                {recent.map((inc) => {
                  const statusLevel = mapSeverityToStatus(inc.severity);
                  const hasThumb = Boolean(inc.thumbnail_path) && inc.thumbnail_exists !== false;
                  return (
                    <tr
                      key={inc.id}
                      onClick={() => onNavigate('incidents')}
                      className="hover:bg-slate-50 cursor-pointer transition-colors"
                    >
                      <td className="px-5 py-3 whitespace-nowrap">
                        {hasThumb ? (
                          <img
                            src={thumbnailUrl(inc.thumbnail_path)}
                            alt={`Snapshot for incident ${inc.id}`}
                            className="w-12 h-9 object-cover rounded-md border border-slate-200"
                            onError={(e) => { e.target.style.display = 'none'; }}
                          />
                        ) : (
                          <div className="w-12 h-9 bg-slate-100 rounded-md border border-slate-200 flex items-center justify-center" title="Evidence file no longer available">
                            <ImageOff size={14} className="text-slate-400" aria-hidden="true" />
                          </div>
                        )}
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap">
                        <ThreatBadge type={inc.threat_type} />
                      </td>
                      <td className="px-4 py-3 whitespace-nowrap">
                        <StatusPill level={statusLevel} small />
                      </td>
                      <td className="px-4 py-3 text-xs font-medium text-slate-800 whitespace-nowrap">
                        {inc.camera_name || 'Camera'}
                      </td>
                      <td className="px-4 py-3 text-xs text-slate-500 tabular-nums whitespace-nowrap">
                        <span className="inline-flex items-center gap-1">
                          <Clock size={12} aria-hidden="true" />
                          {formatDate(inc.created_at)}
                        </span>
                      </td>
                      <td className="px-5 py-3 text-right whitespace-nowrap text-xs">
                        {inc.acknowledged ? (
                          <span className="inline-flex items-center gap-1 text-emerald-700 font-medium">
                            <CheckCircle size={13} aria-hidden="true" /> Reviewed
                          </span>
                        ) : (
                          <span className="text-amber-800 font-semibold">Needs Review</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
