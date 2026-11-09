import { useState, useEffect, useCallback } from 'react';
import {
  FolderOpen, Trash2, RefreshCw, Image as ImgIcon, Video,
  AlertTriangle, CheckCircle, X, Loader2, HardDrive, Camera,
  Clock, ShieldAlert, CheckSquare, Square
} from 'lucide-react';
import * as API from '../api.js';
import { useAuth, isOperator } from '../auth.jsx';
import { ThreatBadge, SeverityBadge } from './Dashboard.jsx';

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

function formatSize(bytes) {
  if (!bytes) return '0 KB';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function PreviewModal({ item, onClose }) {
  if (!item) return null;
  const fileSrc = API.evidenceFileUrl(item.rel_path);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/55 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="ev-preview-title"
        className="bg-white border border-slate-200 rounded-2xl max-w-3xl w-full shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-200">
          <div className="flex items-center gap-2 flex-wrap">
            {item.media_type === 'video' ? (
              <Video size={18} className="text-blue-600" aria-hidden="true" />
            ) : (
              <ImgIcon size={18} className="text-blue-600" aria-hidden="true" />
            )}
            <h3 id="ev-preview-title" className="text-slate-900 font-semibold text-base truncate max-w-sm">
              {item.filename}
            </h3>
            <ThreatBadge type={item.threat_type} />
            <SeverityBadge sev={item.severity} />
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close evidence preview"
            className="text-slate-500 hover:text-slate-900 hover:bg-slate-100 p-1.5 rounded-lg"
          >
            <X size={20} aria-hidden="true" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          <div className="bg-slate-950 rounded-xl overflow-hidden border border-slate-200 flex items-center justify-center min-h-[260px] max-h-[460px]">
            {item.media_type === 'video' ? (
              <video
                src={fileSrc}
                controls
                autoPlay
                playsInline
                className="w-full max-h-[440px] object-contain"
              />
            ) : (
              <img
                src={fileSrc}
                alt={item.filename}
                className="w-full max-h-[440px] object-contain"
              />
            )}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <div className="text-slate-500">Camera</div>
              <div className="text-slate-900 font-semibold mt-0.5 truncate">{item.camera_name || '—'}</div>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <div className="text-slate-500">Incident Record</div>
              <div className="text-slate-900 font-semibold mt-0.5">
                {item.incident_id ? `#${item.incident_id}` : 'Snapshot Only'}
              </div>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <div className="text-slate-500">Date &amp; Time</div>
              <div className="text-slate-900 font-semibold mt-0.5">{formatDate(item.created_at)}</div>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <div className="text-slate-500">File Size</div>
              <div className="text-slate-900 font-semibold mt-0.5">{formatSize(item.size_bytes)}</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function ConfirmDeleteModal({ state, busy, onCancel, onConfirm }) {
  if (!state) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/50 backdrop-blur-xs"
      onClick={busy ? undefined : onCancel}
    >
      <div
        role="alertdialog"
        aria-modal="true"
        aria-labelledby="confirm-del-title"
        className="bg-white border border-slate-200 rounded-2xl max-w-md w-full p-6 shadow-2xl space-y-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start gap-3">
          <div className="w-10 h-10 rounded-xl bg-red-50 border border-red-200 flex items-center justify-center flex-shrink-0">
            <AlertTriangle size={20} className="text-red-600" aria-hidden="true" />
          </div>
          <div>
            <h3 id="confirm-del-title" className="text-base font-bold text-slate-900">
              {state.mode === 'all' ? 'Delete All Evidence Files?' : 'Confirm Evidence Deletion'}
            </h3>
            <p className="text-sm text-slate-600 mt-1 leading-relaxed">
              {state.mode === 'all' ? (
                <>
                  This will delete <strong>all {state.count} evidence file(s)</strong> (
                  {formatSize(state.bytes)}) from active storage.
                </>
              ) : (
                <>
                  You are about to delete <strong>{state.count} selected evidence file(s)</strong> (
                  {formatSize(state.bytes)}) from active storage.
                </>
              )}
            </p>
            <p className="text-xs text-slate-500 mt-2 bg-slate-50 border border-slate-200 rounded-lg p-2.5">
              Incident logs, timestamps, camera settings, and AI models will be safely preserved in the database.
            </p>
          </div>
        </div>

        <div className="flex items-center justify-end gap-2 pt-2 border-t border-slate-100">
          <button
            type="button"
            disabled={busy}
            onClick={onCancel}
            className="btn-secondary text-sm px-4 py-2"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={onConfirm}
            className="bg-red-600 hover:bg-red-700 text-white font-semibold text-sm px-4 py-2 rounded-lg flex items-center gap-1.5 shadow-sm disabled:opacity-60"
          >
            {busy ? <Loader2 size={14} className="animate-spin" /> : <Trash2 size={14} />}
            {busy ? 'Deleting…' : `Delete ${state.count} File${state.count === 1 ? '' : 's'}`}
          </button>
        </div>
      </div>
    </div>
  );
}

export default function EvidenceManager() {
  const { user } = useAuth();
  const canDelete = isOperator(user);

  const [items, setItems] = useState([]);
  const [storage, setStorage] = useState(null);
  const [incidentsPreserved, setIncidentsPreserved] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [mediaFilter, setMediaFilter] = useState(''); // '' | 'image' | 'video'
  const [includeRaw, setIncludeRaw] = useState(false);
  const [selectedPaths, setSelectedPaths] = useState(new Set());
  const [previewItem, setPreviewItem] = useState(null);
  const [confirmState, setConfirmState] = useState(null);
  const [deleting, setDeleting] = useState(false);
  const [bannerMsg, setBannerMsg] = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = { include_raw: includeRaw };
      if (mediaFilter) params.media_type = mediaFilter;
      const data = await API.listEvidence(params);
      setItems(data.items || []);
      setStorage(data.storage || null);
      setIncidentsPreserved(data.incidents_preserved || 0);
      setSelectedPaths((prev) => {
        const currentSet = new Set((data.items || []).map((i) => i.rel_path));
        return new Set([...prev].filter((p) => currentSet.has(p)));
      });
    } catch (err) {
      setError(err?.response?.data?.detail || 'Failed to load evidence files.');
    } finally {
      setLoading(false);
    }
  }, [mediaFilter, includeRaw]);

  useEffect(() => {
    load();
  }, [load]);

  const toggleSelect = (relPath) => {
    setSelectedPaths((prev) => {
      const next = new Set(prev);
      if (next.has(relPath)) next.delete(relPath);
      else next.add(relPath);
      return next;
    });
  };

  const toggleSelectAll = () => {
    if (selectedPaths.size === items.length && items.length > 0) {
      setSelectedPaths(new Set());
    } else {
      setSelectedPaths(new Set(items.map((i) => i.rel_path)));
    }
  };

  const requestDeleteSingle = (item) => {
    setConfirmState({
      mode: 'selected',
      paths: [item.rel_path],
      count: 1,
      bytes: item.size_bytes || 0,
    });
  };

  const requestDeleteSelected = () => {
    const paths = [...selectedPaths];
    if (paths.length === 0) return;
    const totalBytes = items
      .filter((i) => selectedPaths.has(i.rel_path))
      .reduce((acc, i) => acc + (i.size_bytes || 0), 0);
    setConfirmState({
      mode: 'selected',
      paths,
      count: paths.length,
      bytes: totalBytes,
    });
  };

  const requestDeleteAll = () => {
    const totalFiles = storage?.total_files ?? items.length;
    const totalBytes = storage?.total_bytes ?? items.reduce((a, b) => a + (b.size_bytes || 0), 0);
    if (totalFiles === 0) return;
    setConfirmState({
      mode: 'all',
      paths: [],
      count: totalFiles,
      bytes: totalBytes,
    });
  };

  const executeDelete = async () => {
    if (!confirmState) return;
    setDeleting(true);
    setBannerMsg(null);
    try {
      const res =
        confirmState.mode === 'all'
          ? await API.deleteAllEvidence()
          : await API.deleteEvidence(confirmState.paths);
      setBannerMsg(
        `Deleted ${res.deleted_count} file(s) and freed ${formatSize(res.freed_bytes)}. Incident records remain preserved.`
      );
      setSelectedPaths(new Set());
      setConfirmState(null);
      await load();
    } catch (err) {
      setError(err?.response?.data?.detail || 'Failed to delete evidence files.');
      setConfirmState(null);
    } finally {
      setDeleting(false);
    }
  };

  const allSelected = items.length > 0 && selectedPaths.size === items.length;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Evidence Storage
          </h1>
          <p className="text-slate-600 text-sm mt-0.5">
            Preview saved alert snapshots and video clips, or free space safely without removing incident logs.
          </p>
        </div>

        <button
          type="button"
          onClick={load}
          disabled={loading}
          className="btn-secondary flex items-center gap-1.5 text-sm px-3.5 py-2"
        >
          <RefreshCw size={14} className={loading ? 'animate-spin' : ''} aria-hidden="true" />
          Refresh
        </button>
      </div>

      {/* Storage Overview Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm flex items-center gap-3.5">
          <div className="w-10 h-10 rounded-xl bg-blue-50 border border-blue-200 flex items-center justify-center text-blue-600">
            <HardDrive size={20} aria-hidden="true" />
          </div>
          <div>
            <div className="text-xs font-medium text-slate-500">Active Storage Used</div>
            <div className="text-xl font-bold text-slate-900 tabular-nums">
              {storage ? `${storage.total_mb} MB` : '0 MB'}
            </div>
            <div className="text-[11px] text-slate-500">
              {storage?.total_files ?? 0} total file(s) ({storage?.image_files ?? 0} images, {storage?.video_files ?? 0} videos)
            </div>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm flex items-center gap-3.5">
          <div className="w-10 h-10 rounded-xl bg-emerald-50 border border-emerald-200 flex items-center justify-center text-emerald-700">
            <CheckCircle size={20} aria-hidden="true" />
          </div>
          <div>
            <div className="text-xs font-medium text-slate-500">Incident History Preserved</div>
            <div className="text-xl font-bold text-slate-900 tabular-nums">
              {incidentsPreserved} record(s)
            </div>
            <div className="text-[11px] text-slate-500">
              Safe cleanup never removes database history
            </div>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm flex items-center gap-3.5">
          <div className="w-10 h-10 rounded-xl bg-slate-100 border border-slate-200 flex items-center justify-center text-slate-700">
            <ShieldAlert size={20} aria-hidden="true" />
          </div>
          <div>
            <div className="text-xs font-medium text-slate-500">Protected Files</div>
            <div className="text-sm font-semibold text-slate-900 mt-0.5">
              AI Models, DB &amp; Code Protected
            </div>
            <div className="text-[11px] text-slate-500">
              Only alert snapshots &amp; clips can be deleted
            </div>
          </div>
        </div>
      </div>

      {bannerMsg && (
        <div role="status" className="bg-emerald-50 border border-emerald-200 text-emerald-900 rounded-xl px-4 py-3 text-sm font-medium flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <CheckCircle size={16} className="text-emerald-700 flex-shrink-0" />
            <span>{bannerMsg}</span>
          </div>
          <button type="button" onClick={() => setBannerMsg(null)} className="text-emerald-700 hover:text-emerald-950 p-1">
            <X size={15} />
          </button>
        </div>
      )}

      {error && (
        <div role="alert" className="bg-red-50 border border-red-200 text-red-800 rounded-xl px-4 py-3 text-sm font-medium">
          {error}
        </div>
      )}

      {/* Action & Filter Toolbar */}
      <div className="bg-slate-50 border border-slate-200 rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="bg-white border border-slate-200 rounded-lg p-1 flex items-center gap-1 text-xs">
            {[
              { id: '', label: 'All Evidence' },
              { id: 'image', label: 'Images' },
              { id: 'video', label: 'Videos' },
            ].map((opt) => (
              <button
                key={opt.id || 'all'}
                type="button"
                onClick={() => setMediaFilter(opt.id)}
                className={`px-3 py-1 rounded-md font-medium transition-colors ${
                  mediaFilter === opt.id
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <label className="flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer bg-white border border-slate-200 px-3 py-1.5 rounded-lg">
            <input
              type="checkbox"
              checked={includeRaw}
              onChange={(e) => setIncludeRaw(e.target.checked)}
              className="rounded border-slate-300"
            />
            Show Raw Frames
          </label>
        </div>

        {canDelete && (
          <div className="flex flex-wrap items-center gap-2">
            {items.length > 0 && (
              <button
                type="button"
                onClick={toggleSelectAll}
                className="btn-secondary text-xs px-3 py-1.5 flex items-center gap-1.5"
              >
                {allSelected ? <CheckSquare size={14} className="text-blue-600" /> : <Square size={14} />}
                {allSelected ? 'Unselect All' : 'Select All'}
              </button>
            )}

            <button
              type="button"
              disabled={selectedPaths.size === 0}
              onClick={requestDeleteSelected}
              className="bg-white hover:bg-red-50 text-red-700 border border-red-300 disabled:opacity-40 disabled:cursor-not-allowed text-xs font-semibold px-3 py-1.5 rounded-lg flex items-center gap-1.5 transition-colors"
            >
              <Trash2 size={13} />
              Delete Selected ({selectedPaths.size})
            </button>

            <button
              type="button"
              disabled={(storage?.total_files ?? 0) === 0}
              onClick={requestDeleteAll}
              className="bg-red-600 hover:bg-red-700 text-white disabled:opacity-40 disabled:cursor-not-allowed text-xs font-semibold px-3.5 py-1.5 rounded-lg flex items-center gap-1.5 transition-colors shadow-xs"
            >
              <Trash2 size={13} />
              Delete All Evidence
            </button>
          </div>
        )}
      </div>

      {/* Evidence Grid */}
      {loading ? (
        <div className="bg-white border border-slate-200 rounded-xl py-16 text-center">
          <Loader2 size={28} className="text-blue-600 animate-spin mx-auto mb-2" />
          <p className="text-slate-600 text-sm">Loading active evidence files…</p>
        </div>
      ) : items.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-xl py-16 px-4 text-center">
          <FolderOpen size={36} className="text-slate-400 mx-auto mb-2.5" aria-hidden="true" />
          <h2 className="text-base font-semibold text-slate-900">Active Evidence Folder Is Clean</h2>
          <p className="text-slate-500 text-sm mt-1 max-w-md mx-auto">
            No unnecessary evidence images or video clips are currently stored on disk. New alerts captured during live monitoring will appear here automatically.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {items.map((item) => {
            const isSelected = selectedPaths.has(item.rel_path);
            const previewSrc = API.evidenceFileUrl(
              item.media_type === 'image' ? (item.thumbnail_path || item.rel_path) : item.thumbnail_path
            );

            return (
              <div
                key={item.rel_path}
                className={`bg-white rounded-xl border overflow-hidden shadow-sm transition-all flex flex-col ${
                  isSelected ? 'border-blue-500 ring-2 ring-blue-100' : 'border-slate-200'
                }`}
              >
                {/* Preview Area */}
                <div
                  onClick={() => setPreviewItem(item)}
                  className="relative aspect-video bg-slate-900 cursor-pointer group overflow-hidden flex items-center justify-center"
                >
                  {previewSrc ? (
                    <img
                      src={previewSrc}
                      alt={item.filename}
                      className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-200"
                    />
                  ) : (
                    <div className="flex flex-col items-center gap-1 text-slate-300">
                      <Video size={28} />
                      <span className="text-xs font-medium">Video Clip (Click to Play)</span>
                    </div>
                  )}

                  {item.media_type === 'video' && (
                    <span className="absolute bottom-2 left-2 bg-slate-900/80 text-white text-[10px] font-semibold px-2 py-0.5 rounded flex items-center gap-1">
                      <Video size={11} /> VIDEO
                    </span>
                  )}

                  <span className="absolute bottom-2 right-2 bg-slate-900/80 text-white text-[10px] font-medium px-2 py-0.5 rounded tabular-nums">
                    {formatSize(item.size_bytes)}
                  </span>

                  {canDelete && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        toggleSelect(item.rel_path);
                      }}
                      aria-label={isSelected ? `Unselect ${item.filename}` : `Select ${item.filename}`}
                      className={`absolute top-2 left-2 w-7 h-7 rounded-lg border flex items-center justify-center shadow-sm transition-colors ${
                        isSelected
                          ? 'bg-blue-600 border-blue-600 text-white'
                          : 'bg-white/95 border-slate-300 text-slate-700 hover:bg-white'
                      }`}
                    >
                      {isSelected ? <CheckSquare size={15} /> : <Square size={15} />}
                    </button>
                  )}
                </div>

                {/* Details */}
                <div className="p-3.5 flex-1 flex flex-col justify-between gap-3">
                  <div className="space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-800 truncate">
                        {item.threat_label}
                      </span>
                      <SeverityBadge sev={item.severity} />
                    </div>

                    <div className="text-xs text-slate-600 space-y-1">
                      <div className="flex items-center gap-1.5 truncate">
                        <Camera size={12} className="text-slate-400 shrink-0" />
                        <span className="truncate font-medium text-slate-700">{item.camera_name}</span>
                        {item.incident_id && (
                          <span className="text-slate-400 ml-auto font-mono">#{item.incident_id}</span>
                        )}
                      </div>
                      <div className="flex items-center gap-1.5 text-slate-500">
                        <Clock size={12} className="text-slate-400 shrink-0" />
                        <span>{formatDate(item.created_at)}</span>
                      </div>
                    </div>
                  </div>

                  <div className="pt-2.5 border-t border-slate-100 flex items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => setPreviewItem(item)}
                      className="text-xs font-medium text-blue-600 hover:underline"
                    >
                      Preview
                    </button>

                    {canDelete && (
                      <button
                        type="button"
                        onClick={() => requestDeleteSingle(item)}
                        className="text-xs font-medium text-red-700 hover:bg-red-50 px-2 py-1 rounded flex items-center gap-1 transition-colors"
                      >
                        <Trash2 size={12} />
                        Delete
                      </button>
                    )}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      <PreviewModal item={previewItem} onClose={() => setPreviewItem(null)} />
      <ConfirmDeleteModal
        state={confirmState}
        busy={deleting}
        onCancel={() => setConfirmState(null)}
        onConfirm={executeDelete}
      />
    </div>
  );
}
