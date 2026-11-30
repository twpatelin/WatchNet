import { useState, useEffect, useRef } from 'react';
import {
  Shield, AlertTriangle, BarChart3, LogOut, Menu, X,
  Camera, ShieldAlert, Phone, CheckCircle, Loader2,
  FolderOpen, Settings
} from 'lucide-react';
import { useAuth } from './auth.jsx';
import LoginPage from './components/LoginPage.jsx';
import Dashboard from './components/Dashboard.jsx';
import IncidentList from './components/IncidentList.jsx';
import LiveMonitor from './components/LiveMonitor.jsx';
import EvidenceManager from './components/EvidenceManager.jsx';
import SettingsPage from './components/SettingsPage.jsx';
import * as API from './api.js';

// ---- Navigation tabs (Strictly limited to 5 core pages) ----
const NAV = [
  { id: 'dashboard', label: 'Dashboard',       icon: BarChart3     },
  { id: 'live',      label: 'Live Monitoring', icon: Camera        },
  { id: 'incidents', label: 'Incidents',       icon: AlertTriangle },
  { id: 'evidence',  label: 'Evidence',        icon: FolderOpen    },
  { id: 'settings',  label: 'Settings',        icon: Settings      },
];

function maskPhone(num) {
  if (!num) return '';
  if (num.length <= 4) return num;
  return `${num.slice(0, 3)} ••••••${num.slice(-4)}`;
}

export default function App() {
  const { user, loading } = useAuth();

  if (loading) {
    return (
      <div className="flex h-dvh items-center justify-center bg-white">
        <div className="flex flex-col items-center gap-3">
          <Shield size={40} className="text-blue-600 animate-pulse" aria-hidden="true" />
          <p className="text-slate-600 text-sm font-medium">Loading WatchNet…</p>
        </div>
      </div>
    );
  }
  if (!user) return <LoginPage />;
  return <MainApp />;
}

function MobileAlertDialog({ open, onClose, currentMobile, onSaved }) {
  const dialogRef = useRef(null);
  const [phoneInput, setPhoneInput] = useState(currentMobile || '');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);
  const [success, setSuccess] = useState(null);

  useEffect(() => {
    setPhoneInput(currentMobile || '');
    setError(null);
    setSuccess(null);
  }, [currentMobile, open]);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      dlg.showModal?.();
    } else if (!open && dlg.open) {
      dlg.close?.();
    }
  }, [open]);

  if (!open) return null;

  const handleSave = async (e) => {
    e.preventDefault();
    setSaving(true);
    setError(null);
    setSuccess(null);
    try {
      const res = await API.updateMobileNumber(phoneInput.trim());
      onSaved?.(res.user);
      setSuccess(res.message || 'Alert mobile number saved.');
      setTimeout(() => {
        onClose();
      }, 800);
    } catch (err) {
      setError(err?.response?.data?.detail || 'Failed to update mobile number.');
    } finally {
      setSaving(false);
    }
  };

  const handleClear = async () => {
    setSaving(true);
    setError(null);
    try {
      const res = await API.updateMobileNumber('');
      setPhoneInput('');
      onSaved?.(res.user);
      onClose();
    } catch (err) {
      setError(err?.response?.data?.detail || 'Failed to remove mobile number.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      onClose={onClose}
      aria-labelledby="sms-phone-dialog-title"
      className="rounded-2xl border border-slate-200 bg-white text-slate-900 p-0 shadow-xl w-full max-w-md backdrop:bg-slate-900/40"
    >
      <div className="flex items-center justify-between px-5 py-4 border-b border-slate-200">
        <div className="flex items-center gap-2">
          <Phone size={18} className="text-blue-600" aria-hidden="true" />
          <h2 id="sms-phone-dialog-title" className="text-base font-semibold text-slate-900">
            Critical SMS Alert Number
          </h2>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close modal"
          className="p-1.5 rounded-lg text-slate-500 hover:text-slate-800 hover:bg-slate-100"
        >
          <X size={18} aria-hidden="true" />
        </button>
      </div>

      <form onSubmit={handleSave} className="p-5 space-y-4">
        <p className="text-xs text-slate-600 leading-relaxed bg-slate-50 border border-slate-200 rounded-lg p-3">
          SMS alerts are dispatched <strong>ONLY when a CRITICAL threat is detected</strong>. Normal and Warning events will never trigger an SMS.
        </p>

        {error && (
          <div role="alert" className="bg-red-50 border border-red-200 text-red-800 rounded-lg px-3.5 py-2.5 text-xs font-medium">
            {error}
          </div>
        )}
        {success && (
          <div role="status" className="bg-emerald-50 border border-emerald-200 text-emerald-800 rounded-lg px-3.5 py-2.5 text-xs font-medium flex items-center gap-1.5">
            <CheckCircle size={14} aria-hidden="true" />
            {success}
          </div>
        )}

        <div>
          <label htmlFor="profile-mobile-input" className="block text-sm font-medium text-slate-800 mb-1">
            Registered Mobile Number
          </label>
          <input
            id="profile-mobile-input"
            type="tel"
            inputMode="tel"
            autoComplete="tel"
            value={phoneInput}
            onChange={(e) => setPhoneInput(e.target.value)}
            placeholder="e.g. 9876543210 or +919876543210"
            aria-describedby="profile-mobile-help"
            className="w-full bg-white border border-slate-300 text-slate-900 rounded-lg px-3.5 py-2.5 text-sm focus:outline-none focus:border-blue-600"
          />
          <p id="profile-mobile-help" className="text-xs text-slate-500 mt-1">
            Enter a 10-digit Indian mobile number or international +country number. Leave empty to opt out.
          </p>
        </div>

        <div className="flex items-center justify-between gap-2 pt-2 border-t border-slate-100">
          {currentMobile ? (
            <button
              type="button"
              onClick={handleClear}
              disabled={saving}
              className="text-xs text-red-700 hover:underline font-medium px-2 py-1.5"
            >
              Remove Number
            </button>
          ) : (
            <span />
          )}
          <div className="flex items-center gap-2">
            <button type="button" onClick={onClose} className="btn-secondary text-xs px-3.5 py-2">
              Cancel
            </button>
            <button type="submit" disabled={saving} className="btn-primary text-xs px-4 py-2 flex items-center gap-1.5">
              {saving && <Loader2 size={13} className="animate-spin" aria-hidden="true" />}
              Save Number
            </button>
          </div>
        </div>
      </form>
    </dialog>
  );
}

function MainApp() {
  const { user, logout, refreshUser } = useAuth();
  const [tab, setTab] = useState('dashboard');
  const [mobileOpen, setMobileOpen] = useState(false);
  const [unacknowledged, setUnacknowledged] = useState(0);
  const [phoneModalOpen, setPhoneModalOpen] = useState(false);

  // Sync user profile (including mobile_number) on initial mount
  useEffect(() => {
    API.getMe()
      .then((me) => {
        if (me && me.id) refreshUser(me);
      })
      .catch(() => {});
  }, []);

  // Poll unacknowledged count every 10s for the alert badge
  useEffect(() => {
    const poll = async () => {
      try {
        const stats = await API.getStats();
        setUnacknowledged(stats.unacknowledged || 0);
      } catch { /* backend may not be up yet */ }
    };
    poll();
    const interval = setInterval(poll, 10000);
    return () => clearInterval(interval);
  }, []);

  const roleBadge = {
    admin:    'bg-red-50 text-red-800 border border-red-200',
    operator: 'bg-blue-50 text-blue-800 border border-blue-200',
    viewer:   'bg-slate-100 text-slate-700 border border-slate-200',
  }[user.role] || 'bg-slate-100 text-slate-700 border border-slate-200';

  return (
    <div className="min-h-dvh bg-white text-slate-900 flex flex-col">
      {/* ---- Top navbar ---- */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30 shadow-sm">
        <div className="max-w-screen-xl mx-auto px-4 sm:px-6 flex items-center gap-4 h-16">
          {/* Logo */}
          <div className="flex items-center gap-2.5 flex-shrink-0">
            <div className="w-8 h-8 rounded-lg bg-blue-50 border border-blue-200 flex items-center justify-center">
              <ShieldAlert size={18} className="text-blue-600" aria-hidden="true" />
            </div>
            <span className="font-bold text-lg tracking-tight text-slate-900">
              Watch<span className="text-blue-600">Net</span>
            </span>
          </div>

          {/* Desktop nav */}
          <nav aria-label="Primary" className="hidden md:flex ml-4 gap-1.5">
            {NAV.map(({ id, label, icon: Icon }) => {
              const isCurrent = tab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setTab(id)}
                  aria-current={isCurrent ? 'page' : undefined}
                  className={`relative flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-sm font-medium transition-colors ${
                    isCurrent
                      ? 'bg-blue-50 text-blue-700 border border-blue-200 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100 border border-transparent'
                  }`}
                >
                  <Icon size={16} aria-hidden="true" />
                  {label}
                  {id === 'incidents' && unacknowledged > 0 && (
                    <span className="ml-1 bg-red-600 text-white text-xs font-semibold rounded-full px-1.5 py-0.5 leading-none tabular-nums">
                      {unacknowledged}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          <div className="flex-1" />

          {/* User SMS phone alert status + info + logout */}
          <div className="hidden md:flex items-center gap-3">
            <button
              type="button"
              onClick={() => setPhoneModalOpen(true)}
              className={`flex items-center gap-1.5 text-xs font-medium px-2.5 py-1.5 rounded-lg border transition-colors ${
                user.mobile_number
                  ? 'bg-emerald-50 text-emerald-800 border-emerald-200 hover:bg-emerald-100'
                  : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
              }`}
              title="Configure mobile number for CRITICAL SMS alerts"
            >
              <Phone size={13} aria-hidden="true" />
              <span>{user.mobile_number ? maskPhone(user.mobile_number) : 'Add SMS Phone'}</span>
            </button>

            <span className={`text-[11px] font-semibold px-2.5 py-0.5 rounded-full ${roleBadge}`}>
              {user.role.toUpperCase()}
            </span>
            <span className="text-slate-700 text-sm font-medium">{user.name}</span>
            <button
              type="button"
              onClick={logout}
              className="flex items-center gap-1 text-slate-500 hover:text-red-700 hover:bg-red-50 p-1.5 rounded-lg transition-colors"
              aria-label="Log out"
              title="Log out"
            >
              <LogOut size={16} aria-hidden="true" />
            </button>
          </div>

          {/* Mobile menu button */}
          <button
            type="button"
            className="md:hidden text-slate-600 hover:text-slate-900 p-2 rounded-lg ml-auto"
            aria-expanded={mobileOpen}
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            onClick={() => setMobileOpen(!mobileOpen)}
          >
            {mobileOpen ? <X size={22} aria-hidden="true" /> : <Menu size={22} aria-hidden="true" />}
          </button>
        </div>

        {/* Mobile nav drawer */}
        {mobileOpen && (
          <nav aria-label="Mobile Navigation" className="md:hidden border-t border-slate-200 bg-white px-4 py-3 space-y-1.5">
            {NAV.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => { setTab(id); setMobileOpen(false); }}
                aria-current={tab === id ? 'page' : undefined}
                className={`w-full flex items-center gap-2 px-3 py-2.5 rounded-lg text-sm font-medium ${
                  tab === id ? 'bg-blue-50 text-blue-700 border border-blue-200' : 'text-slate-700 hover:bg-slate-50'
                }`}
              >
                <Icon size={16} aria-hidden="true" />
                {label}
                {id === 'incidents' && unacknowledged > 0 && (
                  <span className="ml-auto bg-red-600 text-white text-xs rounded-full px-1.5 py-0.5 tabular-nums">
                    {unacknowledged}
                  </span>
                )}
              </button>
            ))}
            <button
              type="button"
              onClick={() => { setPhoneModalOpen(true); setMobileOpen(false); }}
              className="w-full flex items-center gap-2 px-3 py-2.5 rounded-lg text-sm text-slate-700 hover:bg-slate-50"
            >
              <Phone size={16} aria-hidden="true" />
              SMS Alert Phone: {user.mobile_number ? maskPhone(user.mobile_number) : 'Not set'}
            </button>
            <button
              type="button"
              onClick={logout}
              className="w-full flex items-center gap-2 px-3 py-2.5 text-red-700 hover:bg-red-50 rounded-lg text-sm font-medium"
            >
              <LogOut size={16} aria-hidden="true" /> Log out ({user.name})
            </button>
          </nav>
        )}
      </header>

      {/* ---- Main content ---- */}
      <main className="flex-1 max-w-screen-xl mx-auto w-full px-4 sm:px-6 py-6 bg-white">
        {tab === 'dashboard' && (
          <Dashboard
            onNavigate={setTab}
            onConfigurePhone={() => setPhoneModalOpen(true)}
          />
        )}
        {tab === 'live'      && <LiveMonitor />}
        {tab === 'incidents' && <IncidentList />}
        {tab === 'evidence'  && <EvidenceManager />}
        {tab === 'settings'  && <SettingsPage />}
      </main>

      {/* ---- Footer ---- */}
      <footer className="border-t border-slate-200 bg-slate-50 text-slate-600 text-xs text-center py-3.5 px-4">
        WatchNet — Intelligent Video Surveillance &amp; Threat Detection System &nbsp;|&nbsp;
        B.E. Computer Science &amp; Engineering Major Project
      </footer>

      <MobileAlertDialog
        open={phoneModalOpen}
        onClose={() => setPhoneModalOpen(false)}
        currentMobile={user.mobile_number || ''}
        onSaved={(updatedUser) => {
          refreshUser(updatedUser);
        }}
      />
    </div>
  );
}
