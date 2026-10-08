import { useState, useEffect, useCallback } from 'react';
import {
  Shield, Video, AlertTriangle, BarChart3, LogOut, Menu, X,
  Camera, Activity, Eye, ShieldAlert
} from 'lucide-react';
import { useAuth, isOperator } from './auth.jsx';
import LoginPage from './components/LoginPage.jsx';
import Dashboard from './components/Dashboard.jsx';
import VideoManager from './components/VideoManager.jsx';
import IncidentList from './components/IncidentList.jsx';
import LiveMonitor from './components/LiveMonitor.jsx';
import * as API from './api.js';

// ---- Navigation tabs ----
const NAV = [
  { id: 'dashboard', label: 'Dashboard',  icon: BarChart3  },
  { id: 'live',      label: 'Live',       icon: Camera     },
  { id: 'videos',    label: 'Videos',     icon: Video      },
  { id: 'incidents', label: 'Incidents',  icon: AlertTriangle },
];

export default function App() {
  const { user, loading } = useAuth();

  if (loading) {
    return (
      <div className="flex h-screen items-center justify-center bg-bg">
        <div className="flex flex-col items-center gap-3">
          <Shield size={40} className="text-accent animate-pulse" />
          <p className="text-slate-400 text-sm">Loading WatchNet…</p>
        </div>
      </div>
    );
  }
  if (!user) return <LoginPage />;
  return <MainApp />;
}

function MainApp() {
  const { user, logout } = useAuth();
  const [tab, setTab] = useState('dashboard');
  const [mobileOpen, setMobileOpen] = useState(false);
  const [unacknowledged, setUnacknowledged] = useState(0);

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
    admin:    'bg-red-700 text-red-100',
    operator: 'bg-blue-700 text-blue-100',
    viewer:   'bg-slate-600 text-slate-200',
  }[user.role] || 'bg-slate-600 text-slate-200';

  return (
    <div className="min-h-screen bg-bg flex flex-col">
      {/* ---- Top navbar ---- */}
      <header className="bg-surface border-b border-slate-700 sticky top-0 z-30">
        <div className="max-w-screen-xl mx-auto px-4 flex items-center gap-3 h-14">
          {/* Logo */}
          <div className="flex items-center gap-2 flex-shrink-0">
            <ShieldAlert size={22} className="text-accent" />
            <span className="font-bold text-lg tracking-tight text-white">
              Watch<span className="text-accent">Net</span>
            </span>
          </div>

          {/* Desktop nav */}
          <nav className="hidden md:flex ml-4 gap-1">
            {NAV.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`relative flex items-center gap-1.5 px-3 py-1.5 rounded text-sm font-medium transition-colors ${
                  tab === id
                    ? 'bg-accent text-white'
                    : 'text-slate-400 hover:text-white hover:bg-slate-700'
                }`}
              >
                <Icon size={15} />
                {label}
                {id === 'incidents' && unacknowledged > 0 && (
                  <span className="ml-1 bg-red-500 text-white text-xs rounded-full px-1.5 py-0.5 leading-none pulse-alert">
                    {unacknowledged}
                  </span>
                )}
              </button>
            ))}
          </nav>

          <div className="flex-1" />

          {/* User info + logout */}
          <div className="hidden md:flex items-center gap-3">
            <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${roleBadge}`}>
              {user.role.toUpperCase()}
            </span>
            <span className="text-slate-400 text-sm">{user.name}</span>
            <button
              onClick={logout}
              className="flex items-center gap-1 text-slate-400 hover:text-red-400 text-sm"
              title="Log out"
            >
              <LogOut size={16} />
            </button>
          </div>

          {/* Mobile menu button */}
          <button
            className="md:hidden text-slate-400 ml-auto"
            onClick={() => setMobileOpen(!mobileOpen)}
          >
            {mobileOpen ? <X size={22} /> : <Menu size={22} />}
          </button>
        </div>

        {/* Mobile nav drawer */}
        {mobileOpen && (
          <div className="md:hidden border-t border-slate-700 bg-surface px-4 py-3 space-y-1">
            {NAV.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => { setTab(id); setMobileOpen(false); }}
                className={`w-full flex items-center gap-2 px-3 py-2 rounded text-sm ${
                  tab === id ? 'bg-accent text-white' : 'text-slate-400'
                }`}
              >
                <Icon size={15} />
                {label}
                {id === 'incidents' && unacknowledged > 0 && (
                  <span className="ml-auto bg-red-500 text-white text-xs rounded-full px-1.5">
                    {unacknowledged}
                  </span>
                )}
              </button>
            ))}
            <button
              onClick={logout}
              className="w-full flex items-center gap-2 px-3 py-2 text-red-400 text-sm mt-2"
            >
              <LogOut size={15} /> Log out ({user.name})
            </button>
          </div>
        )}
      </header>

      {/* ---- Main content ---- */}
      <main className="flex-1 max-w-screen-xl mx-auto w-full px-4 py-6">
        {tab === 'dashboard' && <Dashboard onNavigate={setTab} />}
        {tab === 'live'      && <LiveMonitor />}
        {tab === 'videos'    && <VideoManager />}
        {tab === 'incidents' && <IncidentList />}
      </main>

      {/* ---- Footer ---- */}
      <footer className="border-t border-slate-800 text-slate-500 text-xs text-center py-3">
        WatchNet — Intelligent Video Surveillance &amp; Threat Detection System &nbsp;|&nbsp;
        B.E. Computer Science &amp; Engineering Major Project
      </footer>
    </div>
  );
}
