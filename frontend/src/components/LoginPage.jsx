import { useState } from 'react';
import { ShieldAlert, LogIn, UserPlus, Eye, EyeOff, Loader2, Phone } from 'lucide-react';
import { useAuth } from '../auth.jsx';
import * as API from '../api.js';

export default function LoginPage() {
  const { login } = useAuth();
  const [mode, setMode] = useState('login'); // 'login' | 'register'
  const [form, setForm] = useState({ name: '', email: '', mobile: '', password: '' });
  const [showPwd, setShowPwd] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [success, setSuccess] = useState(null);

  const upd = (k) => (e) => setForm({ ...form, [k]: e.target.value });

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setSuccess(null);
    try {
      if (mode === 'login') {
        await login(form.email, form.password);
      } else {
        await API.register(form.name, form.email, form.password, form.mobile);
        setSuccess('Account created! You can now sign in.');
        setMode('login');
        setForm({ ...form, name: '', mobile: '' });
      }
    } catch (err) {
      setError(err?.response?.data?.detail || err.message || 'Something went wrong.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-dvh bg-slate-50 flex flex-col items-center justify-center px-4 py-8">
      {/* Brand header */}
      <div className="flex items-center gap-3 mb-7">
        <div className="w-12 h-12 rounded-xl bg-blue-50 border border-blue-200 flex items-center justify-center shadow-sm">
          <ShieldAlert size={28} className="text-blue-600" aria-hidden="true" />
        </div>
        <div>
          <h1 className="text-3xl font-bold tracking-tight text-slate-900">
            Watch<span className="text-blue-600">Net</span>
          </h1>
          <p className="text-slate-600 text-sm">
            Intelligent Video Surveillance &amp; Threat Detection
          </p>
        </div>
      </div>

      {/* Authentication Card */}
      <div className="bg-white border border-slate-200 rounded-2xl p-7 sm:p-8 w-full max-w-md shadow-sm">
        <h2 className="text-xl font-semibold text-slate-900 mb-1">
          {mode === 'login' ? 'Sign in to WatchNet' : 'Create account'}
        </h2>
        <p className="text-xs text-slate-600 mb-6">
          {mode === 'login'
            ? 'Access live surveillance feeds, threat status, and incident logs.'
            : 'Register an account and optional mobile number for CRITICAL threat SMS alerts.'}
        </p>

        {error && (
          <div
            role="alert"
            className="mb-4 bg-red-50 border border-red-200 text-red-800 rounded-lg px-4 py-3 text-sm font-medium"
          >
            {error}
          </div>
        )}
        {success && (
          <div
            role="status"
            className="mb-4 bg-emerald-50 border border-emerald-200 text-emerald-800 rounded-lg px-4 py-3 text-sm font-medium"
          >
            {success}
          </div>
        )}

        <form onSubmit={submit} className="space-y-4">
          {mode === 'register' && (
            <>
              <div>
                <label htmlFor="auth-name" className="block text-sm font-medium text-slate-700 mb-1">
                  Full Name
                </label>
                <input
                  id="auth-name"
                  name="name"
                  type="text"
                  value={form.name}
                  onChange={upd('name')}
                  required
                  autoComplete="name"
                  placeholder="Your full name"
                  className="w-full bg-white border border-slate-300 text-slate-900 rounded-lg px-3.5 py-2.5 text-sm focus:outline-none focus:border-blue-600"
                />
              </div>

              <div>
                <label htmlFor="auth-mobile" className="block text-sm font-medium text-slate-700 mb-1">
                  Mobile Number <span className="text-slate-500 font-normal">(for Critical SMS Alerts)</span>
                </label>
                <div className="relative">
                  <Phone size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" aria-hidden="true" />
                  <input
                    id="auth-mobile"
                    name="mobile"
                    type="tel"
                    inputMode="tel"
                    value={form.mobile}
                    onChange={upd('mobile')}
                    autoComplete="tel"
                    aria-describedby="auth-mobile-help"
                    placeholder="+91 9876543210"
                    className="w-full bg-white border border-slate-300 text-slate-900 rounded-lg pl-9 pr-3.5 py-2.5 text-sm focus:outline-none focus:border-blue-600"
                  />
                </div>
                <p id="auth-mobile-help" className="text-xs text-slate-500 mt-1">
                  10-digit Indian mobile number or +91 format. Alerts trigger only on CRITICAL threats.
                </p>
              </div>
            </>
          )}

          <div>
            <label htmlFor="auth-email" className="block text-sm font-medium text-slate-700 mb-1">
              Email Address
            </label>
            <input
              id="auth-email"
              name="email"
              type="email"
              value={form.email}
              onChange={upd('email')}
              required
              autoComplete="email"
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              placeholder="you@example.com"
              className="w-full bg-white border border-slate-300 text-slate-900 rounded-lg px-3.5 py-2.5 text-sm focus:outline-none focus:border-blue-600"
            />
          </div>

          <div>
            <label htmlFor="auth-password" className="block text-sm font-medium text-slate-700 mb-1">
              Password
            </label>
            <div className="relative">
              <input
                id="auth-password"
                name="password"
                type={showPwd ? 'text' : 'password'}
                value={form.password}
                onChange={upd('password')}
                required
                autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                placeholder="Password"
                className="w-full bg-white border border-slate-300 text-slate-900 rounded-lg px-3.5 py-2.5 text-sm focus:outline-none focus:border-blue-600 pr-10"
              />
              <button
                type="button"
                onClick={() => setShowPwd(!showPwd)}
                aria-pressed={showPwd}
                aria-label={showPwd ? 'Hide password' : 'Show password'}
                className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-500 hover:text-slate-800 p-1"
              >
                {showPwd ? <EyeOff size={16} aria-hidden="true" /> : <Eye size={16} aria-hidden="true" />}
              </button>
            </div>
          </div>

          <button
            type="submit"
            disabled={busy}
            className="w-full bg-blue-600 hover:bg-blue-700 text-white font-semibold py-2.5 rounded-lg flex items-center justify-center gap-2 transition-colors shadow-sm disabled:opacity-60"
          >
            {busy ? <Loader2 size={16} className="animate-spin" aria-hidden="true" /> :
              mode === 'login' ? <LogIn size={16} aria-hidden="true" /> : <UserPlus size={16} aria-hidden="true" />}
            {mode === 'login' ? 'Sign in' : 'Create account'}
          </button>
        </form>

        <div className="mt-5 text-center text-sm text-slate-600">
          {mode === 'login' ? (
            <>Don&apos;t have an account?{' '}
              <button
                type="button"
                onClick={() => { setMode('register'); setError(null); setSuccess(null); }}
                className="text-blue-600 font-medium hover:underline"
              >
                Register
              </button>
            </>
          ) : (
            <>Already have an account?{' '}
              <button
                type="button"
                onClick={() => { setMode('login'); setError(null); setSuccess(null); }}
                className="text-blue-600 font-medium hover:underline"
              >
                Sign in
              </button>
            </>
          )}
        </div>

        {/* Demo credentials quick fill */}
        <div className="mt-6 border-t border-slate-200 pt-4">
          <p className="text-xs text-slate-500 text-center mb-2.5 font-medium">Demo Accounts</p>
          <div className="grid grid-cols-3 gap-2 text-xs text-center">
            {[
              ['admin@watchnet.local', 'admin123', 'Admin'],
              ['operator@watchnet.local', 'operator123', 'Operator'],
              ['viewer@watchnet.local', 'viewer123', 'Viewer'],
            ].map(([email, pw, role]) => (
              <button
                key={role}
                type="button"
                onClick={() => setForm({ ...form, email, password: pw })}
                className="bg-slate-50 hover:bg-slate-100 border border-slate-200 text-slate-800 rounded-lg px-2 py-2 transition-colors"
              >
                <div className="font-semibold">{role}</div>
                <div className="text-slate-500 text-[10px] truncate">{email}</div>
              </button>
            ))}
          </div>
        </div>
      </div>

      <p className="mt-6 text-slate-500 text-xs text-center">
        WatchNet — B.E. Computer Science &amp; Engineering Major Project
      </p>
    </div>
  );
}
