import { useState } from 'react';
import { ShieldAlert, LogIn, UserPlus, Eye, EyeOff, Loader2 } from 'lucide-react';
import { useAuth } from '../auth.jsx';
import * as API from '../api.js';

export default function LoginPage() {
  const { login } = useAuth();
  const [mode, setMode] = useState('login'); // 'login' | 'register'
  const [form, setForm] = useState({ name: '', email: '', password: '' });
  const [showPwd, setShowPwd] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [success, setSuccess] = useState(null);

  const upd = (k) => (e) => setForm({ ...form, [k]: e.target.value });

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true); setError(null); setSuccess(null);
    try {
      if (mode === 'login') {
        await login(form.email, form.password);
      } else {
        await API.register(form.name, form.email, form.password);
        setSuccess('Account created! You can now sign in.');
        setMode('login');
        setForm({ ...form, name: '' });
      }
    } catch (err) {
      setError(err?.response?.data?.detail || err.message || 'Something went wrong.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-screen bg-bg flex flex-col items-center justify-center px-4">
      {/* Logo */}
      <div className="flex items-center gap-3 mb-8">
        <ShieldAlert size={40} className="text-accent" />
        <div>
          <h1 className="text-3xl font-bold text-white">
            Watch<span className="text-accent">Net</span>
          </h1>
          <p className="text-slate-400 text-sm">Intelligent Video Surveillance & Threat Detection</p>
        </div>
      </div>

      {/* Card */}
      <div className="bg-surface border border-slate-700 rounded-xl p-8 w-full max-w-md shadow-2xl">
        <h2 className="text-xl font-semibold text-white mb-6">
          {mode === 'login' ? 'Sign in to WatchNet' : 'Create account'}
        </h2>

        {error && (
          <div className="mb-4 bg-red-900/40 border border-red-700 text-red-300 rounded-lg px-4 py-3 text-sm">
            {error}
          </div>
        )}
        {success && (
          <div className="mb-4 bg-green-900/40 border border-green-700 text-green-300 rounded-lg px-4 py-3 text-sm">
            {success}
          </div>
        )}

        <form onSubmit={submit} className="space-y-4">
          {mode === 'register' && (
            <div>
              <label className="block text-sm text-slate-400 mb-1">Full Name</label>
              <input
                type="text"
                value={form.name}
                onChange={upd('name')}
                required
                placeholder="Your name"
                className="w-full bg-slate-800 border border-slate-600 text-white rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent"
              />
            </div>
          )}
          <div>
            <label className="block text-sm text-slate-400 mb-1">Email</label>
            <input
              type="email"
              value={form.email}
              onChange={upd('email')}
              required
              placeholder="you@example.com"
              className="w-full bg-slate-800 border border-slate-600 text-white rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent"
            />
          </div>
          <div>
            <label className="block text-sm text-slate-400 mb-1">Password</label>
            <div className="relative">
              <input
                type={showPwd ? 'text' : 'password'}
                value={form.password}
                onChange={upd('password')}
                required
                placeholder="Password"
                className="w-full bg-slate-800 border border-slate-600 text-white rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-accent pr-10"
              />
              <button
                type="button"
                onClick={() => setShowPwd(!showPwd)}
                className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-white"
              >
                {showPwd ? <EyeOff size={15} /> : <Eye size={15} />}
              </button>
            </div>
          </div>
          <button
            type="submit"
            disabled={busy}
            className="w-full bg-accent hover:bg-blue-600 text-white font-medium py-2.5 rounded-lg flex items-center justify-center gap-2 transition-colors disabled:opacity-60"
          >
            {busy ? <Loader2 size={16} className="animate-spin" /> :
              mode === 'login' ? <LogIn size={16} /> : <UserPlus size={16} />}
            {mode === 'login' ? 'Sign in' : 'Create account'}
          </button>
        </form>

        <div className="mt-6 text-center text-sm text-slate-400">
          {mode === 'login' ? (
            <>Don't have an account?{' '}
              <button onClick={() => { setMode('register'); setError(null); }} className="text-accent hover:underline">
                Register
              </button>
            </>
          ) : (
            <>Already have an account?{' '}
              <button onClick={() => { setMode('login'); setError(null); }} className="text-accent hover:underline">
                Sign in
              </button>
            </>
          )}
        </div>

        {/* Demo credentials hint */}
        <div className="mt-6 border-t border-slate-700 pt-4">
          <p className="text-xs text-slate-500 text-center mb-2">Demo accounts:</p>
          <div className="grid grid-cols-3 gap-1 text-xs text-center">
            {[
              ['admin@watchnet.local', 'admin123', 'Admin'],
              ['operator@watchnet.local', 'operator123', 'Operator'],
              ['viewer@watchnet.local', 'viewer123', 'Viewer'],
            ].map(([email, pw, role]) => (
              <button
                key={role}
                onClick={() => setForm({ ...form, email, password: pw })}
                className="bg-slate-800 hover:bg-slate-700 text-slate-300 rounded px-2 py-1.5 transition-colors"
              >
                <div className="font-medium">{role}</div>
                <div className="text-slate-500 text-[10px] truncate">{email}</div>
              </button>
            ))}
          </div>
        </div>
      </div>

      <p className="mt-6 text-slate-600 text-xs text-center">
        WatchNet — B.E. Computer Science & Engineering Major Project
      </p>
    </div>
  );
}
