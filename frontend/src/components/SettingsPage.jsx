import { useState, useEffect, useCallback } from 'react';
import {
  Phone, BellRing, CheckCircle, Send,
  Loader2, Camera, ShieldCheck, RefreshCw, Info
} from 'lucide-react';
import * as API from '../api.js';
import { useAuth, isAdmin } from '../auth.jsx';

export default function SettingsPage() {
  const { user, refreshUser } = useAuth();
  const canTestSms = isAdmin(user);

  const [mobileInput, setMobileInput] = useState(user?.mobile_number || '');
  const [savingPhone, setSavingPhone] = useState(false);
  const [phoneMsg, setPhoneMsg] = useState(null);
  const [phoneErr, setPhoneErr] = useState(null);

  const [smsInfo, setSmsInfo] = useState(null);
  const [loadingSms, setLoadingSms] = useState(true);
  const [testingSms, setTestingSms] = useState(false);
  const [testResult, setTestResult] = useState(null);

  useEffect(() => {
    setMobileInput(user?.mobile_number || '');
  }, [user?.mobile_number]);

  const loadSmsStatus = useCallback(async () => {
    setLoadingSms(true);
    try {
      const data = await API.getSmsStatus(15);
      setSmsInfo(data);
    } catch {
      setSmsInfo(null);
    } finally {
      setLoadingSms(false);
    }
  }, []);

  useEffect(() => {
    loadSmsStatus();
  }, [loadSmsStatus]);

  const handleSavePhone = async (e) => {
    e.preventDefault();
    setSavingPhone(true);
    setPhoneMsg(null);
    setPhoneErr(null);
    try {
      const res = await API.updateMobileNumber(mobileInput.trim());
      if (res?.user) refreshUser(res.user);
      setPhoneMsg(res?.message || 'Mobile number updated.');
      await loadSmsStatus();
    } catch (err) {
      setPhoneErr(err?.response?.data?.detail || 'Failed to save mobile number.');
    } finally {
      setSavingPhone(false);
    }
  };

  const handleRemovePhone = async () => {
    setSavingPhone(true);
    setPhoneMsg(null);
    setPhoneErr(null);
    try {
      const res = await API.updateMobileNumber('');
      setMobileInput('');
      if (res?.user) refreshUser(res.user);
      setPhoneMsg('Mobile number removed from SMS notifications.');
      await loadSmsStatus();
    } catch (err) {
      setPhoneErr(err?.response?.data?.detail || 'Failed to remove mobile number.');
    } finally {
      setSavingPhone(false);
    }
  };

  const handleTestSms = async () => {
    setTestingSms(true);
    setTestResult(null);
    try {
      const res = await API.testSmsAlert();
      setTestResult(res);
      await loadSmsStatus();
    } catch (err) {
      setTestResult({
        ok: false,
        status: 'failed',
        detail: err?.response?.data?.detail || 'Test SMS request failed.',
      });
    } finally {
      setTestingSms(false);
    }
  };

  const gw = smsInfo?.gateway || {};
  const logs = smsInfo?.recent_logs || [];

  return (
    <div className="space-y-6 max-w-4xl">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            System Settings &amp; Critical SMS Alerts
          </h1>
          <p className="text-slate-600 text-sm mt-0.5">
            Manage your mobile alert number, check SMS gateway readiness, and review WatchNet camera roles.
          </p>
        </div>

        <button
          type="button"
          onClick={loadSmsStatus}
          disabled={loadingSms}
          className="btn-secondary flex items-center gap-1.5 text-sm px-3.5 py-2"
        >
          <RefreshCw size={14} className={loadingSms ? 'animate-spin' : ''} aria-hidden="true" />
          Refresh Status
        </button>
      </div>

      {/* Alert Policy Card */}
      <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
        <h2 className="text-base font-semibold text-slate-900 mb-3 flex items-center gap-2">
          <ShieldCheck size={18} className="text-blue-600" aria-hidden="true" />
          Alert Levels &amp; When SMS Is Sent
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
          <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-3.5">
            <div className="font-bold text-emerald-900">GREEN — SAFE (NORMAL)</div>
            <p className="text-emerald-800 mt-1">The system is operating normally. No SMS alert is sent.</p>
          </div>
          <div className="rounded-lg border border-amber-200 bg-amber-50 p-3.5">
            <div className="font-bold text-amber-900">YELLOW — WARNING</div>
            <p className="text-amber-800 mt-1">An unusual condition has been detected. No SMS alert is sent.</p>
          </div>
          <div className="rounded-lg border border-red-200 bg-red-50 p-3.5">
            <div className="font-bold text-red-900">RED — CRITICAL</div>
            <p className="text-red-800 mt-1">A serious threat (such as fire or person fall) triggers ONE immediate SMS alert.</p>
          </div>
        </div>
      </div>

      {/* Registered Phone Number + Gateway Status */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {/* User Mobile Number Form */}
        <section className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-4">
          <div className="flex items-center gap-2">
            <Phone size={18} className="text-blue-600" aria-hidden="true" />
            <h2 className="text-base font-semibold text-slate-900">Your SMS Alert Number</h2>
          </div>

          <p className="text-xs text-slate-600 leading-relaxed">
            Signed in as <strong>{user?.name}</strong> ({user?.email}). Register a mobile number to receive CRITICAL threat SMS messages.
          </p>

          {phoneErr && (
            <div role="alert" className="bg-red-50 border border-red-200 text-red-800 rounded-lg px-3.5 py-2.5 text-xs font-medium">
              {phoneErr}
            </div>
          )}
          {phoneMsg && (
            <div role="status" className="bg-emerald-50 border border-emerald-200 text-emerald-800 rounded-lg px-3.5 py-2.5 text-xs font-medium flex items-center gap-1.5">
              <CheckCircle size={14} /> {phoneMsg}
            </div>
          )}

          <form onSubmit={handleSavePhone} className="space-y-3">
            <div>
              <label htmlFor="settings-mobile-input" className="block text-sm font-medium text-slate-800 mb-1">
                Mobile Number
              </label>
              <input
                id="settings-mobile-input"
                type="tel"
                inputMode="tel"
                value={mobileInput}
                onChange={(e) => setMobileInput(e.target.value)}
                placeholder="e.g. 9876543210 or +919876543210"
                className="w-full bg-white border border-slate-300 text-slate-900 rounded-lg px-3.5 py-2 text-sm focus:outline-none focus:border-blue-600"
              />
              <p className="text-[11px] text-slate-500 mt-1">
                Stored securely in the WatchNet database. Never hardcoded.
              </p>
            </div>

            <div className="flex items-center justify-between gap-2 pt-1">
              {user?.mobile_number ? (
                <button
                  type="button"
                  disabled={savingPhone}
                  onClick={handleRemovePhone}
                  className="text-xs text-red-700 hover:underline font-medium"
                >
                  Remove Number
                </button>
              ) : (
                <span />
              )}
              <button
                type="submit"
                disabled={savingPhone}
                className="btn-primary text-xs px-4 py-2 flex items-center gap-1.5"
              >
                {savingPhone && <Loader2 size={13} className="animate-spin" />}
                Save Mobile Number
              </button>
            </div>
          </form>
        </section>

        {/* SMS Gateway Readiness */}
        <section className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BellRing size={18} className="text-red-600" aria-hidden="true" />
              <h2 className="text-base font-semibold text-slate-900">SMS Gateway Status</h2>
            </div>
            <span className={`text-xs font-semibold px-2.5 py-0.5 rounded-full border ${
              gw.ready
                ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                : 'bg-amber-50 text-amber-900 border-amber-200'
            }`}>
              {gw.ready ? 'Configured & Ready' : 'Not Configured'}
            </span>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-lg p-3.5 space-y-2 text-xs">
            <div className="flex justify-between">
              <span className="text-slate-600">Provider</span>
              <span className="font-semibold text-slate-900">{(gw.provider || 'fast2sms').toUpperCase()}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-600">Gateway Credentials</span>
              <span className={`font-semibold ${gw.credentials_configured ? 'text-emerald-700' : 'text-amber-800'}`}>
                {gw.credentials_configured ? 'Set in Backend .env' : 'Not Configured'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-600">Registered Recipients</span>
              <span className="font-semibold text-slate-900 tabular-nums">
                {smsInfo?.registered_recipients_count ?? 0} user(s)
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-600">Delivery Count</span>
              <span className="font-semibold text-slate-900 tabular-nums">
                {smsInfo?.sent_total ?? 0} sent · {smsInfo?.failed_total ?? 0} failed
              </span>
            </div>
          </div>

          {!gw.ready && (
            <div className="bg-blue-50 border border-blue-200 rounded-lg p-3 text-xs text-blue-900 flex items-start gap-2">
              <Info size={15} className="text-blue-600 shrink-0 mt-0.5" />
              <div>
                <p className="font-semibold">Live SMS requires backend configuration</p>
                <p className="text-blue-800 mt-0.5">
                  {gw.missing_reason || 'Add WATCHNET_SMS_ENABLED=true and your Fast2SMS or Twilio credentials inside watchnet-app/.env, then restart the backend.'}
                </p>
                <p className="text-blue-700 mt-1 text-[11px]">
                  Secrets remain strictly on the backend server. See <code>.env.example</code> for exact variable names.
                </p>
              </div>
            </div>
          )}

          {canTestSms && (
            <div className="space-y-2">
              <button
                type="button"
                onClick={handleTestSms}
                disabled={testingSms}
                className="btn-secondary w-full text-xs py-2 flex items-center justify-center gap-1.5"
              >
                {testingSms ? <Loader2 size={13} className="animate-spin" /> : <Send size={13} />}
                Send Test Critical SMS
              </button>
              {testResult && (
                <div
                  role="status"
                  className={`text-xs px-3 py-2 rounded-lg border ${
                    testResult.ok
                      ? 'bg-emerald-50 text-emerald-900 border-emerald-200'
                      : 'bg-amber-50 text-amber-900 border-amber-200'
                  }`}
                >
                  <strong className="uppercase">{testResult.status}:</strong> {testResult.detail}
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      {/* Recent SMS Activity Log */}
      <section className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200">
          <h2 className="text-base font-semibold text-slate-900">SMS Notification Log</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Every critical alert dispatch, duplicate suppression, and gateway status is recorded here.
          </p>
        </div>

        {logs.length === 0 ? (
          <div className="px-5 py-8 text-center text-sm text-slate-500">
            No SMS notification attempts recorded yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                <tr>
                  <th className="px-4 py-2.5">Camera</th>
                  <th className="px-4 py-2.5">Threat</th>
                  <th className="px-4 py-2.5">Recipient</th>
                  <th className="px-4 py-2.5">Result</th>
                  <th className="px-4 py-2.5">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {logs.map((lg) => (
                  <tr key={lg.id} className="hover:bg-slate-50">
                    <td className="px-4 py-2.5 font-medium text-slate-800 whitespace-nowrap">{lg.camera_name}</td>
                    <td className="px-4 py-2.5 text-slate-700 whitespace-nowrap">{lg.threat_type.replace(/_/g, ' ')}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-600 whitespace-nowrap">{lg.mobile_number || '—'}</td>
                    <td className="px-4 py-2.5 whitespace-nowrap">
                      <span className={`px-2 py-0.5 rounded font-semibold uppercase text-[10px] border ${
                        lg.status === 'sent'
                          ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                          : lg.status === 'failed'
                          ? 'bg-red-50 text-red-800 border-red-200'
                          : 'bg-slate-100 text-slate-700 border-slate-200'
                      }`}>
                        {lg.status.replace(/_/g, ' ')}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 text-slate-600 max-w-xs truncate" title={lg.gateway_response}>
                      {lg.gateway_response}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Camera Role Summary */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
        <h2 className="text-base font-semibold text-slate-900 mb-3 flex items-center gap-2">
          <Camera size={17} className="text-blue-600" aria-hidden="true" />
          Camera Protection Assignments
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs text-slate-700">
          <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
            <div className="font-semibold text-slate-900">CAM-01 (Phone 1)</div>
            <p className="mt-0.5 text-slate-600">Monitors for people entering, standing, sitting, or walking in the frame.</p>
          </div>
          <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
            <div className="font-semibold text-slate-900">CAM-02 to CAM-05 (Phones 2–4 &amp; Laptop Webcam)</div>
            <p className="mt-0.5 text-slate-600">Monitors continuously for fire hazards, person falls, and restricted-area intrusions.</p>
          </div>
        </div>
      </section>
    </div>
  );
}
