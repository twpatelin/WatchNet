"""
WatchNet — Critical-Only SMS Alert Service (Backend Only).

Responsibilities:
  1. Strictly enforces CRITICAL-only notification policy:
     - NORMAL / low / medium / high / WARNING NEVER trigger an SMS.
     - Only incidents with severity == 'critical' can trigger SMS.
  2. Duplicate Alert Prevention:
     - Sends ONE SMS when a new critical incident begins on (camera_name, threat_type).
     - Suppresses repeated SMS updates while the same critical condition persists.
     - Resets only after the critical condition clears continuously or the incident
       is acknowledged/resolved by an operator.
  3. Registered Recipient Lookup:
     - Retrieves registered user mobile numbers directly from SQLite `users` table.
     - Never hardcodes mobile numbers and never sends to unregistered numbers.
  4. Secure Gateway Dispatch (India-ready):
     - Supports Fast2SMS (recommended for India) and Twilio via backend env vars.
     - Non-blocking background execution; gateway failures never interrupt live AI detection.
     - Logs every notification attempt and delivery result to `sms_notifications`.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from ..config import get_settings
from ..database import get_conn

log = logging.getLogger("watchnet.sms")

# India Standard Time (UTC+05:30) for human-readable incident SMS timestamps
_IST = timezone(timedelta(hours=5, minutes=30))

# Thread-safe state protecting active critical episodes:
# Key: (camera_name, threat_type) -> last_seen_wall_ts
_sms_lock = threading.Lock()
_active_episodes: dict[tuple[str, str], float] = {}
_state_loaded = False

_THREAT_DISPLAY_NAMES = {
    "fire": "Fire Detected",
    "fall_detected": "Person Fall Detected",
    "zone_intrusion": "Restricted Zone Intrusion",
    "person_detected": "Person Detected",
}


# ─── Mobile Number Validation & Formatting ───────────────────────────────────

def normalize_mobile_number(raw: str, *, raise_on_invalid: bool = False) -> str:
    """
    Normalizes Indian and E.164 mobile numbers cleanly.
    - '9876543210'       -> '+919876543210'
    - '09876543210'      -> '+919876543210'
    - '919876543210'     -> '+919876543210'
    - '+91 98765-43210'  -> '+919876543210'
    Returns '' if empty.
    """
    cleaned = re.sub(r"[\s\-\(\)\.]", "", (raw or "").strip())
    if not cleaned:
        return ""

    # 10-digit Indian mobile number starting with 6-9
    if re.fullmatch(r"[6-9]\d{9}", cleaned):
        return f"+91{cleaned}"

    # 11-digit Indian number with leading 0
    if re.fullmatch(r"0[6-9]\d{9}", cleaned):
        return f"+91{cleaned[1:]}"

    # 12-digit Indian number starting with 91 without '+' or IDD 0091
    if re.fullmatch(r"91[6-9]\d{9}", cleaned):
        return f"+{cleaned}"
    if re.fullmatch(r"0091[6-9]\d{9}", cleaned):
        return f"+{cleaned[2:]}"

    # Full +91 Indian format
    if re.fullmatch(r"\+91[6-9]\d{9}", cleaned):
        return cleaned

    # General international E.164 fallback (+[1-9] + 9..14 digits)
    if re.fullmatch(r"\+[1-9]\d{9,14}", cleaned):
        return cleaned

    if raise_on_invalid:
        raise ValueError(
            "Invalid mobile number. Enter a valid 10-digit Indian mobile number "
            "(e.g. 9876543210 or +919876543210)."
        )
    return ""


def to_fast2sms_number(normalized: str) -> str:
    """Extracts 10-digit Indian mobile number required by Fast2SMS."""
    norm = normalize_mobile_number(normalized, raise_on_invalid=False)
    if re.fullmatch(r"\+91[6-9]\d{9}", norm):
        return norm[3:]
    raise ValueError(f"Fast2SMS supports 10-digit Indian mobile numbers (+91); got '{normalized}'")


def mask_mobile_number(normalized: str) -> str:
    """Masks mobile number for safe display/audit logs (e.g. +91 ••••••3210)."""
    norm = (normalized or "").strip()
    if len(norm) <= 4:
        return norm
    prefix = norm[:3] if norm.startswith("+") and len(norm) > 6 else ""
    last4 = norm[-4:]
    stars = "•" * max(4, len(norm) - len(prefix) - 4)
    return f"{prefix}{stars}{last4}"


# ─── Episode State Sync (In-Memory + SQLite Persistence) ────────────────────

def _ensure_state_loaded_locked() -> None:
    global _state_loaded
    if _state_loaded:
        return
    try:
        with get_conn() as conn:
            rows = conn.execute(
                "SELECT camera_name, threat_type, last_seen_at FROM critical_alert_state WHERE active = 1"
            ).fetchall()
            for r in rows:
                _active_episodes[(r["camera_name"], r["threat_type"])] = float(r["last_seen_at"] or time.time())
        _state_loaded = True
    except Exception:
        # DB may not be initialized in standalone unit contexts before init_db()
        _state_loaded = True


def _persist_episode_active(
    camera_name: str,
    threat_type: str,
    incident_id: Optional[int],
    now_ts: float,
) -> None:
    try:
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO critical_alert_state
                   (camera_name, threat_type, active, first_incident_id, last_incident_id,
                    started_at, last_seen_at, resolved_at, resolution_reason)
                   VALUES (?, ?, 1, ?, ?, ?, ?, NULL, '')
                   ON CONFLICT(camera_name, threat_type) DO UPDATE SET
                     active = 1,
                     first_incident_id = COALESCE(
                       CASE WHEN critical_alert_state.active = 1 THEN critical_alert_state.first_incident_id END,
                       excluded.first_incident_id
                     ),
                     last_incident_id = excluded.last_incident_id,
                     started_at = CASE WHEN critical_alert_state.active = 1 THEN critical_alert_state.started_at ELSE excluded.started_at END,
                     last_seen_at = excluded.last_seen_at,
                     resolved_at = NULL,
                     resolution_reason = ''""",
                (camera_name, threat_type, incident_id, incident_id, now_ts, now_ts),
            )
    except Exception as exc:
        log.debug("Failed to persist critical_alert_state active: %s", exc)


def _persist_episode_resolved(
    camera_name: str,
    threat_type: str,
    now_ts: float,
    reason: str,
) -> None:
    try:
        with get_conn() as conn:
            conn.execute(
                """UPDATE critical_alert_state
                   SET active = 0, resolved_at = ?, resolution_reason = ?
                   WHERE camera_name = ? AND threat_type = ?""",
                (now_ts, reason, camera_name, threat_type),
            )
    except Exception as exc:
        log.debug("Failed to persist critical_alert_state resolved: %s", exc)


def observe_camera_threats(camera_name: str, threat_events: list[Any], now_ts: Optional[float] = None) -> None:
    """
    Lightweight per-frame state observer for ongoing critical conditions.
    - While a CRITICAL threat persists on `camera_name`, refreshes `last_seen_at`
      so cooldown-repeated incidents do not spam duplicate SMS.
    - Once frames report clear continuously for >= sms_episode_reset_sec, marks the
      active critical episode resolved so a genuinely new incident later triggers SMS.
    """
    if not camera_name:
        return

    now_val = time.time() if now_ts is None else float(now_ts)
    active_crit_types = {
        getattr(ev, "threat_type", "")
        for ev in (threat_events or [])
        if str(getattr(ev, "severity", "")).strip().lower() == "critical"
    }

    s = get_settings()
    reset_sec = max(2.0, float(getattr(s, "sms_episode_reset_sec", 15.0)))
    resolved_keys: list[tuple[str, str]] = []

    with _sms_lock:
        _ensure_state_loaded_locked()
        if not _active_episodes:
            return

        for key in list(_active_episodes.keys()):
            cam, t_type = key
            if cam != camera_name:
                continue
            if t_type in active_crit_types:
                _active_episodes[key] = now_val
            else:
                if (now_val - _active_episodes[key]) >= reset_sec:
                    del _active_episodes[key]
                    resolved_keys.append(key)

    for cam, t_type in resolved_keys:
        _persist_episode_resolved(cam, t_type, now_val, "condition_cleared")
        log.info(
            "[SMS] Critical episode auto-resolved for %s / %s after %.1fs clear monitoring",
            cam, t_type, reset_sec,
        )


def resolve_critical_incident(incident_id: int, reason: str = "operator_acknowledged") -> bool:
    """Marks active critical SMS episode resolved when an operator acknowledges an incident."""
    now_val = time.time()
    try:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT camera_name, threat_type, severity FROM incidents WHERE id = ?",
                (incident_id,),
            ).fetchone()
    except Exception:
        return False

    if not row or str(row["severity"] or "").strip().lower() != "critical":
        return False

    key = (row["camera_name"], row["threat_type"])
    with _sms_lock:
        _ensure_state_loaded_locked()
        _active_episodes.pop(key, None)

    _persist_episode_resolved(row["camera_name"], row["threat_type"], now_val, reason)
    log.info("[SMS] Critical episode resolved for %s / %s (%s)", key[0], key[1], reason)
    return True


def reset_camera_sms_state(camera_name: str, reason: str = "monitoring_stopped") -> None:
    """Resets active critical episode state when camera monitoring stops explicitly."""
    if not camera_name:
        return
    now_val = time.time()
    cleared: list[tuple[str, str]] = []
    with _sms_lock:
        _ensure_state_loaded_locked()
        for key in list(_active_episodes.keys()):
            if key[0] == camera_name:
                del _active_episodes[key]
                cleared.append(key)
    for cam, t_type in cleared:
        _persist_episode_resolved(cam, t_type, now_val, reason)


# ─── Database Recipient Lookup & Audit Logging ───────────────────────────────

def get_registered_sms_recipients() -> list[dict]:
    """
    Retrieves registered users who have a valid mobile number in SQLite `users`.
    Deduplicates by normalized mobile number. Never includes hardcoded numbers.
    """
    recipients: list[dict] = []
    seen_numbers: set[str] = set()
    try:
        with get_conn() as conn:
            rows = conn.execute(
                """SELECT id, name, email, role, mobile_number
                   FROM users
                   WHERE mobile_number IS NOT NULL AND TRIM(mobile_number) != ''
                   ORDER BY CASE role WHEN 'admin' THEN 0 WHEN 'operator' THEN 1 ELSE 2 END, id ASC"""
            ).fetchall()
    except Exception as exc:
        log.error("[SMS] Failed querying registered recipients: %s", exc)
        return []

    for r in rows:
        norm = normalize_mobile_number(r["mobile_number"], raise_on_invalid=False)
        if not norm or norm in seen_numbers:
            continue
        seen_numbers.add(norm)
        recipients.append({
            "user_id": r["id"],
            "name": r["name"],
            "email": r["email"],
            "role": r["role"],
            "mobile_number": norm,
            "masked_number": mask_mobile_number(norm),
        })
    return recipients


def _log_sms_attempt(
    *,
    incident_id: Optional[int],
    user_id: Optional[int],
    camera_name: str,
    threat_type: str,
    severity: str,
    mobile_number: str,
    gateway: str,
    status: str,
    gateway_response: str,
    message_body: str,
) -> None:
    try:
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO sms_notifications
                   (incident_id, user_id, camera_name, threat_type, severity,
                    mobile_number, gateway, status, gateway_response, message_body)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    incident_id,
                    user_id,
                    camera_name,
                    threat_type,
                    severity,
                    mask_mobile_number(mobile_number) if mobile_number else "",
                    gateway,
                    status,
                    (gateway_response or "")[:500],
                    (message_body or "")[:500],
                ),
            )
    except Exception as exc:
        log.error("[SMS] Failed writing sms_notifications log: %s", exc)


# ─── Message Builder ─────────────────────────────────────────────────────────

def format_critical_sms_message(
    *,
    camera_name: str,
    threat_type: str,
    confidence: Optional[float] = None,
    details: str = "",
    timestamp_str: Optional[str] = None,
) -> str:
    threat_title = _THREAT_DISPLAY_NAMES.get(
        (threat_type or "").lower(),
        (threat_type or "Security Threat").replace("_", " ").title(),
    )
    conf_line = f" ({float(confidence) * 100:.0f}%)" if confidence is not None else ""
    ts_display = timestamp_str or datetime.now(_IST).strftime("%Y-%m-%d %H:%M:%S IST")

    return (
        f"🚨 WATCHNET CRITICAL ALERT!\n\n"
        f"Threat: {threat_title}{conf_line}\n"
        f"Camera: {camera_name or 'WatchNet Camera'}\n"
        f"Status: CRITICAL\n"
        f"Time: {ts_display}\n\n"
        f"A critical threat has been detected. Please take immediate action."
    )


# ─── Gateway Configuration Inspection & Dispatch ─────────────────────────────

def get_gateway_config_status() -> dict[str, Any]:
    """Returns safe non-secret gateway configuration state."""
    s = get_settings()
    provider = (s.sms_provider or "fast2sms").strip().lower()
    if provider == "twilio":
        creds_ready = bool(
            (s.twilio_account_sid or "").strip()
            and (s.twilio_auth_token or "").strip()
            and (s.twilio_from_number or "").strip()
        )
    else:
        provider = "fast2sms"
        if (s.fast2sms_route or "q").strip().lower() == "dlt":
            creds_ready = bool(
                (s.fast2sms_api_key or "").strip()
                and (s.fast2sms_sender_id or "").strip()
                and (s.fast2sms_template_id or "").strip()
            )
        else:
            creds_ready = bool((s.fast2sms_api_key or "").strip())

    if not s.sms_enabled and not creds_ready:
        missing_reason = f"Set WATCHNET_SMS_ENABLED=true and {provider.upper()} credentials in watchnet-app/.env"
    elif not s.sms_enabled:
        missing_reason = "Set WATCHNET_SMS_ENABLED=true in watchnet-app/.env"
    elif not creds_ready:
        missing_reason = f"Set {provider.upper()} API credentials in watchnet-app/.env"
    else:
        missing_reason = "Ready"

    return {
        "enabled": bool(s.sms_enabled),
        "provider": provider,
        "credentials_configured": creds_ready,
        "ready": bool(s.sms_enabled and creds_ready),
        "missing_reason": missing_reason,
        "recommended_indian_gateway": "Fast2SMS (or Twilio +91)",
    }


def _send_via_fast2sms(mobile_number: str, message_body: str, s) -> tuple[bool, str]:
    api_key = (s.fast2sms_api_key or "").strip()
    if not api_key:
        return False, "Missing WATCHNET_FAST2SMS_API_KEY"

    try:
        ten_digit = to_fast2sms_number(mobile_number)
    except ValueError as err:
        return False, str(err)

    route = (s.fast2sms_route or "q").strip().lower()
    payload: dict[str, Any] = {
        "route": route,
        "flash": 0,
        "numbers": ten_digit,
    }
    if route == "dlt":
        payload["sender_id"] = (s.fast2sms_sender_id or "").strip()
        payload["message"] = (s.fast2sms_template_id or "").strip()
        payload["variables_values"] = message_body
    else:
        payload["message"] = message_body
        payload["language"] = "english"

    req = urllib.request.Request(
        "https://www.fast2sms.com/dev/bulkV2",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "authorization": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=float(s.sms_timeout_sec)) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
            status_code = getattr(resp, "status", 200)
    except urllib.error.HTTPError as http_err:
        err_body = http_err.read().decode("utf-8", errors="replace") if http_err.fp else str(http_err)
        return False, f"HTTP {http_err.code}: {err_body[:300]}"
    except Exception as exc:
        return False, f"Gateway connection error: {exc}"

    try:
        parsed = json.loads(raw_body)
    except Exception:
        return False, f"Invalid JSON response (HTTP {status_code}): {raw_body[:200]}"

    if status_code == 200 and parsed.get("return") is True:
        req_id = parsed.get("request_id", "")
        msg = parsed.get("message", ["Accepted"])
        return True, f"Fast2SMS accepted (request_id={req_id}, msg={msg})"

    return False, f"Fast2SMS rejected: {parsed.get('message', raw_body[:250])}"


def _send_via_twilio(mobile_number: str, message_body: str, s) -> tuple[bool, str]:
    sid = (s.twilio_account_sid or "").strip()
    token = (s.twilio_auth_token or "").strip()
    from_num = (s.twilio_from_number or "").strip()
    if not (sid and token and from_num):
        return False, "Missing WATCHNET_TWILIO_ACCOUNT_SID, WATCHNET_TWILIO_AUTH_TOKEN, or WATCHNET_TWILIO_FROM_NUMBER"

    form_bytes = urllib.parse.urlencode({
        "To": mobile_number,
        "From": from_num,
        "Body": message_body,
    }).encode("utf-8")
    basic_auth = base64.b64encode(f"{sid}:{token}".encode("utf-8")).decode("ascii")

    req = urllib.request.Request(
        f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
        data=form_bytes,
        headers={
            "Authorization": f"Basic {basic_auth}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=float(s.sms_timeout_sec)) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
            status_code = getattr(resp, "status", 200)
    except urllib.error.HTTPError as http_err:
        err_body = http_err.read().decode("utf-8", errors="replace") if http_err.fp else str(http_err)
        return False, f"HTTP {http_err.code}: {err_body[:300]}"
    except Exception as exc:
        return False, f"Gateway connection error: {exc}"

    try:
        parsed = json.loads(raw_body)
    except Exception:
        return False, f"Invalid JSON response (HTTP {status_code}): {raw_body[:200]}"

    msg_sid = parsed.get("sid")
    tw_status = str(parsed.get("status", "")).lower()
    if status_code in (200, 201) and msg_sid and tw_status not in ("failed", "undelivered"):
        return True, f"Twilio queued (sid={msg_sid}, status={tw_status})"

    return False, f"Twilio rejected: {parsed.get('message', raw_body[:250])}"


def _dispatch_to_gateway(mobile_number: str, message_body: str) -> tuple[str, str]:
    """
    Dispatches SMS via configured backend gateway.
    Returns (status, gateway_response) where status in {'sent', 'failed', 'unconfigured'}.
    Never fabricates a 'sent' status unless gateway confirms receipt.
    """
    gw = get_gateway_config_status()
    s = get_settings()
    if not gw["enabled"]:
        return "unconfigured", "SMS notifications disabled (set WATCHNET_SMS_ENABLED=true in .env)"
    if not gw["credentials_configured"]:
        return "unconfigured", f"{gw['provider']} credentials not configured in backend environment variables"

    if gw["provider"] == "twilio":
        ok, detail = _send_via_twilio(mobile_number, message_body, s)
    else:
        ok, detail = _send_via_fast2sms(mobile_number, message_body, s)

    return ("sent" if ok else "failed"), detail


# ─── Main Entry Points for Incident & Test Dispatch ──────────────────────────

def handle_incident_sms(
    *,
    incident_id: Optional[int],
    camera_name: str,
    threat_type: str,
    severity: str,
    confidence: Optional[float] = None,
    details: str = "",
    timestamp_str: Optional[str] = None,
) -> dict[str, Any]:
    """
    Synchronous core handler:
      1. Strictly ignores non-CRITICAL events (NORMAL, WARNING, low, medium, high).
      2. Prevents duplicates while the same critical condition continues.
      3. Looks up registered user mobile numbers from SQLite `users`.
      4. Sends via backend gateway and records outcome in `sms_notifications`.
    """
    norm_sev = str(severity or "").strip().lower()
    if norm_sev != "critical":
        return {
            "sent": False,
            "status": "skipped",
            "reason": f"Non-critical severity '{severity}' ignored (CRITICAL-only policy)",
        }

    now_val = time.time()
    key = (camera_name, threat_type)

    with _sms_lock:
        _ensure_state_loaded_locked()
        if key in _active_episodes:
            _active_episodes[key] = now_val
            _persist_episode_active(camera_name, threat_type, incident_id, now_val)
            log.info("[SMS] Suppressed duplicate CRITICAL alert for ongoing episode %s / %s", camera_name, threat_type)
            _log_sms_attempt(
                incident_id=incident_id,
                user_id=None,
                camera_name=camera_name,
                threat_type=threat_type,
                severity=norm_sev,
                mobile_number="",
                gateway=get_gateway_config_status()["provider"],
                status="suppressed_duplicate",
                gateway_response="Ongoing critical episode already alerted; awaiting resolution/reset",
                message_body="",
            )
            return {
                "sent": False,
                "status": "suppressed_duplicate",
                "reason": "Critical alert already sent for this active incident",
            }

    recipients = get_registered_sms_recipients()
    if not recipients:
        log.warning(
            "[SMS] CRITICAL threat on %s (%s) not dispatched: no registered mobile number in DB",
            camera_name, threat_type,
        )
        _log_sms_attempt(
            incident_id=incident_id,
            user_id=None,
            camera_name=camera_name,
            threat_type=threat_type,
            severity=norm_sev,
            mobile_number="",
            gateway=get_gateway_config_status()["provider"],
            status="skipped",
            gateway_response="No registered user mobile number in database",
            message_body="",
        )
        return {
            "sent": False,
            "status": "skipped",
            "reason": "No registered user mobile number in database",
        }

    # Claim active episode atomically before network I/O
    with _sms_lock:
        _ensure_state_loaded_locked()
        if key in _active_episodes:
            _active_episodes[key] = now_val
            return {
                "sent": False,
                "status": "suppressed_duplicate",
                "reason": "Critical alert already sent for this active incident",
            }
        _active_episodes[key] = now_val
        _persist_episode_active(camera_name, threat_type, incident_id, now_val)

    message_body = format_critical_sms_message(
        camera_name=camera_name,
        threat_type=threat_type,
        confidence=confidence,
        details=details,
        timestamp_str=timestamp_str,
    )
    gw_info = get_gateway_config_status()
    sent_count = 0
    results: list[dict[str, Any]] = []

    for rec in recipients:
        status_str, resp_detail = _dispatch_to_gateway(rec["mobile_number"], message_body)
        if status_str == "sent":
            sent_count += 1
            log.warning(
                "[SMS] SENT CRITICAL ALERT to %s (%s) for %s / %s -> %s",
                rec["masked_number"], rec["email"], camera_name, threat_type, resp_detail,
            )
        else:
            log.warning(
                "[SMS] %s (%s) for %s / %s to %s -> %s",
                status_str.upper(), gw_info["provider"], camera_name, threat_type, rec["masked_number"], resp_detail,
            )

        _log_sms_attempt(
            incident_id=incident_id,
            user_id=rec["user_id"],
            camera_name=camera_name,
            threat_type=threat_type,
            severity=norm_sev,
            mobile_number=rec["mobile_number"],
            gateway=gw_info["provider"],
            status=status_str,
            gateway_response=resp_detail,
            message_body=message_body,
        )
        results.append({
            "recipient": rec["masked_number"],
            "status": status_str,
            "detail": resp_detail,
        })

    # If nothing was actually sent (gateway unconfigured or outage), do NOT suppress subsequent alerts
    if sent_count == 0:
        with _sms_lock:
            _active_episodes.pop(key, None)
        _persist_episode_resolved(camera_name, threat_type, time.time(), "delivery_not_completed")

    overall_status = (
        "sent" if sent_count > 0
        else (results[0]["status"] if results else "failed")
    )
    return {
        "sent": sent_count > 0,
        "status": overall_status,
        "recipients_sent": sent_count,
        "recipients_total": len(recipients),
        "results": results,
    }


def trigger_sms_for_incident_async(
    *,
    incident_id: Optional[int],
    camera_name: str,
    threat_type: str,
    severity: str,
    confidence: Optional[float] = None,
    details: str = "",
) -> None:
    """
    Non-blocking entrypoint called from live AI monitoring when an incident is recorded.
    Strictly filters out non-critical severities immediately and runs HTTP gateway dispatch
    on a daemon thread so video processing & detection never block.
    """
    if str(severity or "").strip().lower() != "critical":
        return

    ts_display = datetime.now(_IST).strftime("%Y-%m-%d %H:%M:%S IST")

    def _worker() -> None:
        try:
            handle_incident_sms(
                incident_id=incident_id,
                camera_name=camera_name,
                threat_type=threat_type,
                severity=severity,
                confidence=confidence,
                details=details,
                timestamp_str=ts_display,
            )
        except Exception as exc:
            log.error("[SMS] Unhandled exception in SMS background worker: %s", exc)

    threading.Thread(target=_worker, daemon=True, name=f"sms-inc-{incident_id or 'live'}").start()


def send_test_critical_sms(target_user_id: Optional[int] = None) -> dict[str, Any]:
    """
    Sends an explicit diagnostic SMS to the user's registered mobile number (or all registered
    recipients if target_user_id is omitted) using the real backend gateway.
    Never fakes delivery status when unconfigured or when gateway rejects.
    """
    recipients = get_registered_sms_recipients()
    if target_user_id is not None:
        own = [r for r in recipients if r["user_id"] == target_user_id]
        if own:
            recipients = own

    if not recipients:
        return {
            "ok": False,
            "status": "skipped",
            "detail": "No registered mobile number found in database. Please add a mobile number to your profile first.",
        }

    gw = get_gateway_config_status()
    ts_display = datetime.now(_IST).strftime("%Y-%m-%d %H:%M:%S IST")
    msg = (
        f"WATCHNET CRITICAL ALERT (TEST): Verification of CRITICAL SMS alerting. "
        f"Device: WATCHNET-SYSTEM. Status: CRITICAL. Reading: Manual gateway check. "
        f"Time: {ts_display}. Please take immediate action."
    )

    rec = recipients[0]
    status_str, detail = _dispatch_to_gateway(rec["mobile_number"], msg)
    _log_sms_attempt(
        incident_id=None,
        user_id=rec["user_id"],
        camera_name="SYSTEM-TEST",
        threat_type="system_test",
        severity="critical",
        mobile_number=rec["mobile_number"],
        gateway=gw["provider"],
        status=status_str,
        gateway_response=detail,
        message_body=msg,
    )
    return {
        "ok": status_str == "sent",
        "status": status_str,
        "recipient": rec["masked_number"],
        "provider": gw["provider"],
        "detail": detail,
    }


def get_sms_dashboard_status(limit: int = 10) -> dict[str, Any]:
    """Returns safe SMS notification status, masked recipients, and recent logs for Dashboard UI."""
    gw = get_gateway_config_status()
    recipients = get_registered_sms_recipients()
    logs: list[dict[str, Any]] = []
    active_episodes: list[dict[str, Any]] = []
    sent_total = 0
    failed_total = 0

    try:
        with get_conn() as conn:
            log_rows = conn.execute(
                """SELECT id, incident_id, camera_name, threat_type, severity,
                          mobile_number, gateway, status, gateway_response, created_at
                   FROM sms_notifications
                   ORDER BY id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
            logs = [dict(r) for r in log_rows]

            sent_total = conn.execute(
                "SELECT COUNT(*) FROM sms_notifications WHERE status = 'sent'"
            ).fetchone()[0]
            failed_total = conn.execute(
                "SELECT COUNT(*) FROM sms_notifications WHERE status = 'failed'"
            ).fetchone()[0]

            ep_rows = conn.execute(
                """SELECT camera_name, threat_type, first_incident_id, last_incident_id, started_at, last_seen_at
                   FROM critical_alert_state WHERE active = 1"""
            ).fetchall()
            active_episodes = [dict(r) for r in ep_rows]
    except Exception as exc:
        log.debug("Failed loading SMS dashboard status: %s", exc)

    return {
        "gateway": gw,
        "registered_recipients_count": len(recipients),
        "recipients": [
            {
                "name": r["name"],
                "role": r["role"],
                "masked_number": r["masked_number"],
            }
            for r in recipients
        ],
        "sent_total": sent_total,
        "failed_total": failed_total,
        "active_critical_episodes": active_episodes,
        "recent_logs": logs,
    }
