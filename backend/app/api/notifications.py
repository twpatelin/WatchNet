"""
WatchNet — Critical SMS Notification API routes.

GET  /api/notifications/sms/status   Gateway configuration status, recipients, and recent logs
POST /api/notifications/sms/test     Send explicit test critical SMS (Admin only)
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from ..auth import get_current_user, require_admin
from ..core.sms_service import get_sms_dashboard_status, send_test_critical_sms

router = APIRouter(tags=["notifications"])


@router.get("/sms/status")
def sms_status(
    limit: int = Query(10, ge=1, le=50),
    user: dict = Depends(get_current_user),
):
    """
    Returns safe (secret-free) SMS alert gateway status, registered mobile recipient counts,
    active critical alert episodes, and recent delivery logs.
    """
    return get_sms_dashboard_status(limit=limit)


@router.post("/sms/test")
def test_sms_alert(user: dict = Depends(require_admin)):
    """
    Sends a real test CRITICAL SMS through the backend gateway to the requesting admin's
    registered mobile number (or the primary registered DB recipient).
    Does NOT fake delivery when gateway credentials are unconfigured or rejected.
    """
    return send_test_critical_sms(target_user_id=user.get("id"))
