from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from django.conf import settings
from rest_framework.authentication import BaseAuthentication, get_authorization_header
from rest_framework.exceptions import AuthenticationFailed

from scribe.sessions.api.errors import SessionError


def care_get(path, authorization):
    base = settings.CARE_API_URL.rstrip("/")
    parsed = urlsplit(base)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise SessionError("CARE integration is not configured", status=503)
    try:
        response = httpx.get(
            f"{base}{path}",
            headers={"Authorization": authorization, "Accept": "application/json"},
            timeout=10,
            follow_redirects=False,
        )
        if response.status_code == 401:
            raise AuthenticationFailed()
        if response.status_code in {403, 404}:
            raise SessionError("CARE access denied", code="forbidden", status=403)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError
        return data
    except (httpx.HTTPError, ValueError) as error:
        raise SessionError(
            "CARE is unavailable", code="care_unavailable", status=503
        ) from error


@dataclass(frozen=True)
class CarePrincipal:
    user_id: str

    @property
    def is_authenticated(self):
        return True


class CareAuthentication(BaseAuthentication):
    def authenticate_header(self, request):
        return "Bearer"

    def authenticate(self, request):
        parts = get_authorization_header(request).split()
        if len(parts) != 2 or parts[0].lower() != b"bearer":
            raise AuthenticationFailed()
        if parts[1].startswith((b"mss_", b"msk_live_")):
            raise AuthenticationFailed()
        try:
            authorization = b" ".join(parts).decode("ascii")
        except UnicodeDecodeError as error:
            raise AuthenticationFailed() from error
        data = care_get("/api/v1/users/getcurrentuser/", authorization)
        try:
            user_id = str(UUID(str(data.get("id"))))
        except (ValueError, TypeError) as error:
            raise SessionError("CARE identity is unavailable", status=503) from error
        return CarePrincipal(user_id), authorization


def require_facility(facility_id, authorization):
    data = care_get(f"/api/v1/facility/{facility_id}/", authorization)
    permissions = data.get("permissions")
    if (
        not isinstance(permissions, list)
        or settings.CARE_REQUIRED_PERMISSION not in permissions
    ):
        raise SessionError(
            "You do not have permission to use Scribe", code="forbidden", status=403
        )
