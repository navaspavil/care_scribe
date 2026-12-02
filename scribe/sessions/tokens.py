"""Short-lived `mss_` tokens that let the browser act on one session.

CARE authentication happens once, when the session is created or its token
is refreshed. Every later call (upload, commit, poll, retry) carries this
signed token instead, so recording does not depend on a CARE round trip.
"""

from dataclasses import dataclass
from datetime import timedelta

from django.core import signing
from django.utils import timezone
from rest_framework.authentication import BaseAuthentication, get_authorization_header
from rest_framework.exceptions import AuthenticationFailed

TOKEN_SALT = "scribe.session-token.v1"
TOKEN_TTL = timedelta(minutes=15)


@dataclass(frozen=True)
class SessionPrincipal:
    session_id: int

    @property
    def is_authenticated(self):
        return True


def mint_session_token(session):
    expires_at = min(timezone.now() + TOKEN_TTL, session.expires_at)
    claims = {"sid": session.pk, "exp": expires_at.timestamp()}
    return "mss_" + signing.dumps(claims, salt=TOKEN_SALT), expires_at


class SessionTokenAuthentication(BaseAuthentication):
    def authenticate_header(self, request):
        return "Bearer"

    def authenticate(self, request):
        parts = get_authorization_header(request).split()
        if not parts:
            return None
        if len(parts) != 2 or parts[0].lower() != b"bearer":
            raise AuthenticationFailed()
        try:
            secret = parts[1].decode("ascii")
        except UnicodeDecodeError as error:
            raise AuthenticationFailed() from error
        if not secret.startswith("mss_"):
            raise AuthenticationFailed()
        try:
            claims = signing.loads(
                secret[4:], salt=TOKEN_SALT, max_age=TOKEN_TTL.total_seconds()
            )
            if claims["exp"] <= timezone.now().timestamp():
                raise AuthenticationFailed()
            return SessionPrincipal(int(claims["sid"])), None
        except (signing.BadSignature, KeyError, TypeError, ValueError) as error:
            raise AuthenticationFailed() from error
