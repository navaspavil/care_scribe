import hashlib
from dataclasses import dataclass
from datetime import timedelta

from django.core import signing
from django.utils import timezone
from rest_framework.authentication import BaseAuthentication, get_authorization_header
from rest_framework.exceptions import AuthenticationFailed

from scribe.accounts.models import Account, ApiToken

TOKEN_SALT = "scribe.session-token.v1"


@dataclass(frozen=True)
class Principal:
    account_id: int
    session_id: int | None = None

    @property
    def is_authenticated(self):
        return True


def mint_session_token(session):
    expires_at = min(timezone.now() + timedelta(minutes=15), session.expires_at)
    claims = {
        "sid": session.pk,
        "account_id": session.account_id,
        "exp": expires_at.timestamp(),
    }
    return "mss_" + signing.dumps(claims, salt=TOKEN_SALT), expires_at


class BearerAuthentication(BaseAuthentication):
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
        if secret.startswith("msk_live_"):
            token = (
                ApiToken.objects.select_related("account")
                .filter(digest=hashlib.sha256(secret.encode()).hexdigest())
                .first()
            )
            if token is None or not token.usable:
                raise AuthenticationFailed()
            return Principal(token.account_id), token
        if secret.startswith("mss_"):
            try:
                claims = signing.loads(secret[4:], salt=TOKEN_SALT, max_age=900)
                if claims["exp"] <= timezone.now().timestamp():
                    raise AuthenticationFailed()
                if not Account.objects.filter(
                    pk=claims["account_id"], active=True
                ).exists():
                    raise AuthenticationFailed()
                return Principal(claims["account_id"], claims["sid"]), None
            except (signing.BadSignature, KeyError, TypeError, ValueError) as error:
                raise AuthenticationFailed() from error
        raise AuthenticationFailed()
