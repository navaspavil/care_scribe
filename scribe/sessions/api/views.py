import hashlib

from rest_framework.exceptions import AuthenticationFailed
from rest_framework.parsers import JSONParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from scribe.accounts.authentication import BearerAuthentication, mint_session_token
from scribe.sessions.api.errors import SessionError, handle_exception
from scribe.sessions.api.serializers import CreateSessionSerializer, serialize_session
from scribe.sessions.models import Session
from scribe.sessions.services import (
    check_expiry,
    commit_session,
    create_session,
    idempotent_response,
    store_audio,
)


class SessionAPIView(APIView):
    authentication_classes = [BearerAuthentication]
    parser_classes = [JSONParser]

    def get_exception_handler(self):
        return handle_exception

    def require_account(self):
        if self.request.auth is None:
            raise AuthenticationFailed()

    def find_session(self, session_id):
        principal = self.request.user
        if principal.session_id is not None and principal.session_id != session_id:
            raise SessionError(
                "Scribe session not found", code="session_not_found", status=404
            )
        session = (
            Session.objects.select_related("transcript")
            .prefetch_related("outputs")
            .filter(pk=session_id, account_id=principal.account_id)
            .first()
        )
        if session is None:
            raise SessionError(
                "Scribe session not found", code="session_not_found", status=404
            )
        return session


class SessionCollection(SessionAPIView):
    def post(self, request):
        self.require_account()
        fingerprint = hashlib.sha256(request.body).hexdigest()

        def create():
            serializer = CreateSessionSerializer(data=request.data)
            serializer.is_valid(raise_exception=True)
            session = create_session(request.auth, serializer.validated_data)
            return Response(serialize_session(session), status=201)

        return idempotent_response(request, fingerprint, create)

    def get(self, request):
        self.require_account()

        def integer_param(name, default):
            try:
                return int(request.query_params.get(name, default))
            except (TypeError, ValueError):
                return default

        limit = integer_param("limit", 50)
        limit = min(limit, 100) if limit > 0 else 50
        offset = max(integer_param("offset", 0), 0)
        sessions = (
            Session.objects.filter(account_id=request.user.account_id)
            .select_related("transcript")
            .prefetch_related("outputs")
            .order_by("-created_at", "-id")[offset : offset + limit]
        )
        return Response(
            {"scribe_sessions": [serialize_session(session) for session in sessions]}
        )


class SessionDetail(SessionAPIView):
    def get(self, request, session_id):
        session = self.find_session(session_id)
        status = {"completed": 200, "failed": 200, "partial": 206}.get(
            session.status, 202
        )
        return Response(serialize_session(session), status=status)


class AudioUpload(SessionAPIView):
    parser_classes = [MultiPartParser]

    def post(self, request, session_id):
        session = self.find_session(session_id)
        check_expiry(session)
        session = store_audio(session.pk, request.FILES.get("audio"))
        return Response({"id": session.pk, "status": session.status})


class CommitSession(SessionAPIView):
    def post(self, request, session_id):
        session = self.find_session(session_id)
        check_expiry(session)
        if not session.audio_files.exists():
            raise SessionError(
                "No audio uploaded for this session", code="audio_upload_failed"
            )

        def commit():
            return Response(serialize_session(commit_session(session_id)), status=202)

        fingerprint = hashlib.sha256(f"commit:{session_id}".encode()).hexdigest()
        return idempotent_response(request, fingerprint, commit)


class SessionTokens(SessionAPIView):
    def post(self, request, session_id):
        self.require_account()
        session = self.find_session(session_id)
        token, expires_at = mint_session_token(session)
        return Response(
            {"token": token, "expires_at": expires_at.isoformat()}, status=201
        )
