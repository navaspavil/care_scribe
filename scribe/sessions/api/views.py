import hashlib

from rest_framework import serializers
from rest_framework.exceptions import AuthenticationFailed
from rest_framework.parsers import JSONParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from scribe.accounts.authentication import BearerAuthentication, mint_session_token
from scribe.sessions.api.errors import SessionError, handle_exception
from scribe.sessions.api.serializers import CreateSessionSerializer, serialize_session
from scribe.sessions.models import CareSession, Session
from scribe.sessions.services import (
    check_expiry,
    commit_session,
    create_session,
    has_audio,
    idempotent_response,
    retry_full_recording,
    store_audio,
    store_part,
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
            .prefetch_related("outputs", "audio_segments")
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
            .prefetch_related("outputs", "audio_segments")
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
        if not has_audio(session):
            raise SessionError(
                "No audio uploaded for this session", code="audio_upload_failed"
            )

        def commit():
            return Response(
                serialize_session(commit_session(session_id, initial_only=True)),
                status=202,
            )

        fingerprint = hashlib.sha256(f"commit:{session_id}".encode()).hexdigest()
        return idempotent_response(request, fingerprint, commit)


class RetrySession(SessionAPIView):
    def post(self, request, session_id):
        self.find_session(session_id)
        if request.data:
            care_session = CareSession.objects.filter(session_id=session_id).exists()
            if not care_session or request.data != {"scope": "transcription"}:
                raise SessionError(
                    "Retry always transcribes the full recording. Use transcription retry; edited-transcript retry is not supported."
                )
        fingerprint = hashlib.sha256(
            f"full-recording-retry:{session_id}".encode()
        ).hexdigest()
        return idempotent_response(
            request,
            fingerprint,
            lambda: Response(
                serialize_session(retry_full_recording(session_id)), status=202
            ),
        )


class SessionHistory(SessionAPIView):
    def get(self, request, session_id):
        session = self.find_session(session_id)
        return Response(
            {
                "history": [
                    {
                        "retry_run": run.number,
                        "created_at": run.created_at.isoformat(),
                        "previous_result": run.previous_result,
                    }
                    for run in session.runs.filter(
                        previous_result__isnull=False
                    ).order_by("number")
                ]
            }
        )


class SessionTokens(SessionAPIView):
    def post(self, request, session_id):
        self.require_account()
        session = self.find_session(session_id)
        token, expires_at = mint_session_token(session)
        return Response(
            {"token": token, "expires_at": expires_at.isoformat()}, status=201
        )


class PartMetadataSerializer(serializers.Serializer):
    seq = serializers.IntegerField(min_value=0, max_value=2147483647)
    final = serializers.BooleanField(default=False)


class AudioPartUpload(SessionAPIView):
    parser_classes = [MultiPartParser]
    segment = False

    def post(self, request, session_id):
        session = self.find_session(session_id)
        metadata = PartMetadataSerializer(data=request.data)
        metadata.is_valid(raise_exception=True)
        part = store_part(
            session.pk,
            request.FILES.get("segment" if self.segment else "chunk"),
            metadata.validated_data["seq"],
            segment=self.segment,
            final=metadata.validated_data["final"],
        )
        return Response({"received": part.seq})


class AudioSegmentUpload(AudioPartUpload):
    segment = True


class AudioStatus(SessionAPIView):
    def get(self, request, session_id):
        session = self.find_session(session_id)
        parts = list(session.audio_chunks.values("seq", "final", "byte_size"))
        return Response(
            {
                "received_seqs": [part["seq"] for part in parts],
                "final_seen": any(part["final"] for part in parts),
                "bytes": sum(part["byte_size"] for part in parts),
            }
        )
