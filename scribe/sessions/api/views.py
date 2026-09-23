from rest_framework import serializers
from rest_framework.parsers import JSONParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from scribe.accounts.authentication import BearerAuthentication
from scribe.sessions.api.errors import SessionError, handle_exception
from scribe.sessions.api.serializers import serialize_session
from scribe.sessions.models import CareSession, Session
from scribe.sessions.services import (
    check_expiry,
    commit_session,
    has_audio,
    retry_full_recording,
    retry_structuring,
    store_part,
)


class SessionAPIView(APIView):
    authentication_classes = [BearerAuthentication]
    parser_classes = [JSONParser]

    def get_exception_handler(self):
        return handle_exception

    def find_session(self, session_id):
        principal = self.request.user
        if principal.session_id != session_id:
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


class SessionDetail(SessionAPIView):
    def get(self, request, session_id):
        session = self.find_session(session_id)
        status = {"completed": 200, "failed": 200, "partial": 206}.get(
            session.status, 202
        )
        return Response(serialize_session(session), status=status)


class CommitSession(SessionAPIView):
    def post(self, request, session_id):
        session = self.find_session(session_id)
        check_expiry(session)
        if not has_audio(session):
            raise SessionError(
                "No audio uploaded for this session", code="audio_upload_failed"
            )

        return Response(
            serialize_session(commit_session(session_id, initial_only=True)),
            status=202,
        )


class RetrySession(SessionAPIView):
    def post(self, request, session_id):
        self.find_session(session_id)
        if not isinstance(request.data, dict) or set(request.data) - {
            "scope",
            "transcript",
        }:
            raise SessionError("Retry accepts only scope and transcript")
        if request.data:
            care_session = CareSession.objects.filter(session_id=session_id).exists()
            if not care_session:
                raise SessionError("Scoped retry requires a CARE session")
        scope = request.data.get("scope", "transcription")
        if scope == "structuring":
            if "transcript" in request.data and request.data["transcript"] is None:
                raise SessionError("transcript must be a nonblank string")
            session = retry_structuring(
                session_id, transcript=request.data.get("transcript")
            )
        elif scope == "transcription":
            if "transcript" in request.data:
                raise SessionError(
                    "transcript cannot be supplied with scope=transcription"
                )
            session = retry_full_recording(session_id)
        else:
            raise SessionError("scope must be structuring or transcription")
        return Response(serialize_session(session), status=202)


class PartMetadataSerializer(serializers.Serializer):
    seq = serializers.IntegerField(min_value=0, max_value=2147483647)
    final = serializers.BooleanField(default=False)


class AudioSegmentUpload(SessionAPIView):
    parser_classes = [MultiPartParser]

    def post(self, request, session_id):
        session = self.find_session(session_id)
        metadata = PartMetadataSerializer(data=request.data)
        metadata.is_valid(raise_exception=True)
        part = store_part(
            session.pk,
            request.FILES.get("segment"),
            metadata.validated_data["seq"],
            segment=True,
            final=metadata.validated_data["final"],
        )
        return Response({"received": part.seq})
