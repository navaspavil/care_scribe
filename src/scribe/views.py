"""The Scribe API, under /api/scribe/.

Care authenticates every call (its REST framework defaults; Filly sends the
user's Care token), and these views set none of their own. Scribe only checks
permissions: a user sees only their own sessions, and only while they hold
can_use_filly in the session's facility. Errors use the envelope in
errors.py.
"""

from care.facility.models import Facility
from care.security.authorization.base import AuthorizationController
from django.db import transaction
from rest_framework.decorators import action
from rest_framework.exceptions import NotFound, PermissionDenied
from rest_framework.parsers import JSONParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework.viewsets import GenericViewSet

from scribe.checks import missing_models
from scribe.errors import EnvelopeErrors, ScribeError
from scribe.languages import AUTO_DETECT
from scribe.models import Session
from scribe.serializers import (
    CreateRequestSerializer,
    CreateSessionSerializer,
    SegmentSerializer,
    serialize_session,
)
from scribe.services import (
    check_expiry,
    commit_session,
    create_session,
    has_audio,
    retry_full_recording,
    retry_structuring,
    store_segment,
)

POLL_STATUS = {"completed": 200, "failed": 200, "partial": 206}


class HealthView(EnvelopeErrors, APIView):
    """Whether Scribe can take recordings: both models are set. No secrets."""

    def get(self, request):
        return Response({"ok": not missing_models()})


class ScribeSessionViewSet(EnvelopeErrors, GenericViewSet):
    lookup_field = "external_id"
    parser_classes = [JSONParser]

    def get_queryset(self):
        return (
            Session.objects.filter(user_external_id=self.request.user.external_id)
            .select_related("transcript")
            .prefetch_related("outputs", "audio_segments", "usage_events")
        )

    def authorize(self, facility_external_id):
        facility = Facility.objects.filter(external_id=facility_external_id).first()
        if facility is None:
            raise NotFound("Facility not found")
        if not AuthorizationController.call(
            "can_use_filly", self.request.user, facility
        ):
            raise PermissionDenied(
                "You do not have permission to use Scribe in this facility"
            )

    def get_object(self):
        session = super().get_object()
        self.authorize(session.facility_external_id)
        return session

    def reload(self, session):
        return self.get_queryset().get(pk=session.pk)

    def create(self, request):
        incoming = CreateRequestSerializer(data=request.data)
        incoming.is_valid(raise_exception=True)
        data = incoming.validated_data
        self.authorize(data["facility_id"])
        outputs = [{"type": "transcript"}, {"type": "form", "fields": data["fields"]}]
        payload = {"outputs": outputs, "mode": data["mode"]}
        # Auto-detect names no language: the session's stays empty, and the
        # language the segments detect is used.
        if data.get("language") and data["language"][0] != AUTO_DETECT:
            payload["language_hint"] = data["language"][0]
        serializer = CreateSessionSerializer(data=payload)
        serializer.is_valid(raise_exception=True)
        with transaction.atomic():
            session = create_session(
                {**serializer.validated_data, "modality": "audio"},
                user_external_id=request.user.external_id,
                facility_external_id=data["facility_id"],
            )
        return Response(serialize_session(self.reload(session)), status=201)

    def retrieve(self, request, external_id=None):
        session = self.get_object()
        return Response(
            serialize_session(session), status=POLL_STATUS.get(session.status, 202)
        )

    @action(detail=True, methods=["post"])
    def commit(self, request, external_id=None):
        session = self.get_object()
        check_expiry(session)
        if not has_audio(session):
            raise ScribeError(
                "No audio uploaded for this session", code="audio_upload_failed"
            )
        commit_session(session.pk, initial_only=True)
        return Response(serialize_session(self.reload(session)), status=202)

    @action(detail=True, methods=["post"])
    def retry(self, request, external_id=None):
        session = self.get_object()
        if not isinstance(request.data, dict) or set(request.data) - {
            "scope",
            "transcript",
        }:
            raise ScribeError("Retry accepts only scope and transcript")
        scope = request.data.get("scope", "transcription")
        if scope == "structuring":
            if "transcript" in request.data and request.data["transcript"] is None:
                raise ScribeError("transcript must be a nonblank string")
            retry_structuring(session.pk, transcript=request.data.get("transcript"))
        elif scope == "transcription":
            if "transcript" in request.data:
                raise ScribeError(
                    "transcript cannot be supplied with scope=transcription"
                )
            retry_full_recording(session.pk)
        else:
            raise ScribeError("scope must be structuring or transcription")
        return Response(serialize_session(self.reload(session)), status=202)

    @action(
        detail=True,
        methods=["post"],
        url_path="audio/segments",
        parser_classes=[MultiPartParser],
    )
    def segments(self, request, external_id=None):
        session = self.get_object()
        metadata = SegmentSerializer(data=request.data)
        metadata.is_valid(raise_exception=True)
        segment = store_segment(
            session.pk, request.FILES.get("segment"), metadata.validated_data["seq"]
        )
        return Response({"received": segment.seq})
