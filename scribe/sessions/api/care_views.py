from django.conf import settings
from django.db import transaction
from rest_framework import serializers
from rest_framework.response import Response

from scribe.sessions.api.errors import SessionError
from scribe.sessions.api.serializers import (
    CreateSessionSerializer,
    InlineFieldSerializer,
)
from scribe.sessions.api.views import SessionAPIView
from scribe.sessions.care import CareAuthentication, require_facility
from scribe.sessions.models import CareSession
from scribe.sessions.services import check_expiry, create_session
from scribe.sessions.tokens import mint_session_token


class CareCreateSerializer(serializers.Serializer):
    facility_id = serializers.UUIDField()
    fields = InlineFieldSerializer(many=True, required=False, allow_null=True)
    language = serializers.ListField(
        child=serializers.CharField(max_length=64), required=False, allow_null=True
    )
    mode = serializers.ChoiceField(
        choices=["consultation", "dictation"], default="consultation"
    )


class CareSessionCollection(SessionAPIView):
    authentication_classes = [CareAuthentication]

    def post(self, request):
        incoming = CareCreateSerializer(data=request.data)
        incoming.is_valid(raise_exception=True)
        data = incoming.validated_data
        require_facility(data["facility_id"], request.auth)
        outputs = [{"type": "transcript"}]
        if data.get("fields"):
            outputs.append({"type": "form", "fields": data["fields"]})
        payload = {"outputs": outputs, "mode": data["mode"], "modality": "audio"}
        if data.get("language"):
            payload["language_hint"] = data["language"][0]
        serializer = CreateSessionSerializer(data=payload)
        serializer.is_valid(raise_exception=True)
        with transaction.atomic():
            session = create_session(serializer.validated_data)
            binding = CareSession.objects.create(
                session=session,
                care_url=settings.CARE_API_URL.rstrip("/"),
                user_id=request.user.user_id,
                facility_id=data["facility_id"],
            )
            token, expires_at = mint_session_token(session)
        return Response(
            {
                "session_id": str(binding.pk),
                "medispeak_session_id": str(session.pk),
                "expires_at": session.expires_at.isoformat(),
                "token": token,
                "token_expires_at": expires_at.isoformat(),
            },
            status=201,
        )


class CareSessionToken(SessionAPIView):
    authentication_classes = [CareAuthentication]

    def post(self, request, session_id):
        binding = (
            CareSession.objects.select_related("session")
            .filter(
                pk=session_id,
                user_id=request.user.user_id,
                care_url=settings.CARE_API_URL.rstrip("/"),
            )
            .first()
        )
        if binding is None:
            raise SessionError("Unknown session", code="session_not_found", status=404)
        require_facility(binding.facility_id, request.auth)
        check_expiry(binding.session)
        token, expires_at = mint_session_token(binding.session)
        return Response({"token": token, "expires_at": expires_at.isoformat()})
