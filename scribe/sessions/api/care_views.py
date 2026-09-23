from django.conf import settings
from django.db import transaction
from rest_framework import serializers
from rest_framework.response import Response

from scribe.accounts.authentication import mint_session_token
from scribe.accounts.models import Account
from scribe.sessions.api.errors import SessionError
from scribe.sessions.api.serializers import (
    CreateSessionSerializer,
    InlineFieldSerializer,
)
from scribe.sessions.api.views import SessionAPIView
from scribe.sessions.care import CareAuthentication, require_facility
from scribe.sessions.models import CareSession, Output, Session
from scribe.sessions.services import check_expiry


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
            account = Account.objects.filter(
                pk=settings.CARE_ACCOUNT_ID, active=True
            ).first()
            if account is None:
                raise SessionError("CARE account is not configured", status=503)
            session = Session.objects.create(
                account=account,
                mode=data["mode"],
                modality="audio",
                language=payload.get("language_hint"),
            )
            Output.objects.bulk_create(
                [
                    Output(
                        session=session, output_type=output["type"], declaration=output
                    )
                    for output in serializer.validated_data["outputs"]
                ]
            )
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
            CareSession.objects.select_related("session__account")
            .filter(
                pk=session_id,
                user_id=request.user.user_id,
                care_url=settings.CARE_API_URL.rstrip("/"),
                session__account_id=settings.CARE_ACCOUNT_ID,
                session__account__active=True,
            )
            .first()
        )
        if binding is None:
            raise SessionError("Unknown session", code="session_not_found", status=404)
        require_facility(binding.facility_id, request.auth)
        check_expiry(binding.session)
        token, expires_at = mint_session_token(binding.session)
        return Response({"token": token, "expires_at": expires_at.isoformat()})
