import hashlib

from django.db import connection, transaction
from django.db.models import Max, Sum
from django.utils import timezone
from rest_framework.response import Response

from scribe.sessions.api.errors import SessionError
from scribe.sessions.models import (
    AudioFile,
    IdempotencyRecord,
    OutboxEvent,
    Output,
    ProcessingRun,
    Session,
    session_expiry,
)

MAX_AUDIO_BYTES = 25 * 1024 * 1024
ALLOWED_AUDIO_TYPES = {
    "audio/mpeg",
    "audio/mp4",
    "audio/wav",
    "audio/x-wav",
    "audio/webm",
    "audio/ogg",
    "audio/m4a",
    "audio/aac",
}


def check_expiry(session):
    if session.expired:
        raise SessionError(
            "Scribe session has expired", code="session_expired", status=410
        )


@transaction.atomic
def create_session(token, data):
    session = Session.objects.create(
        account_id=token.account_id,
        api_token=token,
        mode=data["mode"],
        modality=data.get("modality", "pending"),
        language=data.get("language_hint"),
    )
    Output.objects.bulk_create(
        [
            Output(
                session=session,
                output_type=declaration["type"],
                declaration=declaration,
            )
            for declaration in data["outputs"]
        ]
    )
    return session


def store_audio(session_id, upload):
    if upload is None or not hasattr(upload, "chunks"):
        raise SessionError("audio file is required")
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type not in ALLOWED_AUDIO_TYPES:
        raise SessionError("Unsupported audio content type")
    if upload.size > MAX_AUDIO_BYTES:
        raise SessionError("Total audio exceeds 25 MiB", code="audio_upload_failed")
    attachment = None
    try:
        with transaction.atomic():
            session = Session.objects.select_for_update().get(pk=session_id)
            check_expiry(session)
            if session.status not in {Session.Status.CREATED, Session.Status.UPLOADING}:
                raise SessionError("Audio cannot be uploaded in this state", status=409)
            if session.modality not in {"pending", "audio"}:
                raise SessionError(
                    "This endpoint requires an audio session", status=409
                )
            total = session.audio_files.aggregate(total=Sum("byte_size"))["total"] or 0
            if total + upload.size > MAX_AUDIO_BYTES:
                raise SessionError(
                    "Total audio exceeds 25 MiB", code="audio_upload_failed"
                )
            attachment = AudioFile(
                session=session,
                filename=upload.name,
                content_type=content_type,
                byte_size=upload.size,
            )
            attachment.data.save(upload.name, upload, save=False)
            attachment.save()
            session.modality = "audio"
            session.status = Session.Status.UPLOADING
            session.save(update_fields=["modality", "status", "updated_at"])
            return session
    except Exception:
        if attachment is not None and attachment.data.name:
            attachment.data.delete(save=False)
        raise


@transaction.atomic
def commit_session(session_id):
    session = Session.objects.select_for_update().get(pk=session_id)
    check_expiry(session)
    if not session.audio_files.exists():
        raise SessionError(
            "No audio uploaded for this session", code="audio_upload_failed"
        )
    if session.status not in {"created", "uploading", "failed", "partial"}:
        raise SessionError("Session cannot be committed in this state", status=409)
    number = (session.runs.aggregate(number=Max("number"))["number"] or 0) + 1
    run = ProcessingRun.objects.create(session=session, number=number)
    OutboxEvent.objects.create(run=run)
    session.status = Session.Status.PROCESSING
    session.save(update_fields=["status", "updated_at"])
    return session


def idempotent_response(request, fingerprint, action):
    key = request.headers.get("Idempotency-Key")
    if not key or request.auth is None:
        return action()
    if len(key) > 255:
        raise SessionError("Idempotency-Key is too long")
    digest = hashlib.sha256(f"{request.auth.pk}:{key}".encode()).digest()
    lock_id = int.from_bytes(digest[:8], byteorder="big", signed=True)
    with transaction.atomic():
        with connection.cursor() as cursor:
            cursor.execute("SELECT pg_try_advisory_xact_lock(%s)", [lock_id])
            if not cursor.fetchone()[0]:
                raise SessionError(
                    "Request is in progress", code="idempotency_in_progress", status=409
                )
        record = IdempotencyRecord.objects.filter(token=request.auth, key=key).first()
        if record and record.expires_at <= timezone.now():
            record.delete()
            record = None
        if record:
            if record.fingerprint != fingerprint:
                raise SessionError(
                    "Idempotency-Key was used for another request", status=409
                )
            if record.response is None:
                raise SessionError(
                    "Request is in progress", code="idempotency_in_progress", status=409
                )
            return Response(record.response, status=record.status_code)
        response = action()
        IdempotencyRecord.objects.create(
            token=request.auth,
            key=key,
            fingerprint=fingerprint,
            response=response.data,
            status_code=response.status_code,
            expires_at=session_expiry(),
        )
        return response
