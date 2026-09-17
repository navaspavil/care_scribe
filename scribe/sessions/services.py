import hashlib
import logging

from django.db import connection, transaction
from django.db.models import F, Max, Sum
from django.utils import timezone
from rest_framework.response import Response

from scribe.sessions.api.errors import SessionError
from scribe.sessions.models import (
    AudioChunk,
    AudioFile,
    AudioSegment,
    IdempotencyRecord,
    OutboxEvent,
    Output,
    ProcessingRun,
    Session,
    Transcript,
    session_expiry,
)

MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_PART_BYTES = 8 * 1024 * 1024
logger = logging.getLogger(__name__)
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
def commit_session(session_id, *, initial_only=False):
    session = Session.objects.select_for_update().get(pk=session_id)
    check_expiry(session)
    if initial_only and session.status not in {"created", "uploading"}:
        raise SessionError("Use /retry to process a finished session again", status=409)
    if not has_audio(session):
        raise SessionError(
            "No audio uploaded for this session", code="audio_upload_failed"
        )
    if session.status not in {"created", "uploading", "failed", "partial"}:
        raise SessionError("Session cannot be committed in this state", status=409)
    session.audio_segments.filter(status=AudioSegment.Status.FAILED).exclude(
        session__transcription_source="full_recording"
    ).update(
        status=AudioSegment.Status.PENDING,
        attempts=0,
        error_code="",
        available_at=timezone.now(),
        lease_token=None,
        lease_expires_at=None,
    )
    number = (session.runs.aggregate(number=Max("number"))["number"] or 0) + 1
    run = ProcessingRun.objects.create(session=session, number=number)
    OutboxEvent.objects.create(run=run)
    session.status = Session.Status.PROCESSING
    session.save(update_fields=["status", "updated_at"])
    return session


def has_audio(session):
    return (
        session.audio_files.exists()
        or session.audio_chunks.exists()
        or session.audio_segments.exists()
    )


@transaction.atomic
def retry_full_recording(session_id):
    from scribe.sessions.api.serializers import serialize_session

    session = Session.objects.select_for_update().get(pk=session_id)
    if session.status not in {"completed", "partial", "failed"}:
        raise SessionError("Finish the current run before retrying", status=409)
    if not has_audio(session):
        raise SessionError("No stored audio is available", code="audio_upload_failed")
    if session.runs.filter(previous_result__isnull=False).count() >= 3:
        raise SessionError(
            "Full-recording retry limit reached",
            code="retry_limit_exceeded",
            status=429,
        )
    segments = list(session.audio_segments.all())
    if segments:
        if [segment.seq for segment in segments] != list(range(len(segments))):
            raise SessionError(
                "Full-recording retry requires stored segment sequences starting at zero without gaps",
                code="recording_incomplete",
            )
        if any(
            segment.status == AudioSegment.Status.TRANSCRIBING
            and segment.lease_expires_at
            and segment.lease_expires_at > timezone.now()
            for segment in segments
        ):
            raise SessionError("Segment transcription is still in progress", status=409)
        if any(
            segment.content_type not in {"audio/wav", "audio/x-wav"}
            for segment in segments
        ):
            raise SessionError(
                "Full-recording assembly currently supports PCM WAV segments only",
                code="unsupported_recording_format",
            )
    snapshot = serialize_session(session)
    number = (session.runs.aggregate(number=Max("number"))["number"] or 0) + 1
    run = ProcessingRun.objects.create(
        session=session, number=number, previous_result=snapshot
    )
    session.audio_segments.filter(status=AudioSegment.Status.TRANSCRIBING).update(
        status=AudioSegment.Status.FAILED,
        lease_token=None,
        lease_expires_at=None,
        error_code="segment_superseded",
    )
    session.transcription_source = "full_recording"
    session.status = Session.Status.PROCESSING
    session.save(update_fields=["transcription_source", "status", "updated_at"])
    session.outputs.update(
        status=Output.Status.PENDING, result=None, errors=[], attempt=F("attempt") + 1
    )
    Transcript.objects.filter(session=session).delete()
    OutboxEvent.objects.create(run=run)
    return Session.objects.get(pk=session.pk)


def delete_replaced_blob(storage, name):
    try:
        storage.delete(name)
    except Exception as error:
        logger.warning("Replaced audio cleanup failed: %s", type(error).__name__)


def store_part(session_id, upload, seq, *, segment=False, final=False):
    if upload is None or not hasattr(upload, "chunks"):
        raise SessionError("Audio part file is required")
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type not in ALLOWED_AUDIO_TYPES:
        raise SessionError("Unsupported audio content type")
    if not 0 < upload.size <= MAX_PART_BYTES:
        raise SessionError("Audio parts must be nonempty and no larger than 8 MiB")
    if not isinstance(seq, int) or isinstance(seq, bool) or not 0 <= seq <= 2147483647:
        raise SessionError("seq must be a nonnegative integer")
    digest = hashlib.sha256()
    for chunk in upload.chunks():
        digest.update(chunk)
    upload.seek(0)
    model = AudioSegment if segment else AudioChunk
    attachment = None
    new_name = None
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
            parts = model.objects.filter(session=session)
            existing = parts.filter(seq=seq).first()
            total = (
                parts.exclude(seq=seq).aggregate(total=Sum("byte_size"))["total"] or 0
            )
            if total + upload.size > MAX_AUDIO_BYTES:
                raise SessionError(
                    "Total audio part stream exceeds 25 MiB", code="audio_upload_failed"
                )
            if (
                existing
                and existing.digest == digest.hexdigest()
                and existing.content_type == content_type
            ):
                if not segment and existing.final != final:
                    existing.final = final
                    existing.save(update_fields=["final"])
                return existing
            old_name = existing.data.name if existing else None
            attachment = existing or model(session=session, seq=seq)
            attachment.filename = upload.name
            attachment.content_type = content_type
            attachment.byte_size = upload.size
            attachment.digest = digest.hexdigest()
            if segment:
                attachment.status = AudioSegment.Status.PENDING
                attachment.text = ""
                attachment.language = None
                attachment.error_code = ""
                attachment.attempts = 0
                attachment.lease_token = None
                attachment.lease_expires_at = None
                attachment.available_at = timezone.now()
            else:
                attachment.final = final
            attachment.data.save(upload.name, upload, save=False)
            new_name = attachment.data.name
            attachment.save()
            if old_name:
                transaction.on_commit(
                    lambda: delete_replaced_blob(attachment.data.storage, old_name)
                )
            session.modality = "audio"
            session.status = Session.Status.UPLOADING
            session.save(update_fields=["modality", "status", "updated_at"])
            return attachment
    except Exception:
        if new_name:
            attachment.data.storage.delete(new_name)
        raise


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
