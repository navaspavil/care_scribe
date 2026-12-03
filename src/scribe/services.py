import hashlib
import logging

from django.db import transaction
from django.db.models import F, Max, Sum
from django.utils import timezone

from scribe.errors import ScribeError
from scribe.models import (
    AudioSegment,
    OutboxEvent,
    Output,
    ProcessingRun,
    Session,
    Transcript,
)

MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_PART_BYTES = 8 * 1024 * 1024
MAX_RETRIES = 3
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
        raise ScribeError(
            "Scribe session has expired", code="session_expired", status=410
        )


@transaction.atomic
def create_session(data, *, user_external_id, facility_external_id):
    session = Session.objects.create(
        user_external_id=user_external_id,
        facility_external_id=facility_external_id,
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


@transaction.atomic
def commit_session(session_id, *, initial_only=False):
    from scribe.tasks import schedule_run, schedule_segment

    session = Session.objects.select_for_update().get(pk=session_id)
    check_expiry(session)
    if initial_only and session.status not in {"created", "uploading"}:
        raise ScribeError("Use /retry to process a finished session again", status=409)
    if not has_audio(session):
        raise ScribeError(
            "No audio uploaded for this session", code="audio_upload_failed"
        )
    if session.status not in {"created", "uploading", "failed", "partial"}:
        raise ScribeError("Session cannot be committed in this state", status=409)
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
    for segment_id in session.audio_segments.filter(
        status=AudioSegment.Status.PENDING
    ).values_list("pk", flat=True):
        schedule_segment(segment_id)
    schedule_run(run.pk)
    return session


def has_audio(session):
    return session.audio_segments.exists()


@transaction.atomic
def retry_full_recording(session_id):
    """Transcribe the whole recording again.

    With a LiteLLM model, the segments are stitched into one WAV and sent at
    once. Sarvam's synchronous API takes at most 30 seconds of audio, so with
    a Sarvam model every stored segment (25 seconds at most) goes through it
    again instead, and the results are joined as on the first run.
    """
    from scribe.llm import is_sarvam
    from scribe.serializers import serialize_session
    from scribe.settings import plugin_settings
    from scribe.tasks import schedule_run, schedule_segment

    session = Session.objects.select_for_update().get(pk=session_id)
    if session.status not in {"completed", "partial", "failed"}:
        raise ScribeError("Finish the current run before retrying", status=409)
    if session.audio_deleted_at:
        raise ScribeError(
            "The audio was deleted after the retention period",
            code="audio_deleted",
            status=410,
        )
    if not has_audio(session):
        raise ScribeError("No stored audio is available", code="audio_upload_failed")
    if session.outputs.filter(attempt__gte=MAX_RETRIES).exists():
        raise ScribeError(
            "Full-recording retry limit reached",
            code="retry_limit_exceeded",
            status=429,
        )
    by_segment = is_sarvam(plugin_settings.STT_MODEL)
    segments = list(session.audio_segments.all())
    if [segment.seq for segment in segments] != list(range(len(segments))):
        raise ScribeError(
            "Full-recording retry requires stored segment sequences starting at zero without gaps",
            code="recording_incomplete",
        )
    if any(
        segment.status == AudioSegment.Status.TRANSCRIBING
        and segment.lease_expires_at
        and segment.lease_expires_at > timezone.now()
        for segment in segments
    ):
        raise ScribeError("Segment transcription is still in progress", status=409)
    if not by_segment and any(
        segment.content_type not in {"audio/wav", "audio/x-wav"} for segment in segments
    ):
        raise ScribeError(
            "Full-recording assembly currently supports PCM WAV segments only",
            code="unsupported_recording_format",
        )
    snapshot = serialize_session(session)
    number = (session.runs.aggregate(number=Max("number"))["number"] or 0) + 1
    run = ProcessingRun.objects.create(
        session=session, number=number, previous_result=snapshot
    )
    if by_segment:
        session.audio_segments.update(
            status=AudioSegment.Status.PENDING,
            text="",
            language=None,
            translated=False,
            error_code="",
            attempts=0,
            lease_token=None,
            lease_expires_at=None,
            available_at=timezone.now(),
        )
        session.transcription_source = "segment_retry"
    else:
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
    if by_segment:
        for segment in segments:
            schedule_segment(segment.pk)
    schedule_run(run.pk)
    return Session.objects.get(pk=session.pk)


@transaction.atomic
def retry_structuring(session_id, *, transcript=None):
    from scribe.serializers import serialize_session
    from scribe.tasks import schedule_run

    session = Session.objects.select_for_update().get(pk=session_id)
    if session.status not in {"completed", "partial", "failed"}:
        raise ScribeError("Finish the current run before retrying", status=409)
    stored = Transcript.objects.filter(session=session).first()
    if transcript is not None:
        if not isinstance(transcript, str) or not transcript.strip():
            raise ScribeError("transcript must be a nonblank string")
        if len(transcript) > 100_000:
            raise ScribeError("transcript exceeds the 100000-character limit")
    outputs = session.outputs.all()
    if transcript is None:
        outputs = outputs.exclude(output_type="transcript")
    if outputs.filter(attempt__gte=MAX_RETRIES).exists():
        raise ScribeError(
            "Structuring retry limit reached", code="retry_limit_exceeded", status=429
        )
    snapshot = serialize_session(session)
    number = (session.runs.aggregate(number=Max("number"))["number"] or 0) + 1
    run = ProcessingRun.objects.create(
        session=session, number=number, previous_result=snapshot
    )
    if transcript is None:
        pass
    elif stored is None:
        # The transcription failed (say, a segment could not be transcribed),
        # so the clinician's text, written from the partial one Filly shows,
        # becomes the session's transcript.
        Transcript.objects.create(
            session=session, text=transcript, language="en", edited=True
        )
    else:
        stored.text = transcript
        stored.edited = True
        stored.save(update_fields=["text", "edited"])
    outputs.update(
        status=Output.Status.PENDING, result=None, errors=[], attempt=F("attempt") + 1
    )
    session.status = Session.Status.PROCESSING
    session.save(update_fields=["status", "updated_at"])
    OutboxEvent.objects.create(run=run)
    schedule_run(run.pk)
    return Session.objects.get(pk=session.pk)


def delete_replaced_blob(storage, name):
    try:
        storage.delete(name)
    except Exception as error:
        logger.warning("Replaced audio cleanup failed: %s", type(error).__name__)


def store_segment(session_id, upload, seq):
    from scribe.tasks import schedule_segment

    if upload is None or not hasattr(upload, "chunks"):
        raise ScribeError("Audio part file is required")
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type not in ALLOWED_AUDIO_TYPES:
        raise ScribeError("Unsupported audio content type")
    if not 0 < upload.size <= MAX_PART_BYTES:
        raise ScribeError("Audio parts must be nonempty and no larger than 8 MiB")
    if not isinstance(seq, int) or isinstance(seq, bool) or not 0 <= seq <= 2147483647:
        raise ScribeError("seq must be a nonnegative integer")
    digest = hashlib.sha256()
    for chunk in upload.chunks():
        digest.update(chunk)
    upload.seek(0)
    attachment = None
    new_name = None
    try:
        with transaction.atomic():
            session = Session.objects.select_for_update().get(pk=session_id)
            check_expiry(session)
            if session.status not in {Session.Status.CREATED, Session.Status.UPLOADING}:
                raise ScribeError("Audio cannot be uploaded in this state", status=409)
            if session.modality not in {"pending", "audio"}:
                raise ScribeError("This endpoint requires an audio session", status=409)
            parts = AudioSegment.objects.filter(session=session)
            existing = parts.filter(seq=seq).first()
            total = (
                parts.exclude(seq=seq).aggregate(total=Sum("byte_size"))["total"] or 0
            )
            if total + upload.size > MAX_AUDIO_BYTES:
                raise ScribeError(
                    "Total audio part stream exceeds 25 MiB", code="audio_upload_failed"
                )
            if (
                existing
                and existing.digest == digest.hexdigest()
                and existing.content_type == content_type
            ):
                return existing
            old_name = existing.data.name if existing else None
            attachment = existing or AudioSegment(session=session, seq=seq)
            attachment.filename = upload.name
            attachment.content_type = content_type
            attachment.byte_size = upload.size
            attachment.digest = digest.hexdigest()
            attachment.status = AudioSegment.Status.PENDING
            attachment.text = ""
            attachment.language = None
            attachment.translated = False
            attachment.error_code = ""
            attachment.attempts = 0
            attachment.lease_token = None
            attachment.lease_expires_at = None
            attachment.available_at = timezone.now()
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
            schedule_segment(attachment.pk)
            return attachment
    except Exception:
        if new_name:
            attachment.data.storage.delete(new_name)
        raise
