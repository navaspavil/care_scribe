import logging
import uuid
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

from django.conf import settings
from django.core.files import File
from django.db import transaction
from django.db.models import Q
from django.utils import timezone
from django.utils.module_loading import import_string

from scribe.sessions.models import (
    AudioFile,
    AudioSegment,
    OutboxEvent,
    ProcessingRun,
    Session,
)
from scribe.sessions.pipeline import PipelineNotConfigured
from scribe.sessions.usage import record_usage

logger = logging.getLogger(__name__)


def wake_waiting_run(session):
    from scribe.sessions.tasks import schedule_run

    if session.status != Session.Status.PROCESSING:
        return
    if session.transcription_source != "automatic":
        return
    if session.audio_segments.filter(
        status__in=[AudioSegment.Status.PENDING, AudioSegment.Status.TRANSCRIBING]
    ).exists():
        return
    run = session.runs.filter(status=ProcessingRun.Status.PENDING).first()
    if run is not None:
        OutboxEvent.objects.filter(run=run).update(available_at=timezone.now())
        schedule_run(run.pk)


def claim_segment(segment_id):
    reference = AudioSegment.objects.filter(pk=segment_id).values("session_id").first()
    if reference is None:
        return None
    with transaction.atomic():
        session = Session.objects.select_for_update().get(pk=reference["session_id"])
        if session.transcription_source == "full_recording":
            return None
        segment = AudioSegment.objects.select_for_update().get(pk=segment_id)
        if session.status not in {"created", "uploading", "processing"}:
            return None
        if segment.status in {AudioSegment.Status.DONE, AudioSegment.Status.FAILED}:
            return None
        if (
            segment.status == AudioSegment.Status.TRANSCRIBING
            and segment.lease_expires_at > timezone.now()
        ):
            return None
        if segment.attempts >= settings.SCRIBE_RUN_MAX_ATTEMPTS:
            segment.status = AudioSegment.Status.FAILED
            segment.error_code = "segment_retry_exhausted"
            segment.lease_token = None
            segment.lease_expires_at = None
        else:
            segment.status = AudioSegment.Status.TRANSCRIBING
            segment.attempts += 1
            segment.lease_token = uuid.uuid4()
            segment.lease_expires_at = timezone.now() + timedelta(
                seconds=2
                * max(
                    settings.STT_TIMEOUT_SECONDS, settings.STT_SEGMENT_TIMEOUT_SECONDS
                )
                + 60
            )
        segment.save()
        if segment.status == AudioSegment.Status.FAILED:
            wake_waiting_run(session)
        return segment if segment.status == AudioSegment.Status.TRANSCRIBING else None


def finish_segment(segment, **values):
    with transaction.atomic():
        session = Session.objects.select_for_update().get(pk=segment.session_id)
        finished = (
            AudioSegment.objects.filter(
                pk=segment.pk,
                lease_token=segment.lease_token,
                status=AudioSegment.Status.TRANSCRIBING,
                lease_expires_at__gt=timezone.now(),
            ).update(**values, lease_token=None, lease_expires_at=None)
            == 1
        )
        if finished:
            wake_waiting_run(session)
        return finished


def process_segment(segment_id):
    segment = claim_segment(segment_id)
    if segment is None:
        return
    try:
        pipeline = import_string(settings.SCRIBE_PIPELINE_BACKEND)()
        with NamedTemporaryFile(
            suffix=Path(segment.filename).suffix or ".wav"
        ) as audio:
            with segment.data.open("rb") as source:
                for chunk in source.chunks():
                    audio.write(chunk)
            audio.seek(0)
            result = pipeline.transcribe(
                audio, language=segment.session.language, segment=True
            )
        if not isinstance(result.text, str) or not result.text.strip():
            raise ValueError("Empty segment transcription")
        record_usage(segment.session_id, None, result.usage)
        finish_segment(
            segment,
            status=AudioSegment.Status.DONE,
            text=result.text,
            language=result.language,
            error_code="",
        )
    except Exception as error:
        logger.warning("Segment %s failed: %s", segment.pk, type(error).__name__)
        code = (
            "pipeline_not_configured"
            if isinstance(error, PipelineNotConfigured)
            else "transcription_failed"
        )
        finish_segment(
            segment, status=AudioSegment.Status.FAILED, text="", error_code=code
        )


def dispatch_segments(publish, limit=100, *, segment_id=None):
    delivered = 0
    for _unused in range(limit):
        now = timezone.now()
        with transaction.atomic():
            segments = AudioSegment.objects.all()
            if segment_id is not None:
                segments = segments.filter(pk=segment_id)
            segment = (
                segments.select_for_update(skip_locked=True, of=("self",))
                .filter(
                    Q(status=AudioSegment.Status.PENDING)
                    | Q(
                        status=AudioSegment.Status.TRANSCRIBING,
                        lease_expires_at__lte=now,
                    ),
                    session__status__in=["created", "uploading", "processing"],
                    session__transcription_source="automatic",
                    available_at__lte=now,
                )
                .order_by("available_at", "pk")
                .first()
            )
            if segment is None:
                break
            segment.available_at = now + timedelta(seconds=30)
            segment.deliveries += 1
            segment.save(update_fields=["available_at", "deliveries"])
        try:
            publish(segment.pk)
        except Exception as error:
            logger.warning(
                "Segment dispatch %s failed: %s", segment.pk, type(error).__name__
            )
            AudioSegment.objects.filter(pk=segment.pk).update(
                available_at=timezone.now() + timedelta(seconds=5)
            )
            break
        delivered += 1
    return delivered


def assembled_audio(session, run):
    existing = session.audio_files.first()
    if existing:
        return existing
    chunks = list(session.audio_chunks.all())
    if not chunks:
        return None
    attachment = None
    try:
        with NamedTemporaryFile() as assembled:
            for chunk in chunks:
                with chunk.data.open("rb") as source:
                    for data in source.chunks():
                        assembled.write(data)
            size = assembled.tell()
            assembled.seek(0)
            with transaction.atomic():
                Session.objects.select_for_update().get(pk=session.pk)
                if not ProcessingRun.objects.filter(
                    pk=run.pk,
                    lease_token=run.lease_token,
                    status=ProcessingRun.Status.RUNNING,
                    lease_expires_at__gt=timezone.now(),
                ).exists():
                    return None
                existing = session.audio_files.first()
                if existing:
                    return existing
                attachment = AudioFile(
                    session=session,
                    filename=chunks[0].filename,
                    content_type=chunks[0].content_type,
                    byte_size=size,
                )
                attachment.data.save(chunks[0].filename, File(assembled), save=False)
                attachment.save()
        return attachment
    except Exception:
        if attachment is not None and attachment.data.name:
            attachment.data.delete(save=False)
        raise
