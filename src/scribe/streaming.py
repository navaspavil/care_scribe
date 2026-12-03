import logging
import uuid
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

from django.db import transaction
from django.db.models import Q
from django.utils import timezone

from scribe.llm import PipelineNotConfigured, get_pipeline, is_transient
from scribe.models import (
    AudioSegment,
    OutboxEvent,
    ProcessingRun,
    Session,
)
from scribe.settings import plugin_settings
from scribe.usage import record_usage

logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 3
# Seconds before the second and the third try after a transient failure
# (llm.is_transient). Kept short: Filly stops waiting for the result about
# three minutes after the recording ends.
RETRY_SECONDS = (3, 10)
# "automatic": the first run; "segment_retry": a full retry with Sarvam, which
# transcribes every segment again with the STT_* model.
SEGMENT_SOURCES = ("automatic", "segment_retry")


def wake_waiting_run(session):
    from scribe.tasks import schedule_run

    if session.status != Session.Status.PROCESSING:
        return
    if session.transcription_source not in SEGMENT_SOURCES:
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
        if segment.attempts >= MAX_ATTEMPTS:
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
                    plugin_settings.STT_TIMEOUT_SECONDS,
                    plugin_settings.STT_SEGMENT_TIMEOUT_SECONDS,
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
        scribe = get_pipeline()
        session = segment.session
        with NamedTemporaryFile(
            suffix=Path(segment.filename).suffix or ".wav"
        ) as audio:
            with segment.data.open("rb") as source:
                for chunk in source.chunks():
                    audio.write(chunk)
            audio.seek(0)
            result = scribe.transcribe(
                audio,
                language=session.language,
                segment=session.transcription_source != "segment_retry",
            )
        record_usage(segment.session_id, None, result.usage)
        if not isinstance(result.text, str):
            raise ValueError("Invalid segment transcription")
        # Empty text (a cough, background noise) still finishes the segment:
        # it adds nothing to the transcript, and the session goes on.
        finish_segment(
            segment,
            status=AudioSegment.Status.DONE,
            text=result.text,
            language=result.language,
            translated=result.translated,
            error_code="",
        )
    except Exception as error:
        logger.warning("Segment %s failed: %s", segment.pk, type(error).__name__)
        # A provider answer that could not be used is still paid for.
        record_usage(segment.session_id, None, getattr(error, "usage", None))
        code = (
            "pipeline_not_configured"
            if isinstance(error, PipelineNotConfigured)
            else "transcription_failed"
        )
        if is_transient(error) and segment.attempts < MAX_ATTEMPTS:
            # The segment relay tries it again once the delay has passed; the
            # waiting run keeps waiting, since the segment is pending.
            finish_segment(
                segment,
                status=AudioSegment.Status.PENDING,
                error_code=code,
                available_at=timezone.now()
                + timedelta(seconds=RETRY_SECONDS[segment.attempts - 1]),
            )
            return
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
                    session__transcription_source__in=SEGMENT_SOURCES,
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
