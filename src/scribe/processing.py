import logging
import uuid
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

from django.db import transaction
from django.db.models import Q
from django.utils import timezone

from scribe.full_recording import RecordingAssemblyError, full_recording
from scribe.llm import (
    OutputTruncated,
    PipelineNotConfigured,
    TranscriptResult,
    get_pipeline,
    is_english,
)
from scribe.models import (
    AudioSegment,
    OutboxEvent,
    Output,
    ProcessingRun,
    Session,
    Transcript,
)
from scribe.settings import plugin_settings
from scribe.streaming import wake_waiting_run
from scribe.usage import record_usage

logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 3
CONTENT_TYPE_EXTENSIONS = {
    "audio/mpeg": ".mp3",
    "audio/mp4": ".mp4",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/m4a": ".m4a",
    "audio/aac": ".aac",
}


def lease_seconds():
    """Long enough for the slowest single model call, twice over."""
    return (
        2
        * max(
            plugin_settings.STT_TIMEOUT_SECONDS,
            plugin_settings.STT_SEGMENT_TIMEOUT_SECONDS,
            plugin_settings.EXTRACTION_TIMEOUT_SECONDS,
        )
        + 60
    )


def lease_expiry():
    return timezone.now() + timedelta(seconds=lease_seconds())


def claim_run(run_id):
    reference = ProcessingRun.objects.filter(pk=run_id).values("session_id").first()
    if reference is None:
        return None
    with transaction.atomic():
        session = Session.objects.select_for_update().get(pk=reference["session_id"])
        run = ProcessingRun.objects.select_for_update().get(pk=run_id)
        if (
            run.status == ProcessingRun.Status.FINISHED
            or session.status != Session.Status.PROCESSING
        ):
            return None
        if (
            run.status == ProcessingRun.Status.RUNNING
            and run.lease_expires_at > timezone.now()
        ):
            return None
        run.lease_token = uuid.uuid4()
        run.lease_expires_at = lease_expiry()
        run.status = ProcessingRun.Status.RUNNING
        run.attempts += 1
        run.save(
            update_fields=["lease_token", "lease_expires_at", "status", "attempts"]
        )
        return run


def owned_run(run):
    return ProcessingRun.objects.filter(
        pk=run.pk,
        lease_token=run.lease_token,
        status=ProcessingRun.Status.RUNNING,
        lease_expires_at__gt=timezone.now(),
    )


def renew_lease(run):
    return owned_run(run).update(lease_expires_at=lease_expiry()) == 1


def save_if_owned(run, action):
    with transaction.atomic():
        session = Session.objects.select_for_update().get(pk=run.session_id)
        if not owned_run(run).select_for_update().exists():
            return False
        action(session)
        return True


def finalize(run, error_code=""):
    def finish(session):
        statuses = list(session.outputs.values_list("status", flat=True))
        if all(status == Output.Status.SUCCESS for status in statuses):
            session.status = Session.Status.COMPLETED
        elif all(status == Output.Status.FAILURE for status in statuses):
            session.status = Session.Status.FAILED
        else:
            session.status = Session.Status.PARTIAL
        session.save(update_fields=["status", "updated_at"])
        ProcessingRun.objects.filter(pk=run.pk, lease_token=run.lease_token).update(
            status=ProcessingRun.Status.FINISHED,
            finished_at=timezone.now(),
            lease_expires_at=None,
            error_code=error_code,
        )

    return save_if_owned(run, finish)


def fail_remaining(run, code):
    save_if_owned(
        run,
        lambda session: session.outputs.exclude(status=Output.Status.SUCCESS).update(
            status=Output.Status.FAILURE,
            errors=[{"code": code, "message": "Processing could not complete"}],
        ),
    )
    finalize(run, code)


def error_code(error, default):
    return (
        "pipeline_not_configured"
        if isinstance(error, PipelineNotConfigured)
        else "recording_assembly_failed"
        if isinstance(error, RecordingAssemblyError)
        else "output_truncated"
        if isinstance(error, OutputTruncated)
        else default
    )


def record_failed_call(session_id, run, error):
    """A model call that failed after the provider answered is still paid for."""
    record_usage(session_id, run, getattr(error, "usage", None))


def transcribe_run(run, session, scribe):
    """The run's transcript, before it is made English; None once the run is settled."""
    segments = list(session.audio_segments.all())
    if segments and session.transcription_source != "full_recording":
        if any(
            segment.status
            in {AudioSegment.Status.PENDING, AudioSegment.Status.TRANSCRIBING}
            for segment in segments
        ):
            defer_for_segments(run)
            return None
        if any(segment.status != AudioSegment.Status.DONE for segment in segments):
            fail_remaining(run, "segment_transcription_failed")
            return None
        return TranscriptResult(
            # A segment with no words (a cough, noise) adds nothing.
            " ".join(text for segment in segments if (text := segment.text.strip())),
            session.language
            or next(
                (segment.language for segment in segments if segment.language), None
            ),
            translated=all(segment.translated for segment in segments),
        )
    audio = full_recording(session, run) if segments else None
    if audio is None:
        fail_remaining(run, "audio_missing")
        return None
    suffix = Path(getattr(audio, "filename", "full-recording.wav")).suffix.lower() or (
        CONTENT_TYPE_EXTENSIONS.get(getattr(audio, "content_type", "audio/wav"), ".mp3")
    )
    with NamedTemporaryFile(suffix=suffix) as local_audio:
        with audio.data.open("rb") as source:
            for chunk in source.chunks():
                local_audio.write(chunk)
        local_audio.seek(0)
        result = scribe.transcribe(local_audio, language=session.language)
    record_usage(run.session_id, run, result.usage)
    return result


def make_english(run, session, scribe, result):
    """The transcript in English: as it is, or through the extraction model."""
    if result.translated or is_english(session.language):
        return result.text
    if not renew_lease(run):
        return None
    try:
        text, usage = scribe.translate_to_english(result.text, session.language)
    except Exception as error:
        logger.warning("Run %s translation failed: %s", run.pk, type(error).__name__)
        record_failed_call(run.session_id, run, error)
        fail_remaining(run, error_code(error, "translation_failed"))
        return None
    record_usage(run.session_id, run, usage)
    return text


def process_run(run_id):
    run = claim_run(run_id)
    if run is None:
        return
    if run.attempts > MAX_ATTEMPTS:
        fail_remaining(run, "worker_retry_exhausted")
        return
    try:
        scribe = get_pipeline()
        transcript = Transcript.objects.filter(session_id=run.session_id).first()
        if transcript is None:
            session = Session.objects.get(pk=run.session_id)
            result = transcribe_run(run, session, scribe)
            if result is None:
                return
            if not isinstance(result.text, str) or not result.text.strip():
                raise ValueError("Empty transcription")
            english = make_english(run, session, scribe, result)
            if english is None:
                return
            if not save_if_owned(
                run,
                lambda session: Transcript.objects.create(
                    session=session, text=english, language="en"
                ),
            ):
                return
            transcript = Transcript.objects.get(session_id=run.session_id)
        outputs = list(
            Output.objects.filter(session_id=run.session_id).exclude(
                status=Output.Status.SUCCESS
            )
        )
        outputs.sort(key=lambda output: output.output_type != "transcript")
        for output in outputs:
            if not renew_lease(run):
                return
            try:
                if output.output_type == "transcript":
                    data = {"text": transcript.text, "language": transcript.language}
                    status, errors = Output.Status.SUCCESS, []
                else:
                    result = scribe.structure(transcript.text, output.declaration)
                    record_usage(run.session_id, run, result.usage)
                    data, errors = result.data, result.errors
                    status = (
                        Output.Status.SUCCESS if result.valid else Output.Status.PARTIAL
                    )
                values = {"result": data, "status": status, "errors": errors}
            except Exception as error:
                logger.warning("Output %s failed: %s", output.pk, type(error).__name__)
                record_failed_call(run.session_id, run, error)
                values = {
                    "status": Output.Status.FAILURE,
                    "errors": [
                        {
                            "code": error_code(error, "extraction_failed"),
                            "message": "Output processing failed",
                        }
                    ],
                }
            if not save_if_owned(
                run,
                lambda session, output_id=output.pk, values=values: (
                    session.outputs.filter(pk=output_id).update(**values)
                ),
            ):
                return
        finalize(run)
    except Exception as error:
        logger.warning("Run %s failed: %s", run.pk, type(error).__name__)
        record_failed_call(run.session_id, run, error)
        fail_remaining(run, error_code(error, "transcription_failed"))


def defer_for_segments(run):
    def defer(session):
        ProcessingRun.objects.filter(pk=run.pk, lease_token=run.lease_token).update(
            status=ProcessingRun.Status.PENDING,
            attempts=run.attempts - 1,
            lease_token=None,
            lease_expires_at=None,
        )
        OutboxEvent.objects.filter(run=run).update(
            available_at=timezone.now() + timedelta(seconds=5)
        )
        wake_waiting_run(session)

    save_if_owned(run, defer)


def dispatch_outbox(publish, limit=100, *, run_id=None):
    delivered = 0
    for _unused in range(limit):
        now = timezone.now()
        with transaction.atomic():
            events = OutboxEvent.objects.all()
            if run_id is not None:
                events = events.filter(run_id=run_id)
            event = (
                events.select_for_update(skip_locked=True, of=("self",))
                .filter(
                    Q(run__status=ProcessingRun.Status.PENDING)
                    | Q(
                        run__status=ProcessingRun.Status.RUNNING,
                        run__lease_expires_at__lte=now,
                    ),
                    available_at__lte=now,
                )
                .order_by("available_at", "pk")
                .first()
            )
            if event is None:
                break
            event.available_at = now + timedelta(seconds=30)
            event.deliveries += 1
            event.save(update_fields=["available_at", "deliveries"])
        try:
            publish(event.run_id)
        except Exception as error:
            logger.warning(
                "Outbox %s publish failed: %s", event.pk, type(error).__name__
            )
            OutboxEvent.objects.filter(pk=event.pk).update(
                available_at=timezone.now() + timedelta(seconds=5)
            )
            break
        OutboxEvent.objects.filter(pk=event.pk).update(last_published_at=timezone.now())
        delivered += 1
    return delivered
