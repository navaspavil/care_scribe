import uuid
from datetime import timedelta

from django.db import models
from django.utils import timezone

from scribe.storage import get_storage


def session_expiry():
    return timezone.now() + timedelta(hours=24)


def blob_key(instance, filename):
    return uuid.uuid4().hex


class Session(models.Model):
    """
    One recording, from its first segment to the English transcript and the
    form data drawn from it.

    The user and the facility are kept by their Care ids: there is no link
    into Care. Only ``external_id`` leaves the API.
    """

    class Status(models.TextChoices):
        CREATED = "created"
        UPLOADING = "uploading"
        PROCESSING = "processing"
        COMPLETED = "completed"
        PARTIAL = "partial"
        FAILED = "failed"
        EXPIRED = "expired"

    external_id = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    user_external_id = models.UUIDField(db_index=True)
    facility_external_id = models.UUIDField()
    status = models.CharField(max_length=16, choices=Status, default=Status.CREATED)
    mode = models.CharField(max_length=16, default="consultation")
    modality = models.CharField(max_length=16, default="pending")
    # The spoken language the user picked (e.g. "ml"), or empty for unknown.
    # The transcript is always English.
    language = models.CharField(max_length=64, null=True, blank=True)
    transcription_source = models.CharField(max_length=24, default="automatic")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    expires_at = models.DateTimeField(default=session_expiry)

    class Meta:
        db_table = "care_scribe_session"

    def __str__(self):
        return f"Session {self.external_id}"

    @property
    def expired(self):
        return self.expires_at < timezone.now()


class Output(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending"
        SUCCESS = "success"
        PARTIAL = "partial"
        FAILURE = "failure"

    session = models.ForeignKey(
        Session, related_name="outputs", on_delete=models.CASCADE
    )
    output_type = models.CharField(max_length=16)
    declaration = models.JSONField(default=dict)
    status = models.CharField(max_length=16, choices=Status, default=Status.PENDING)
    attempt = models.PositiveIntegerField(default=0)
    result = models.JSONField(default=dict, null=True)
    errors = models.JSONField(default=list)

    class Meta:
        db_table = "care_scribe_output"
        ordering = ["id"]

    def __str__(self):
        return f"Output {self.pk} ({self.output_type})"


class Transcript(models.Model):
    session = models.OneToOneField(
        Session, related_name="transcript", on_delete=models.CASCADE
    )
    text = models.TextField()
    # Always "en": the transcript is translated to English when it is not.
    language = models.CharField(max_length=64, null=True)
    edited = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "care_scribe_transcript"

    def __str__(self):
        return f"Transcript {self.pk}"


class AudioSegment(models.Model):
    """One live segment from the recorder: at most 25 seconds of speech."""

    class Status(models.TextChoices):
        PENDING = "pending"
        TRANSCRIBING = "transcribing"
        DONE = "done"
        FAILED = "failed"

    session = models.ForeignKey(
        Session, related_name="audio_segments", on_delete=models.CASCADE
    )
    seq = models.PositiveIntegerField()
    data = models.FileField(upload_to=blob_key, storage=get_storage, max_length=255)
    filename = models.CharField(max_length=255)
    content_type = models.CharField(max_length=100)
    byte_size = models.PositiveBigIntegerField()
    digest = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(max_length=16, choices=Status, default=Status.PENDING)
    text = models.TextField(blank=True)
    language = models.CharField(max_length=64, null=True)
    # True when the speech-to-text call already returned English (Sarvam's
    # translate mode, or English speech), so the run does not translate again.
    translated = models.BooleanField(default=False)
    error_code = models.CharField(max_length=64, blank=True)
    attempts = models.PositiveIntegerField(default=0)
    lease_token = models.UUIDField(null=True)
    lease_expires_at = models.DateTimeField(null=True)
    available_at = models.DateTimeField(default=timezone.now, db_index=True)
    deliveries = models.PositiveIntegerField(default=0)

    class Meta:
        db_table = "care_scribe_audio_segment"
        ordering = ["seq"]
        constraints = [
            models.UniqueConstraint(
                fields=["session", "seq"], name="care_scribe_unique_segment_seq"
            )
        ]

    def __str__(self):
        return f"Audio segment {self.pk}"


class FullRecording(models.Model):
    """The segments stitched into one WAV, for a retry with scope "transcription"."""

    session = models.OneToOneField(
        Session, related_name="full_recording", on_delete=models.CASCADE
    )
    data = models.FileField(upload_to=blob_key, storage=get_storage, max_length=255)
    byte_size = models.PositiveBigIntegerField()
    source_digest = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "care_scribe_full_recording"

    def __str__(self):
        return f"Full recording {self.pk}"


class ProcessingRun(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending"
        RUNNING = "running"
        FINISHED = "finished"

    session = models.ForeignKey(Session, related_name="runs", on_delete=models.CASCADE)
    number = models.PositiveIntegerField()
    previous_result = models.JSONField(null=True)
    status = models.CharField(max_length=16, choices=Status, default=Status.PENDING)
    lease_token = models.UUIDField(null=True)
    lease_expires_at = models.DateTimeField(null=True)
    attempts = models.PositiveIntegerField(default=0)
    error_code = models.CharField(max_length=64, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True)

    class Meta:
        db_table = "care_scribe_processing_run"
        constraints = [
            models.UniqueConstraint(
                fields=["session", "number"], name="care_scribe_unique_session_run"
            ),
            models.UniqueConstraint(
                fields=["session"],
                condition=models.Q(status__in=["pending", "running"]),
                name="care_scribe_one_active_run",
            ),
        ]

    def __str__(self):
        return f"Run {self.pk} ({self.status})"


class OutboxEvent(models.Model):
    run = models.OneToOneField(
        ProcessingRun, related_name="event", on_delete=models.CASCADE
    )
    available_at = models.DateTimeField(default=timezone.now, db_index=True)
    last_published_at = models.DateTimeField(null=True)
    deliveries = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "care_scribe_outbox_event"

    def __str__(self):
        return f"Outbox event {self.pk}"


class UsageEvent(models.Model):
    # Append-only: every paid call is a row, including a retry and an answer
    # that could not be used.
    session = models.ForeignKey(
        Session, related_name="usage_events", on_delete=models.CASCADE
    )
    run = models.ForeignKey(
        ProcessingRun, null=True, related_name="usage_events", on_delete=models.SET_NULL
    )
    # "stt", "translation" or "extraction".
    function = models.CharField(max_length=16)
    provider = models.CharField(max_length=64, blank=True)
    model = models.CharField(max_length=128, blank=True)
    input_tokens = models.PositiveIntegerField(default=0)
    output_tokens = models.PositiveIntegerField(default=0)
    audio_seconds = models.FloatField(default=0)
    cost = models.DecimalField(max_digits=12, decimal_places=6, default=0)
    # The currency the provider bills in (ISO 4217): "INR" for Sarvam, "USD"
    # for the providers LiteLLM prices. Never converted, so costs in different
    # currencies are never added together.
    currency = models.CharField(max_length=3, default="USD")
    # How long the provider took to answer; null for rows from before it was kept.
    latency_ms = models.PositiveIntegerField(null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "care_scribe_usage_event"
        ordering = ["id"]

    def __str__(self):
        return f"Usage event {self.pk} ({self.function})"
