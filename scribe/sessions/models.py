import uuid
from datetime import timedelta

from django.db import models
from django.utils import timezone


def session_expiry():
    return timezone.now() + timedelta(hours=24)


def blob_key(instance, filename):
    return uuid.uuid4().hex


class Session(models.Model):
    class Status(models.TextChoices):
        CREATED = "created"
        UPLOADING = "uploading"
        PROCESSING = "processing"
        COMPLETED = "completed"
        PARTIAL = "partial"
        FAILED = "failed"
        EXPIRED = "expired"

    account = models.ForeignKey("accounts.Account", on_delete=models.PROTECT)
    api_token = models.ForeignKey(
        "accounts.ApiToken", null=True, on_delete=models.SET_NULL
    )
    status = models.CharField(max_length=16, choices=Status, default=Status.CREATED)
    mode = models.CharField(max_length=16, default="consultation")
    modality = models.CharField(max_length=16, default="pending")
    language = models.CharField(max_length=64, null=True, blank=True)
    transcription_source = models.CharField(max_length=24, default="automatic")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    expires_at = models.DateTimeField(default=session_expiry)

    def __str__(self):
        return f"Session {self.pk}"

    @property
    def expired(self):
        return self.expires_at < timezone.now()


class CareSession(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    session = models.OneToOneField(Session, on_delete=models.CASCADE)
    care_url = models.URLField()
    user_id = models.UUIDField()
    facility_id = models.UUIDField()

    def __str__(self):
        return f"CARE session {self.pk}"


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
        ordering = ["id"]

    def __str__(self):
        return f"Output {self.pk} ({self.output_type})"


class AudioFile(models.Model):
    session = models.ForeignKey(
        Session, related_name="audio_files", on_delete=models.CASCADE
    )
    data = models.FileField(upload_to=blob_key, max_length=255)
    filename = models.CharField(max_length=255)
    content_type = models.CharField(max_length=100)
    byte_size = models.PositiveBigIntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["id"]

    def __str__(self):
        return f"Audio file {self.pk}"


class Transcript(models.Model):
    session = models.OneToOneField(
        Session, related_name="transcript", on_delete=models.CASCADE
    )
    text = models.TextField()
    language = models.CharField(max_length=64, null=True)
    edited = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Transcript {self.pk}"


class AudioPart(models.Model):
    session = models.ForeignKey(Session, on_delete=models.CASCADE)
    seq = models.PositiveIntegerField()
    data = models.FileField(upload_to=blob_key, max_length=255)
    filename = models.CharField(max_length=255)
    content_type = models.CharField(max_length=100)
    byte_size = models.PositiveBigIntegerField()
    digest = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        abstract = True
        ordering = ["seq"]


class AudioChunk(AudioPart):
    session = models.ForeignKey(
        Session, related_name="audio_chunks", on_delete=models.CASCADE
    )
    final = models.BooleanField(default=False)

    class Meta(AudioPart.Meta):
        abstract = False
        constraints = [
            models.UniqueConstraint(
                fields=["session", "seq"], name="unique_audio_chunk_seq"
            )
        ]

    def __str__(self):
        return f"Audio chunk {self.pk}"


class AudioSegment(AudioPart):
    class Status(models.TextChoices):
        PENDING = "pending"
        TRANSCRIBING = "transcribing"
        DONE = "done"
        FAILED = "failed"

    session = models.ForeignKey(
        Session, related_name="audio_segments", on_delete=models.CASCADE
    )
    status = models.CharField(max_length=16, choices=Status, default=Status.PENDING)
    text = models.TextField(blank=True)
    language = models.CharField(max_length=64, null=True)
    error_code = models.CharField(max_length=64, blank=True)
    attempts = models.PositiveIntegerField(default=0)
    lease_token = models.UUIDField(null=True)
    lease_expires_at = models.DateTimeField(null=True)
    available_at = models.DateTimeField(default=timezone.now, db_index=True)
    deliveries = models.PositiveIntegerField(default=0)

    class Meta(AudioPart.Meta):
        abstract = False
        constraints = [
            models.UniqueConstraint(
                fields=["session", "seq"], name="unique_audio_segment_seq"
            )
        ]

    def __str__(self):
        return f"Audio segment {self.pk}"


class FullRecording(models.Model):
    session = models.OneToOneField(
        Session, related_name="full_recording", on_delete=models.CASCADE
    )
    data = models.FileField(upload_to=blob_key, max_length=255)
    byte_size = models.PositiveBigIntegerField()
    source_digest = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)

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
        constraints = [
            models.UniqueConstraint(
                fields=["session", "number"], name="unique_session_run"
            ),
            models.UniqueConstraint(
                fields=["session"],
                condition=models.Q(status__in=["pending", "running"]),
                name="one_active_session_run",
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

    def __str__(self):
        return f"Outbox event {self.pk}"


class UsageEvent(models.Model):
    # Append-only: a retry or provider fallback spends again, so rows accumulate.
    session = models.ForeignKey(
        Session, related_name="usage_events", on_delete=models.CASCADE
    )
    run = models.ForeignKey(
        ProcessingRun, null=True, related_name="usage_events", on_delete=models.SET_NULL
    )
    function = models.CharField(max_length=16)
    provider = models.CharField(max_length=64, blank=True)
    model = models.CharField(max_length=128, blank=True)
    input_tokens = models.PositiveIntegerField(default=0)
    output_tokens = models.PositiveIntegerField(default=0)
    audio_seconds = models.FloatField(default=0)
    cost = models.DecimalField(max_digits=12, decimal_places=6, default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["id"]

    def __str__(self):
        return f"Usage event {self.pk} ({self.function})"


class IdempotencyRecord(models.Model):
    token = models.ForeignKey("accounts.ApiToken", on_delete=models.CASCADE)
    key = models.CharField(max_length=255)
    fingerprint = models.CharField(max_length=64)
    response = models.JSONField(null=True)
    status_code = models.PositiveSmallIntegerField(null=True)
    expires_at = models.DateTimeField(default=session_expiry)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["token", "key"], name="unique_token_idempotency_key"
            )
        ]

    def __str__(self):
        return f"Idempotency record {self.pk}"
