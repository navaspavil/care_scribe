"""Deletes stored audio once it is older than AUDIO_RETENTION_DAYS.

Beat runs it every day at midnight. Only the files go: the session, its
segments (with their text), transcript, outputs, runs and usage are kept, and
the session records when its audio was deleted. 0 keeps audio for ever.
"""

import logging
from datetime import timedelta

from django.db import transaction
from django.db.models import Exists, OuterRef
from django.utils import timezone

from scribe.models import AudioSegment, Session
from scribe.settings import plugin_settings

logger = logging.getLogger(__name__)


def sessions_past_retention(now):
    days = plugin_settings.AUDIO_RETENTION_DAYS
    if days <= 0:
        return Session.objects.none()
    stored = AudioSegment.objects.filter(session=OuterRef("pk")).exclude(data="")
    return (
        Session.objects.filter(
            created_at__lt=now - timedelta(days=days), audio_deleted_at__isnull=True
        )
        # A run still reads the audio; a later day deletes it.
        .exclude(status=Session.Status.PROCESSING)
        .filter(Exists(stored))
    )


def delete_expired_audio():
    """Deletes the audio of every session past the retention; returns the
    number of files deleted."""
    now = timezone.now()
    deleted = 0
    for session_id in list(sessions_past_retention(now).values_list("pk", flat=True)):
        try:
            deleted += delete_session_audio(session_id, now)
        except Exception as error:
            # The session keeps its file references and is tried again the
            # next day; deleting a file twice is harmless.
            logger.warning(
                "Audio of session %s not deleted: %s", session_id, type(error).__name__
            )
    if deleted:
        logger.info("Deleted %s audio files past retention", deleted)
    return deleted


@transaction.atomic
def delete_session_audio(session_id, now):
    # Locked, so a transcription retry cannot start while its files go.
    session = Session.objects.select_for_update().get(pk=session_id)
    if session.status == Session.Status.PROCESSING:
        return 0
    segments = list(session.audio_segments.exclude(data=""))
    for segment in segments:
        segment.data.storage.delete(segment.data.name)
    AudioSegment.objects.filter(pk__in=[segment.pk for segment in segments]).update(
        data=""
    )
    session.audio_deleted_at = now
    session.save(update_fields=["audio_deleted_at", "updated_at"])
    return len(segments)
