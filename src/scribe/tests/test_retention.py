import os
from datetime import timedelta
from decimal import Decimal
from unittest.mock import patch

from django.utils import timezone

from scribe.models import Session, Transcript, UsageEvent
from scribe.retention import delete_expired_audio
from scribe.tests.base import ScribeAPITestCase, override_plugin, wav_bytes


class RetentionTests(ScribeAPITestCase):
    plugin = {
        "PIPELINE_BACKEND": "scribe.tests.test_streaming.StreamingPipeline",
        "AUDIO_RETENTION_DAYS": 30,
    }

    def recorded_session(self, days_old, status="completed"):
        """A processed session with two stored segments, created days_old ago."""
        session = self.api_session(outputs=[{"type": "transcript"}, {"type": "note"}])
        for seq in range(2):
            self.store(session, seq, wav_bytes([seq + 1, seq + 2]))
        session.audio_segments.update(status="done", text="Recorded", translated=True)
        Transcript.objects.create(session=session, text="Recorded", language="en")
        session.outputs.update(status="success", result={"note": "Recorded"})
        UsageEvent.objects.create(
            session=session,
            function="stt",
            provider="sarvam",
            audio_seconds=4,
            cost=Decimal("0.03"),
            currency="INR",
        )
        Session.objects.filter(pk=session.pk).update(
            status=status, created_at=timezone.now() - timedelta(days=days_old)
        )
        return Session.objects.get(pk=session.pk)

    def stored_files(self):
        return set(os.listdir(self.storage_root))

    def files_of(self, session):
        return {segment.data.name for segment in session.audio_segments.all()}

    def test_files_older_than_the_retention_are_deleted_and_rows_kept(self):
        old = self.recorded_session(days_old=31)
        recent = self.recorded_session(days_old=29)
        running = self.recorded_session(days_old=31, status="processing")
        old_files = self.files_of(old)

        self.assertEqual(delete_expired_audio(), 2)

        self.assertEqual(
            self.stored_files(), self.files_of(recent) | self.files_of(running)
        )
        self.assertTrue(old_files.isdisjoint(self.stored_files()))
        old.refresh_from_db()
        self.assertIsNotNone(old.audio_deleted_at)
        self.assertEqual(
            list(old.audio_segments.values_list("data", "status", "text")),
            [("", "done", "Recorded"), ("", "done", "Recorded")],
        )
        self.assertEqual(old.transcript.text, "Recorded")
        self.assertEqual(
            old.outputs.get(output_type="note").result, {"note": "Recorded"}
        )
        self.assertEqual(old.usage_events.get().currency, "INR")
        for kept in (recent, running):
            kept.refresh_from_db()
            self.assertIsNone(kept.audio_deleted_at)
        # Nothing is left to delete.
        self.assertEqual(delete_expired_audio(), 0)

    @override_plugin(AUDIO_RETENTION_DAYS=0)
    def test_zero_never_deletes(self):
        session = self.recorded_session(days_old=3650)
        files = self.files_of(session)
        self.assertEqual(delete_expired_audio(), 0)
        self.assertEqual(self.stored_files(), files)
        session.refresh_from_db()
        self.assertIsNone(session.audio_deleted_at)

    def test_a_failed_delete_keeps_the_references_for_the_next_day(self):
        session = self.recorded_session(days_old=31)
        files = self.files_of(session)
        with patch(
            "django.core.files.storage.FileSystemStorage.delete", side_effect=OSError
        ):
            self.assertEqual(delete_expired_audio(), 0)
        session.refresh_from_db()
        self.assertIsNone(session.audio_deleted_at)
        self.assertEqual(self.files_of(session), files)
        self.assertEqual(delete_expired_audio(), 2)
        self.assertEqual(self.stored_files(), set())

    def test_after_deletion_only_a_structuring_retry_is_possible(self):
        session = self.recorded_session(days_old=31)
        delete_expired_audio()
        response = self.client.get(self.url(session))
        session.refresh_from_db()
        self.assertEqual(
            response.data["audio_deleted_at"], session.audio_deleted_at.isoformat()
        )
        self.assertEqual(response.data["transcript"]["text"], "Recorded")
        for scope in ("transcription", None):
            body = {"scope": scope} if scope else None
            response = self.client.post(
                self.url(session, "retry/"), body, format="json"
            )
            self.assertEqual(response.status_code, 410)
            self.assertEqual(response.data["error"]["code"], "audio_deleted")
        self.assertFalse(session.runs.exists())
        response = self.client.post(
            self.url(session, "retry/"), {"scope": "structuring"}, format="json"
        )
        self.assertEqual(response.status_code, 202, response.data)
