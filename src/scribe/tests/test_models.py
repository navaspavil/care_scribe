import uuid

from django.db import IntegrityError, transaction
from django.test import TestCase

from scribe.models import AudioSegment, ProcessingRun, Session


class PersistenceTests(TestCase):
    def session(self):
        return Session.objects.create(
            user_external_id=uuid.uuid4(), facility_external_id=uuid.uuid4()
        )

    def test_session_defaults_and_unique_run(self):
        session = self.session()
        self.assertFalse(session.expired)
        self.assertEqual(session.modality, "pending")
        self.assertEqual(session.transcription_source, "automatic")
        self.assertIsNotNone(session.external_id)
        ProcessingRun.objects.create(session=session, number=1)
        with self.assertRaises(IntegrityError), transaction.atomic():
            ProcessingRun.objects.create(session=session, number=1)
        # Only one pending or running run per session.
        with self.assertRaises(IntegrityError), transaction.atomic():
            ProcessingRun.objects.create(session=session, number=2)

    def test_one_segment_per_sequence(self):
        session = self.session()
        values = {
            "session": session,
            "seq": 0,
            "data": "a",
            "filename": "0.wav",
            "content_type": "audio/wav",
            "byte_size": 1,
            "digest": "0" * 64,
        }
        AudioSegment.objects.create(**values)
        with self.assertRaises(IntegrityError), transaction.atomic():
            AudioSegment.objects.create(**{**values, "data": "b"})
        self.assertFalse(AudioSegment.objects.get().translated)
