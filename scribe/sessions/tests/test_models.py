from django.db import IntegrityError, transaction
from django.test import TestCase

from scribe.sessions.models import ProcessingRun, Session


class PersistenceTests(TestCase):
    def test_session_defaults_and_unique_run(self):
        session = Session.objects.create()
        self.assertFalse(session.expired)
        self.assertEqual(session.modality, "pending")
        ProcessingRun.objects.create(session=session, number=1)
        with self.assertRaises(IntegrityError), transaction.atomic():
            ProcessingRun.objects.create(session=session, number=1)
        with self.assertRaises(IntegrityError), transaction.atomic():
            ProcessingRun.objects.create(session=session, number=2)
