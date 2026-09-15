import hashlib

from django.db import IntegrityError, transaction
from django.test import TestCase

from scribe.accounts.models import Account, ApiToken
from scribe.sessions.models import ProcessingRun, Session


class PersistenceTests(TestCase):
    def setUp(self):
        self.account = Account.objects.create(name="Test account")
        self.token, self.secret = ApiToken.issue(self.account)

    def test_token_is_stored_as_digest(self):
        self.assertTrue(self.secret.startswith("msk_live_"))
        self.assertEqual(
            self.token.digest, hashlib.sha256(self.secret.encode()).hexdigest()
        )
        self.assertTrue(self.token.usable)
        self.token.active = False
        self.assertFalse(self.token.usable)

    def test_session_defaults_and_unique_run(self):
        session = Session.objects.create(account=self.account, api_token=self.token)
        self.assertFalse(session.expired)
        self.assertEqual(session.modality, "pending")
        ProcessingRun.objects.create(session=session, number=1)
        with self.assertRaises(IntegrityError), transaction.atomic():
            ProcessingRun.objects.create(session=session, number=1)
        with self.assertRaises(IntegrityError), transaction.atomic():
            ProcessingRun.objects.create(session=session, number=2)
