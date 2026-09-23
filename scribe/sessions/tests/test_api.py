import json
from datetime import timedelta
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from scribe.accounts.models import Account, ApiToken
from scribe.sessions.models import AudioFile, OutboxEvent, Session

ROOT = "/api/v1/scribe_sessions"


class BatchAPITests(TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.storage_settings = override_settings(MEDIA_ROOT=self.directory.name)
        self.storage_settings.enable()
        self.addCleanup(self.storage_settings.disable)
        self.account = Account.objects.create(name="Clinic")
        self.token, secret = ApiToken.issue(self.account)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")

    def create(self, **kwargs):
        data = {"outputs": [{"type": "transcript"}], **kwargs}
        response = self.client.post(ROOT, data, format="json")
        self.assertEqual(response.status_code, 201, response.data)
        return response.data["id"]

    def upload(self, session_id, content=b"synthetic-audio", content_type="audio/wav"):
        return self.client.post(
            f"{ROOT}/{session_id}/audio",
            {
                "audio": SimpleUploadedFile(
                    "recording.wav", content, content_type=content_type
                )
            },
            format="multipart",
        )

    def test_batch_workflow_and_storage(self):
        session_id = self.create()
        self.assertEqual(self.client.get(f"{ROOT}/{session_id}").status_code, 202)
        self.assertEqual(
            self.upload(session_id, content_type="audio/wav;codecs=pcm").status_code,
            200,
        )
        attachment = AudioFile.objects.get(session_id=session_id)
        self.assertEqual(attachment.content_type, "audio/wav")
        with attachment.data.open("rb") as stored:
            self.assertEqual(stored.read(), b"synthetic-audio")
        response = self.client.post(f"{ROOT}/{session_id}/commit")
        self.assertEqual(response.status_code, 202, response.data)
        self.assertEqual(response.data["status"], "processing")
        self.assertEqual(OutboxEvent.objects.count(), 1)
        self.assertEqual(
            self.client.post(f"{ROOT}/{session_id}/commit").status_code, 409
        )
        self.assertEqual(self.upload(session_id).status_code, 409)

    def test_account_and_scoped_auth(self):
        session_id = self.create()
        other_session_id = self.create()
        response = self.client.post(f"{ROOT}/{session_id}/tokens")
        self.assertEqual(response.status_code, 201)
        browser = APIClient()
        browser.credentials(HTTP_AUTHORIZATION=f"Bearer {response.data['token']}")
        self.assertEqual(browser.get(f"{ROOT}/{session_id}").status_code, 202)
        self.assertEqual(browser.get(f"{ROOT}/{other_session_id}").status_code, 404)
        self.assertEqual(browser.get(ROOT).status_code, 401)
        self.assertEqual(browser.post(f"{ROOT}/{session_id}/tokens").status_code, 401)
        self.assertEqual(browser.get(ROOT).content, b"")
        foreign = Account.objects.create(name="Other clinic")
        unused_token, secret = ApiToken.issue(foreign)
        browser.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
        self.assertEqual(browser.get(f"{ROOT}/{session_id}").status_code, 404)
        self.assertEqual(browser.get(ROOT).data, {"scribe_sessions": []})
        self.assertEqual(APIClient().get(ROOT).content, b"")
        self.assertEqual(APIClient().get(ROOT).status_code, 401)

    def test_idempotency_raw_body_and_commit(self):
        raw = json.dumps({"outputs": [{"type": "transcript"}]})
        headers = {"HTTP_IDEMPOTENCY_KEY": "create-one"}
        first = self.client.post(ROOT, raw, content_type="application/json", **headers)
        replay = self.client.post(ROOT, raw, content_type="application/json", **headers)
        self.assertEqual(first.data, replay.data)
        self.assertEqual(Session.objects.count(), 1)
        conflict = self.client.post(
            ROOT, raw + " ", content_type="application/json", **headers
        )
        self.assertEqual(conflict.status_code, 409)
        session_id = first.data["id"]
        self.upload(session_id)
        url = f"{ROOT}/{session_id}/commit"
        first = self.client.post(url, HTTP_IDEMPOTENCY_KEY="commit-one")
        replay = self.client.post(url, HTTP_IDEMPOTENCY_KEY="commit-one")
        self.assertEqual(first.data, replay.data)
        self.assertEqual(replay.status_code, 202)
        self.assertEqual(OutboxEvent.objects.count(), 1)

    def test_validation_and_limits(self):
        for data in (
            {"outputs": []},
            {"outputs": [{"type": "form"}]},
            {
                "outputs": [
                    {"type": "form", "fields": [{"key": "a", "type": "single_select"}]}
                ]
            },
            {
                "outputs": [{"type": "transcript"}],
                "callback_url": "https://example.org",
            },
        ):
            self.assertEqual(
                self.client.post(ROOT, data, format="json").status_code, 422
            )
        session_id = self.create()
        self.assertEqual(
            self.client.post(f"{ROOT}/{session_id}/commit").status_code, 422
        )
        self.assertEqual(
            self.upload(session_id, content_type="text/plain").status_code, 422
        )
        with patch("scribe.sessions.services.MAX_AUDIO_BYTES", 4):
            self.assertEqual(self.upload(session_id, b"123").status_code, 200)
            self.assertEqual(self.upload(session_id, b"45").status_code, 422)
        self.assertEqual(AudioFile.objects.filter(session_id=session_id).count(), 1)

    def test_expiry_and_terminal_http_codes(self):
        session_id = self.create()
        Session.objects.filter(pk=session_id).update(
            expires_at=timezone.now() - timedelta(seconds=1)
        )
        self.assertEqual(self.upload(session_id).status_code, 410)
        self.assertEqual(
            self.client.post(f"{ROOT}/{session_id}/commit").status_code, 410
        )
        self.assertEqual(self.client.get(f"{ROOT}/{session_id}").status_code, 202)
        for status, http_status in (
            ("failed", 200),
            ("completed", 200),
            ("partial", 206),
        ):
            Session.objects.filter(pk=session_id).update(status=status)
            self.assertEqual(
                self.client.get(f"{ROOT}/{session_id}").status_code, http_status
            )

    def test_invalid_revoked_and_expired_tokens_are_empty_401(self):
        session_id = self.create()
        response = self.client.post(f"{ROOT}/{session_id}/tokens")
        browser = APIClient()
        browser.credentials(HTTP_AUTHORIZATION=f"Bearer {response.data['token']}broken")
        self.assertEqual(browser.get(f"{ROOT}/{session_id}").status_code, 401)
        browser.credentials(HTTP_AUTHORIZATION=f"Bearer {response.data['token']}")
        with patch(
            "scribe.accounts.authentication.timezone.now",
            return_value=timezone.now() + timedelta(minutes=16),
        ):
            self.assertEqual(browser.get(f"{ROOT}/{session_id}").status_code, 401)
        self.token.active = False
        self.token.save()
        response = self.client.get(ROOT)
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.content, b"")

    def test_browser_upload_commit_and_no_idempotency_replay(self):
        session_id = self.create()
        response = self.client.post(f"{ROOT}/{session_id}/tokens")
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {response.data['token']}")
        self.assertEqual(self.upload(session_id).status_code, 200)
        url = f"{ROOT}/{session_id}/commit"
        self.assertEqual(
            self.client.post(url, HTTP_IDEMPOTENCY_KEY="browser").status_code, 202
        )
        self.assertEqual(
            self.client.post(url, HTTP_IDEMPOTENCY_KEY="browser").status_code, 409
        )

    def test_upload_transaction_failure_removes_blob(self):
        from pathlib import Path

        session_id = self.create()
        with patch(
            "scribe.sessions.services.AudioFile.save",
            side_effect=RuntimeError("private detail"),
        ):
            response = self.upload(session_id)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(b"private detail", response.content)
        self.assertFalse(AudioFile.objects.exists())
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_inline_fields_validation_and_deferred_features(self):
        declarations = [
            {"type": "form", "fields": [{"key": "name", "type": "string"}]},
            {"type": "note", "template_ref": "Synthetic note prompt"},
        ]
        self.create(outputs=declarations)
        for data in (
            {
                "outputs": [
                    {"type": "form", "fields": [{"key": "a", "type": "string"}] * 2}
                ]
            },
            {"outputs": [{"type": "form", "page_id": 1}]},
            {"outputs": [{"type": "note", "page_id": 1}]},
            {"outputs": [{"type": "transcript"}], "modality": "document"},
        ):
            self.assertEqual(
                self.client.post(ROOT, data, format="json").status_code, 422
            )
