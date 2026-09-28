from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from scribe.accounts.authentication import mint_session_token
from scribe.accounts.models import Account, ApiToken
from scribe.sessions.api.serializers import CreateSessionSerializer
from scribe.sessions.models import AudioSegment, OutboxEvent, Session, UsageEvent
from scribe.sessions.services import create_session

ROOT = "/api/v1/scribe_sessions"


class SessionAPITests(TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.storage_settings = override_settings(MEDIA_ROOT=self.directory.name)
        self.storage_settings.enable()
        self.addCleanup(self.storage_settings.disable)
        self.account = Account.objects.create(name="Clinic")
        self.token, self.account_secret = ApiToken.issue(self.account)
        self.client = APIClient()

    def create(self, **kwargs):
        serializer = CreateSessionSerializer(
            data={"outputs": [{"type": "transcript"}], **kwargs}
        )
        serializer.is_valid(raise_exception=True)
        session = create_session(self.token, serializer.validated_data)
        secret, unused_expiry = mint_session_token(session)
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
        return session.pk

    def upload(
        self, session_id, content=b"synthetic-audio", content_type="audio/wav", seq=0
    ):
        return self.client.post(
            f"{ROOT}/{session_id}/audio/segments",
            {
                "seq": seq,
                "segment": SimpleUploadedFile(
                    "recording.wav", content, content_type=content_type
                ),
            },
            format="multipart",
        )

    def test_segment_workflow_and_private_storage(self):
        session_id = self.create()
        self.assertEqual(self.client.get(f"{ROOT}/{session_id}").status_code, 202)
        self.assertEqual(
            self.upload(session_id, content_type="audio/wav;codecs=pcm").status_code,
            200,
        )
        attachment = AudioSegment.objects.get(session_id=session_id)
        self.assertEqual(attachment.content_type, "audio/wav")
        with attachment.data.open("rb") as stored:
            self.assertEqual(stored.read(), b"synthetic-audio")
        response = self.client.post(
            f"{ROOT}/{session_id}/commit", HTTP_IDEMPOTENCY_KEY="browser"
        )
        self.assertEqual(response.status_code, 202, response.data)
        self.assertEqual(response.data["status"], "processing")
        self.assertEqual(OutboxEvent.objects.count(), 1)
        self.assertEqual(
            self.client.post(f"{ROOT}/{session_id}/commit").status_code, 409
        )
        self.assertEqual(
            self.client.post(
                f"{ROOT}/{session_id}/commit", HTTP_IDEMPOTENCY_KEY="browser"
            ).status_code,
            409,
        )
        self.assertEqual(self.upload(session_id).status_code, 409)

    def test_scoped_access_and_account_tokens_rejected(self):
        other_session_id = self.create()
        session_id = self.create()
        self.assertEqual(self.client.get(f"{ROOT}/{session_id}").status_code, 202)
        for path in (
            f"{ROOT}/{other_session_id}",
            f"{ROOT}/{other_session_id}/audio/segments",
            f"{ROOT}/{other_session_id}/commit",
            f"{ROOT}/{other_session_id}/retry",
        ):
            method = "get" if path == f"{ROOT}/{other_session_id}" else "post"
            self.assertEqual(getattr(self.client, method)(path).status_code, 404)
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {self.account_secret}")
        self.assertEqual(self.client.get(f"{ROOT}/{session_id}").status_code, 401)
        foreign = Session.objects.create(
            account=Account.objects.create(name="Other clinic")
        )
        secret, unused_expiry = mint_session_token(foreign)
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
        self.assertEqual(self.client.get(f"{ROOT}/{session_id}").status_code, 404)
        response = APIClient().get(f"{ROOT}/{session_id}")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.content, b"")

    def test_validation_and_limits(self):
        session_id = self.create()
        self.assertEqual(
            self.client.post(f"{ROOT}/{session_id}/commit").status_code, 422
        )
        self.assertEqual(
            self.upload(session_id, content_type="text/plain").status_code, 422
        )
        with patch("scribe.sessions.services.MAX_AUDIO_BYTES", 4):
            self.assertEqual(self.upload(session_id, b"123").status_code, 200)
            self.assertEqual(self.upload(session_id, b"45", seq=1).status_code, 422)
        self.assertEqual(AudioSegment.objects.filter(session_id=session_id).count(), 1)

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

    def test_invalid_expired_and_inactive_account_tokens_are_empty_401(self):
        session_id = self.create()
        secret, unused_expiry = mint_session_token(Session.objects.get(pk=session_id))
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}broken")
        self.assertEqual(self.client.get(f"{ROOT}/{session_id}").status_code, 401)
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
        with patch(
            "scribe.accounts.authentication.timezone.now",
            return_value=timezone.now() + timedelta(minutes=16),
        ):
            self.assertEqual(self.client.get(f"{ROOT}/{session_id}").status_code, 401)
        self.account.active = False
        self.account.save()
        response = self.client.get(f"{ROOT}/{session_id}")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.content, b"")

    def test_upload_transaction_failure_removes_blob(self):
        session_id = self.create()
        with patch(
            "scribe.sessions.services.AudioSegment.save",
            side_effect=RuntimeError("private detail"),
        ):
            response = self.upload(session_id)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(b"private detail", response.content)
        self.assertFalse(AudioSegment.objects.exists())
        self.assertFalse(
            any(path.is_file() for path in Path(self.directory.name).rglob("*"))
        )

    def test_usage_totals_are_reported_by_function(self):
        session_id = self.create()
        UsageEvent.objects.create(
            session_id=session_id, function="stt", audio_seconds=12.5, cost="0.000385"
        )
        UsageEvent.objects.create(
            session_id=session_id,
            function="extraction",
            input_tokens=1000,
            output_tokens=200,
            cost="0.002",
        )
        UsageEvent.objects.create(
            session_id=session_id,
            function="extraction",
            input_tokens=500,
            output_tokens=100,
            cost="0.001",
        )
        usage = self.client.get(f"{ROOT}/{session_id}").data["usage"]
        self.assertEqual(usage["cost"], 0.003385)
        self.assertEqual(usage["total_tokens"], 1800)
        self.assertEqual(usage["audio_seconds"], 12.5)
        self.assertEqual(usage["pages"], 0)
        self.assertEqual(
            usage["by_function"],
            {
                "stt": {
                    "cost": 0.000385,
                    "total_tokens": 0,
                    "audio_seconds": 12.5,
                },
                "extraction": {
                    "cost": 0.003,
                    "total_tokens": 1800,
                    "audio_seconds": 0.0,
                },
            },
        )

    def test_unprocessed_session_reports_zero_usage(self):
        usage = self.client.get(f"{ROOT}/{self.create()}").data["usage"]
        self.assertEqual(usage["cost"], 0)
        self.assertEqual(usage["total_tokens"], 0)
        self.assertEqual(usage["by_function"], {})

    def test_output_validation(self):
        valid = CreateSessionSerializer(
            data={
                "outputs": [
                    {"type": "form", "fields": [{"key": "name", "type": "string"}]},
                    {"type": "note", "template_ref": "Synthetic note prompt"},
                ]
            }
        )
        self.assertTrue(valid.is_valid(), valid.errors)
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
            {
                "outputs": [
                    {"type": "form", "fields": [{"key": "a", "type": "string"}] * 2}
                ]
            },
            {"outputs": [{"type": "form", "page_id": 1}]},
            {"outputs": [{"type": "note", "page_id": 1}]},
            {"outputs": [{"type": "transcript"}], "modality": "document"},
        ):
            with self.subTest(data=data):
                self.assertFalse(CreateSessionSerializer(data=data).is_valid())
