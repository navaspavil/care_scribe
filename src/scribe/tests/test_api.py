from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from django.utils import timezone

from scribe.models import AudioSegment, OutboxEvent, Session, UsageEvent
from scribe.serializers import NO_FIELDS, CreateSessionSerializer
from scribe.tests.base import ROOT, ScribeAPITestCase


class SessionAPITests(ScribeAPITestCase):
    def test_segment_workflow_and_private_storage(self):
        session = self.api_session()
        self.assertEqual(self.client.get(self.url(session)).status_code, 202)
        response = self.upload(session, 0, content_type="audio/wav;codecs=pcm")
        self.assertEqual(response.status_code, 200, response.data)
        self.assertEqual(response.data, {"received": 0})
        segment = AudioSegment.objects.get(session=session)
        self.assertEqual(segment.content_type, "audio/wav")
        with segment.data.open("rb") as stored:
            self.assertEqual(stored.read(), b"synthetic-audio")
        response = self.client.post(self.url(session, "commit/"))
        self.assertEqual(response.status_code, 202, response.data)
        self.assertEqual(response.data["status"], "processing")
        self.assertEqual(
            response.data["segments"],
            [{"seq": 0, "status": "pending", "error_code": None}],
        )
        self.assertEqual(OutboxEvent.objects.count(), 1)
        self.assertEqual(
            self.client.post(self.url(session, "commit/")).status_code, 409
        )
        self.assertEqual(self.upload(session, 1).status_code, 409)

    def test_validation_and_limits(self):
        session = self.api_session()
        response = self.client.post(self.url(session, "commit/"))
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.data,
            {
                "error": {
                    "code": "audio_upload_failed",
                    "message": "No audio uploaded for this session",
                }
            },
        )
        self.assertEqual(
            self.upload(session, 0, content_type="text/plain").status_code, 400
        )
        with patch("scribe.services.MAX_AUDIO_BYTES", 4):
            self.assertEqual(self.upload(session, 0, b"123").status_code, 200)
            response = self.upload(session, 1, b"45")
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.data["error"]["code"], "audio_upload_failed")
        self.assertEqual(AudioSegment.objects.filter(session=session).count(), 1)

    def test_invalid_create_payloads_create_nothing(self):
        facility_id = str(self.facility.external_id)
        fields = [{"key": "x", "type": "string"}]
        for data in (
            {"facility_id": "../other", "fields": fields},
            {"facility_id": facility_id, "fields": fields, "language": "en"},
            {"facility_id": facility_id, "fields": [{"key": "x", "type": "unknown"}]},
            {"facility_id": facility_id, "fields": fields * 2},
            {"facility_id": facility_id, "fields": fields, "mode": "unknown"},
        ):
            with self.subTest(data=data):
                response = self.client.post(f"{ROOT}/", data, format="json")
                self.assertEqual(response.status_code, 400, response.data)
        self.assertFalse(Session.objects.exists())

    def test_a_session_needs_fields_to_fill(self):
        facility_id = str(self.facility.external_id)
        for data in (
            {"facility_id": facility_id},
            {"facility_id": facility_id, "fields": None},
            {"facility_id": facility_id, "fields": []},
        ):
            with self.subTest(data=data):
                response = self.client.post(f"{ROOT}/", data, format="json")
                self.assertEqual(response.status_code, 400, response.data)
                self.assertEqual(
                    response.data,
                    {
                        "error": {
                            "code": "validation_error",
                            "message": NO_FIELDS,
                            "details": {"fields": [NO_FIELDS]},
                        }
                    },
                )
        self.assertFalse(Session.objects.exists())
        created = self.client.post(
            f"{ROOT}/",
            {"facility_id": facility_id, "fields": [{"key": "x", "type": "string"}]},
            format="json",
        )
        self.assertEqual(created.status_code, 201, created.data)
        self.assertEqual(
            [output["type"] for output in created.data["outputs"]],
            ["transcript", "form"],
        )

    def test_errors_use_the_envelope_filly_reads(self):
        facility_id = str(self.facility.external_id)
        nested = self.client.post(
            f"{ROOT}/",
            {
                "facility_id": facility_id,
                "fields": [{"key": "a", "type": "string"}, {"key": "b"}],
            },
            format="json",
        )
        self.assertEqual(nested.status_code, 400)
        self.assertEqual(
            nested.data["error"],
            {
                "code": "validation_error",
                "message": "This field is required.",
                "details": {"fields": [{}, {"type": ["This field is required."]}]},
            },
        )
        unknown = self.client.get(f"{ROOT}/{uuid4()}/")
        self.assertEqual(unknown.status_code, 404)
        self.assertEqual(unknown.data["error"]["code"], "not_found")
        with patch("scribe.security.ScribeAccess.can_use_filly", return_value=False):
            refused = self.client.post(
                f"{ROOT}/",
                {
                    "facility_id": facility_id,
                    "fields": [{"key": "a", "type": "string"}],
                },
                format="json",
            )
        self.assertEqual(refused.status_code, 403)
        self.assertEqual(
            refused.data,
            {
                "error": {
                    "code": "permission_denied",
                    "message": "You do not have permission to use Scribe in this facility",
                }
            },
        )

    def test_expiry_and_terminal_http_codes(self):
        session = self.api_session()
        Session.objects.filter(pk=session.pk).update(
            expires_at=timezone.now() - timedelta(seconds=1)
        )
        response = self.upload(session, 0)
        self.assertEqual(response.status_code, 410)
        self.assertEqual(response.data["error"]["code"], "session_expired")
        self.assertEqual(
            self.client.post(self.url(session, "commit/")).status_code, 410
        )
        self.assertEqual(self.client.get(self.url(session)).status_code, 202)
        for status, http_status in (
            ("failed", 200),
            ("completed", 200),
            ("partial", 206),
        ):
            Session.objects.filter(pk=session.pk).update(status=status)
            self.assertEqual(
                self.client.get(self.url(session)).status_code, http_status
            )

    def test_upload_transaction_failure_removes_blob(self):
        session = self.api_session()
        self.client.raise_request_exception = False
        with (
            patch(
                "scribe.services.AudioSegment.save",
                side_effect=RuntimeError("private detail"),
            ),
            self.assertLogs("django.request", "ERROR"),
        ):
            response = self.upload(session, 0)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(b"private detail", response.content)
        self.assertFalse(AudioSegment.objects.exists())
        self.assertFalse(
            any(path.is_file() for path in Path(self.storage_root).rglob("*"))
        )

    def test_usage_totals_are_reported_by_function(self):
        session = self.api_session()
        UsageEvent.objects.create(
            session=session, function="stt", audio_seconds=12.5, cost="0.000385"
        )
        # Sarvam bills in rupees; its cost is never converted or added to dollars.
        for seconds in (20, 10):
            UsageEvent.objects.create(
                session=session,
                function="stt",
                audio_seconds=seconds,
                cost=str(seconds / 60 * 0.49),
                currency="INR",
            )
        UsageEvent.objects.create(
            session=session, function="translation", input_tokens=300, cost="0.0001"
        )
        UsageEvent.objects.create(
            session=session,
            function="extraction",
            input_tokens=1000,
            output_tokens=200,
            cost="0.002",
        )
        UsageEvent.objects.create(
            session=session,
            function="extraction",
            input_tokens=500,
            output_tokens=100,
            cost="0.001",
        )
        usage = self.client.get(self.url(session)).data["usage"]
        self.assertEqual(usage["cost"], {"INR": 0.245, "USD": 0.003485})
        self.assertEqual(usage["total_tokens"], 2100)
        self.assertEqual(usage["audio_seconds"], 42.5)
        self.assertNotIn("pages", usage)
        self.assertEqual(
            usage["by_function"],
            {
                "stt": {
                    "cost": {"INR": 0.245, "USD": 0.000385},
                    "total_tokens": 0,
                    "audio_seconds": 42.5,
                },
                "translation": {
                    "cost": {"USD": 0.0001},
                    "total_tokens": 300,
                    "audio_seconds": 0.0,
                },
                "extraction": {
                    "cost": {"USD": 0.003},
                    "total_tokens": 1800,
                    "audio_seconds": 0.0,
                },
            },
        )

    def test_unprocessed_session_reports_zero_usage(self):
        usage = self.client.get(self.url(self.api_session())).data["usage"]
        self.assertEqual(usage["cost"], {})
        self.assertEqual(usage["total_tokens"], 0)
        self.assertEqual(usage["by_function"], {})

    def test_output_errors_are_client_strings(self):
        session = self.api_session()
        session.outputs.update(
            errors=[
                {"code": "extraction_failed", "message": "Output processing failed"}
            ]
        )
        response = self.client.get(self.url(session))
        self.assertEqual(
            response.data["outputs"][0]["errors"], ["Output processing failed"]
        )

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
                "outputs": [
                    {"type": "form", "fields": [{"key": "a", "type": "string"}] * 2}
                ]
            },
            {"outputs": [{"type": "form", "page_id": 1}]},
            {"outputs": [{"type": "note", "page_id": 1}]},
            {
                "outputs": [
                    {
                        "type": "form",
                        "fields": [
                            {"key": "a", "type": "number", "minimum": 2, "maximum": 1}
                        ],
                    }
                ]
            },
        ):
            with self.subTest(data=data):
                self.assertFalse(CreateSessionSerializer(data=data).is_valid())
