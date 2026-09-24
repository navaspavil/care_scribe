from datetime import timedelta
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import httpx
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import resolve
from django.utils import timezone
from rest_framework.test import APIClient

from scribe.accounts.models import Account
from scribe.sessions.models import CareSession, Session, Transcript
from scribe.sessions.pipeline import OutputResult
from scribe.sessions.processing import process_run
from scribe.sessions.services import store_part
from scribe.sessions.streaming import process_segment
from scribe.sessions.tests.test_full_recording import wav_bytes

ROOT = "/api/v1/scribe/sessions"


@override_settings(CARE_API_URL="")
class CareBridgeTests(TestCase):
    def test_all_client_routes_are_available_under_scribe_v1(self):
        routes = {
            "/api/v1/scribe/sessions": "post",
            "/api/v1/scribe/sessions/00000000-0000-0000-0000-000000000001/token": "post",
            "/api/v1/scribe_sessions/1": "get",
            "/api/v1/scribe_sessions/1/audio/segments": "post",
            "/api/v1/scribe_sessions/1/commit": "post",
            "/api/v1/scribe_sessions/1/retry": "post",
        }
        for path, method in routes.items():
            with self.subTest(path=path):
                self.assertTrue(
                    callable(getattr(resolve(path).func.view_class, method))
                )

    def test_workbench_routes_are_not_exposed(self):
        for path in (
            "/admin/",
            "/admin/login/",
            "/api/v1/scribe_sessions",
            "/api/v1/scribe_sessions/1/audio",
            "/api/v1/scribe_sessions/1/audio/chunks",
            "/api/v1/scribe_sessions/1/audio/status",
            "/api/v1/scribe_sessions/1/history",
            "/api/v1/scribe_sessions/1/tokens",
        ):
            for method in ("get", "post"):
                with self.subTest(path=path, method=method):
                    self.assertEqual(
                        getattr(APIClient(), method)(path).status_code, 404
                    )

    def test_legacy_names_and_v2_are_not_exposed(self):
        for path in (
            "/api/v2/scribe_sessions",
            "/api/v2/scribe_sessions/1",
            "/api/v2/scribe/sessions",
            "/api/care_filly/v1/medispeak/sessions",
            "/api/care_filly/v1/medispeak/sessions/00000000-0000-0000-0000-000000000001/token",
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    APIClient().post(path, {}, format="json").status_code, 404
                )

    @override_settings(CORS_ALLOWED_ORIGINS=["http://localhost:4000"])
    def test_browser_preflight_is_origin_restricted(self):
        client = APIClient()
        for origin, allowed in (
            ("http://localhost:4000", True),
            ("https://untrusted.example", False),
        ):
            response = client.options(
                ROOT,
                HTTP_ORIGIN=origin,
                HTTP_ACCESS_CONTROL_REQUEST_METHOD="POST",
                HTTP_ACCESS_CONTROL_REQUEST_HEADERS="authorization,content-type",
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.get("Access-Control-Allow-Origin"), origin if allowed else None
            )
            self.assertIsNone(response.get("Access-Control-Allow-Credentials"))

    def test_unconfigured_bridge_fails_closed(self):
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION="Bearer synthetic-care-token")
        response = client.post(
            "/api/v1/scribe/sessions",
            {"facility_id": "00000000-0000-0000-0000-000000000001"},
            format="json",
        )
        self.assertEqual(response.status_code, 503)


@override_settings(
    CARE_API_URL="https://care.example", CARE_REQUIRED_PERMISSION="can_use_filly"
)
class AuthenticatedCareBridgeTests(TestCase):
    def setUp(self):
        self.account = Account.objects.create(name="CARE")
        self.settings_override = override_settings(CARE_ACCOUNT_ID=self.account.pk)
        self.settings_override.enable()
        self.addCleanup(self.settings_override.disable)
        self.user_id = str(uuid4())
        self.facility_id = str(uuid4())
        self.permissions = ["can_use_filly"]
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION="Bearer synthetic-care-token")
        self.transport = patch(
            "scribe.sessions.care.httpx.get", side_effect=self.care_response
        )
        self.http_get = self.transport.start()
        self.addCleanup(self.transport.stop)

    def care_response(self, url, **kwargs):
        self.assertTrue(url.startswith("https://care.example/api/v1/"))
        self.assertEqual(
            kwargs["headers"]["Authorization"], "Bearer synthetic-care-token"
        )
        self.assertFalse(kwargs["follow_redirects"])
        data = (
            {"id": self.user_id}
            if url.endswith("getcurrentuser/")
            else {"permissions": self.permissions}
        )
        return httpx.Response(200, json=data, request=httpx.Request("GET", url))

    def create(self, **kwargs):
        return self.client.post(
            ROOT, {"facility_id": self.facility_id, **kwargs}, format="json"
        )

    def test_create_refresh_and_scoped_access(self):
        response = self.create(
            language=["ta", "en"], fields=[{"key": "symptom", "type": "string"}]
        )
        self.assertEqual(response.status_code, 201, response.data)
        self.assertNotIn("scribe_session_id", response.data)
        session = Session.objects.get(pk=response.data["medispeak_session_id"])
        self.assertEqual(session.language, "ta")
        self.assertEqual(session.account_id, self.account.pk)
        self.assertEqual(
            list(session.outputs.values_list("output_type", flat=True)),
            ["transcript", "form"],
        )
        self.assertIsNone(session.api_token)
        browser = APIClient()
        browser.credentials(HTTP_AUTHORIZATION=f"Bearer {response.data['token']}")
        self.assertEqual(
            browser.get(f"/api/v1/scribe_sessions/{session.pk}").status_code, 202
        )
        self.assertEqual(browser.get("/api/v1/scribe_sessions").status_code, 404)
        self.assertEqual(browser.post(ROOT, {}, format="json").status_code, 401)
        refreshed = self.client.post(f"{ROOT}/{response.data['session_id']}/token")
        self.assertEqual(refreshed.status_code, 200, refreshed.data)
        other = Session.objects.create(account=self.account)
        self.assertEqual(
            browser.get(f"/api/v1/scribe_sessions/{other.pk}").status_code, 404
        )

    @override_settings(
        STT_PROVIDER="openai", STT_MODEL="whisper-1", STT_RESPONSE_FORMAT="json"
    )
    def test_frontend_language_reaches_segments_and_full_recording_retries(self):
        cases = (
            ({}, None),
            ({"language": None}, None),
            ({"language": []}, None),
            ({"language": ["auto"]}, None),
            ({"language": ["ml"]}, "ml"),
            ({"language": ["hi"]}, "hi"),
            ({"language": ["ta", "en"]}, "ta"),
        )
        with TemporaryDirectory() as directory, override_settings(MEDIA_ROOT=directory):
            for payload, expected in cases:
                with self.subTest(payload=payload):
                    created = self.create(**payload)
                    self.assertEqual(created.status_code, 201, created.data)
                    session = Session.objects.get(
                        pk=created.data["medispeak_session_id"]
                    )
                    browser = APIClient()
                    browser.credentials(
                        HTTP_AUTHORIZATION=f"Bearer {created.data['token']}"
                    )
                    root = f"/api/v1/scribe_sessions/{session.pk}"
                    audio = wav_bytes([100, 200, 300, 400])
                    uploaded = browser.post(
                        f"{root}/audio/segments",
                        {
                            "seq": 0,
                            "segment": SimpleUploadedFile("0.wav", audio, "audio/wav"),
                        },
                        format="multipart",
                    )
                    self.assertEqual(uploaded.status_code, 200, uploaded.data)
                    with patch(
                        "scribe.sessions.pipeline.litellm.transcription",
                        return_value={"text": "Synthetic transcript", "language": "en"},
                    ) as transcription:
                        process_segment(session.audio_segments.get().pk)
                        self.assertEqual(
                            browser.post(f"{root}/commit").status_code, 202
                        )
                        process_run(session.runs.get().pk)
                        self.assertEqual(transcription.call_count, 1)
                        retried = browser.post(
                            f"{root}/retry", {"scope": "transcription"}, format="json"
                        )
                        self.assertEqual(retried.status_code, 202, retried.data)
                        process_run(session.runs.latest("number").pk)
                        self.assertEqual(transcription.call_count, 2)
                        for call in transcription.call_args_list:
                            if expected is None:
                                self.assertNotIn("language", call.kwargs)
                            else:
                                self.assertEqual(call.kwargs["language"], expected)
                    session.refresh_from_db()
                    self.assertEqual(session.status, "completed")
                    self.assertEqual(
                        browser.get(root).data["language"], session.language
                    )

    @override_settings(
        STT_TASK="translate",
        STT_TRANSLATION_PROVIDER="groq",
        STT_TRANSLATION_MODEL="whisper-large-v3",
        STT_TRANSLATION_API_KEY="synthetic-key",
        STT_TRANSLATION_BASE_URL="https://speech.example/v1",
        STT_TRANSLATION_RESPONSE_FORMAT="json",
    )
    def test_english_translation_reaches_extraction_and_full_recording_retry(self):
        with TemporaryDirectory() as directory, override_settings(MEDIA_ROOT=directory):
            created = self.create(
                language=["ml"], fields=[{"key": "symptom", "type": "string"}]
            )
            self.assertEqual(created.status_code, 201, created.data)
            session = Session.objects.get(pk=created.data["medispeak_session_id"])
            browser = APIClient()
            browser.credentials(HTTP_AUTHORIZATION=f"Bearer {created.data['token']}")
            root = f"/api/v1/scribe_sessions/{session.pk}"
            original = wav_bytes([100, 200, 300, 400])
            uploaded = browser.post(
                f"{root}/audio/segments",
                {
                    "seq": 0,
                    "segment": SimpleUploadedFile("0.wav", original, "audio/wav"),
                },
                format="multipart",
            )
            self.assertEqual(uploaded.status_code, 200, uploaded.data)
            with (
                patch("scribe.sessions.pipeline.OpenAI") as sdk,
                patch(
                    "scribe.sessions.pipeline.litellm.transcription"
                ) as transcription,
                patch(
                    "scribe.sessions.pipeline.LiteLLMPipeline.structure",
                    return_value=OutputResult({"symptom": "Cough for three days"}),
                ) as extraction,
            ):
                translation = (
                    sdk.return_value.__enter__.return_value.audio.translations.create
                )
                translation.return_value = {"text": "Cough for three days."}
                process_segment(session.audio_segments.get().pk)
                self.assertEqual(browser.post(f"{root}/commit").status_code, 202)
                process_run(session.runs.get().pk)
                self.assertEqual(translation.call_count, 1)
                self.assertEqual(
                    browser.post(
                        f"{root}/retry", {"scope": "transcription"}, format="json"
                    ).status_code,
                    202,
                )
                process_run(session.runs.latest("number").pk)
                self.assertEqual(translation.call_count, 2)
                transcription.assert_not_called()
                self.assertEqual(extraction.call_count, 2)
                for call in extraction.call_args_list:
                    self.assertEqual(call.args[0], "Cough for three days.")
                for call in translation.call_args_list:
                    self.assertNotIn("language", call.kwargs)
            session.refresh_from_db()
            self.assertEqual(session.status, "completed")
            self.assertEqual(session.language, "ml")
            self.assertEqual(session.transcript.language, "en")
            self.assertEqual(session.transcript.text, "Cough for three days.")
            self.assertEqual(browser.get(root).data["transcript"]["language"], "en")
            with session.audio_segments.get().data.open("rb") as source:
                self.assertEqual(source.read(), original)

    def test_care_results_keep_client_error_strings(self):
        created = self.create().data
        session = Session.objects.get(pk=created["medispeak_session_id"])
        session.outputs.update(
            errors=[
                {"code": "extraction_failed", "message": "Output processing failed"}
            ]
        )
        browser = APIClient()
        browser.credentials(HTTP_AUTHORIZATION=f"Bearer {created['token']}")
        result = browser.get(f"/api/v1/scribe_sessions/{session.pk}")
        self.assertEqual(
            result.data["outputs"][0]["errors"], ["Output processing failed"]
        )

    def finished_session(self):
        created = self.create(fields=[{"key": "symptom", "type": "string"}]).data
        session = Session.objects.get(pk=created["medispeak_session_id"])
        Transcript.objects.create(session=session, text="Original text", language="en")
        session.outputs.update(status="success", result={"old": "result"})
        session.status = "completed"
        session.save()
        browser = APIClient()
        browser.credentials(HTTP_AUTHORIZATION=f"Bearer {created['token']}")
        root = f"/api/v1/scribe_sessions/{session.pk}"
        return session, browser, root

    def test_edited_transcript_retry_only_extracts_from_corrected_text(self):
        session, browser, root = self.finished_session()
        response = browser.post(
            f"{root}/retry",
            {"scope": "structuring", "transcript": "Corrected synthetic symptom"},
            format="json",
        )
        self.assertEqual(response.status_code, 202, response.data)
        self.assertEqual(
            response.data["transcript"]["text"], "Corrected synthetic symptom"
        )
        run = session.runs.get()
        self.assertEqual(run.previous_result["transcript"]["text"], "Original text")
        with (
            patch("scribe.sessions.pipeline.LiteLLMPipeline.transcribe") as transcribe,
            patch(
                "scribe.sessions.pipeline.LiteLLMPipeline.structure",
                return_value=OutputResult({"symptom": "corrected"}),
            ) as structure,
        ):
            process_run(run.pk)
        transcribe.assert_not_called()
        structure.assert_called_once_with(
            "Corrected synthetic symptom",
            session.outputs.get(output_type="form").declaration,
        )
        session.refresh_from_db()
        self.assertEqual(session.status, "completed")
        self.assertTrue(session.transcript.edited)
        self.assertEqual(session.transcript.language, "en")
        self.assertEqual(
            session.outputs.get(output_type="transcript").result["text"],
            "Corrected synthetic symptom",
        )
        self.assertEqual(
            browser.get(root).data["outputs"][1]["result"], {"symptom": "corrected"}
        )

    def test_invalid_retry_bodies_preserve_previous_results(self):
        session, browser, root = self.finished_session()
        bodies = [
            {"scope": "unknown"},
            {"scope": "transcription", "transcript": "Correction"},
            {"scope": "structuring", "unexpected": True},
            ["structuring"],
        ] + [
            {"scope": "structuring", "transcript": value}
            for value in (None, "", " \n\t", 42, True, {}, [], "x" * 100_001)
        ]
        for index, body in enumerate(bodies):
            with self.subTest(index=index):
                response = browser.post(f"{root}/retry", body, format="json")
                self.assertEqual(response.status_code, 422, response.data)
        session.refresh_from_db()
        self.assertEqual(session.status, "completed")
        self.assertEqual(session.transcript.text, "Original text")
        self.assertFalse(session.transcript.edited)
        self.assertFalse(session.runs.exists())
        self.assertEqual(
            list(session.outputs.values_list("attempt", flat=True)), [0, 0]
        )

    def test_edit_requires_existing_transcript_and_finished_session(self):
        session, browser, root = self.finished_session()
        body = {"scope": "structuring", "transcript": "Correction"}
        for status in ("created", "uploading", "processing"):
            session.status = status
            session.save()
            self.assertEqual(
                browser.post(f"{root}/retry", body, format="json").status_code, 409
            )
        session.status = "failed"
        session.save()
        Transcript.objects.filter(session=session).delete()
        self.assertEqual(
            browser.post(f"{root}/retry", body, format="json").status_code, 422
        )
        self.assertFalse(session.runs.exists())
        self.assertFalse(Transcript.objects.filter(session=session).exists())

    def test_structuring_without_edit_keeps_successful_transcript_output(self):
        session, browser, root = self.finished_session()
        echo = {"text": "Original text", "language": "en"}
        session.outputs.filter(output_type="transcript").update(result=echo, attempt=3)
        response = browser.post(
            f"{root}/retry", {"scope": "structuring"}, format="json"
        )
        self.assertEqual(response.status_code, 202, response.data)
        with (
            patch("scribe.sessions.pipeline.LiteLLMPipeline.transcribe") as transcribe,
            patch(
                "scribe.sessions.pipeline.LiteLLMPipeline.structure",
                return_value=OutputResult({"symptom": "synthetic"}),
            ) as structure,
        ):
            process_run(session.runs.get().pk)
        transcribe.assert_not_called()
        self.assertEqual(structure.call_args.args[0], "Original text")
        output = session.outputs.get(output_type="transcript")
        self.assertEqual(output.result, echo)
        self.assertEqual(output.status, "success")
        self.assertEqual(output.attempt, 3)
        self.assertFalse(Transcript.objects.get(session=session).edited)
        self.assertEqual(session.outputs.get(output_type="form").attempt, 1)
        self.assertEqual(
            browser.post(
                f"{root}/retry",
                {"scope": "structuring", "transcript": "Correction"},
                format="json",
            ).status_code,
            429,
        )

    def test_structuring_retry_limit_and_maximum_text_length(self):
        session, browser, root = self.finished_session()
        body = {"scope": "structuring", "transcript": "x" * 100_000}
        with patch(
            "scribe.sessions.pipeline.LiteLLMPipeline.structure",
            return_value=OutputResult({"symptom": "synthetic"}),
        ):
            for attempt in range(1, 4):
                response = browser.post(f"{root}/retry", body, format="json")
                self.assertEqual(response.status_code, 202, response.data)
                process_run(session.runs.latest("number").pk)
                self.assertEqual(
                    session.outputs.get(output_type="form").attempt, attempt
                )
        response = browser.post(f"{root}/retry", body, format="json")
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.data["error"]["code"], "retry_limit_exceeded")
        self.assertEqual(session.runs.count(), 3)

    def test_structuring_enqueue_failure_rolls_back_correction(self):
        session, browser, root = self.finished_session()
        with patch(
            "scribe.sessions.services.OutboxEvent.objects.create",
            side_effect=RuntimeError,
        ):
            response = browser.post(
                f"{root}/retry",
                {"scope": "structuring", "transcript": "Correction"},
                format="json",
            )
        self.assertEqual(response.status_code, 500)
        session.refresh_from_db()
        self.assertEqual(session.status, "completed")
        self.assertEqual(session.transcript.text, "Original text")
        self.assertFalse(session.transcript.edited)
        self.assertFalse(session.runs.exists())
        for output in session.outputs.all():
            self.assertEqual(output.attempt, 0)
            self.assertEqual(output.result, {"old": "result"})
            self.assertEqual(output.status, "success")

    def test_edit_preserves_original_audio_and_full_recording_retry_source(self):
        session, browser, root = self.finished_session()
        with TemporaryDirectory() as directory, override_settings(MEDIA_ROOT=directory):
            session.status = "uploading"
            session.save()
            segment = store_part(
                session.pk,
                SimpleUploadedFile("0.wav", b"original bytes", "audio/wav"),
                0,
                segment=True,
            )
            session.audio_segments.update(
                status="done", text="Original text", attempts=1
            )
            session.status = "completed"
            session.transcription_source = "full_recording"
            session.save()
            response = browser.post(
                f"{root}/retry",
                {"scope": "structuring", "transcript": "Correction"},
                format="json",
            )
            self.assertEqual(response.status_code, 202)
            with (
                patch(
                    "scribe.sessions.pipeline.LiteLLMPipeline.transcribe"
                ) as transcribe,
                patch("scribe.sessions.processing.full_recording") as assemble,
                patch(
                    "scribe.sessions.pipeline.LiteLLMPipeline.structure",
                    return_value=OutputResult({"symptom": "synthetic"}),
                ),
            ):
                process_run(session.runs.get().pk)
            transcribe.assert_not_called()
            assemble.assert_not_called()
            segment.refresh_from_db()
            self.assertEqual(segment.status, "done")
            self.assertEqual(segment.attempts, 1)
            self.assertEqual(segment.text, "Original text")
            with segment.data.open("rb") as source:
                self.assertEqual(source.read(), b"original bytes")
            session.refresh_from_db()
            self.assertEqual(session.transcription_source, "full_recording")
            session.outputs.filter(output_type="form").update(attempt=3)
            self.assertEqual(
                browser.post(
                    f"{root}/retry", {"scope": "transcription"}, format="json"
                ).status_code,
                429,
            )

    def test_legacy_transcription_retry_reprocesses_full_audio(self):
        created = self.create().data
        browser = APIClient()
        browser.credentials(HTTP_AUTHORIZATION=f"Bearer {created['token']}")
        root = f"/api/v1/scribe_sessions/{created['medispeak_session_id']}"
        with TemporaryDirectory() as directory, override_settings(MEDIA_ROOT=directory):
            uploaded = browser.post(
                f"{root}/audio/segments",
                {
                    "seq": 0,
                    "segment": SimpleUploadedFile(
                        "0.wav", b"synthetic audio", content_type="audio/wav"
                    ),
                },
                format="multipart",
            )
            self.assertEqual(uploaded.status_code, 200)
            self.assertEqual(browser.post(f"{root}/commit").status_code, 202)
            session = Session.objects.get(pk=created["medispeak_session_id"])
            session.runs.update(status="completed")
            session.status = "failed"
            session.save()
            self.assertEqual(
                browser.post(
                    f"{root}/retry",
                    {"scope": "transcription", "transcript": "edited"},
                    format="json",
                ).status_code,
                422,
            )
            retried = browser.post(
                f"{root}/retry", {"scope": "transcription"}, format="json"
            )
            self.assertEqual(retried.status_code, 202, retried.data)
            self.assertEqual(retried.data["transcription_source"], "full_recording")

    def test_denied_facility_and_missing_auth_create_nothing(self):
        for permissions in ([], ["can_create_encounter"]):
            with self.subTest(permissions=permissions):
                self.permissions = permissions
                self.assertEqual(self.create().status_code, 403)
        self.assertEqual(APIClient().post(ROOT, {}, format="json").status_code, 401)
        self.assertFalse(Session.objects.exists())

    def test_refresh_checks_owner_permission_account_and_expiry(self):
        created = self.create().data
        url = f"{ROOT}/{created['session_id']}/token"
        owner = self.user_id
        self.user_id = str(uuid4())
        self.assertEqual(self.client.post(url).status_code, 404)
        self.user_id = owner
        self.permissions = []
        self.assertEqual(self.client.post(url).status_code, 403)
        self.permissions = ["can_use_filly"]
        Session.objects.update(expires_at=timezone.now() - timedelta(seconds=1))
        self.assertEqual(self.client.post(url).status_code, 410)
        self.account.active = False
        self.account.save()
        self.assertEqual(self.client.post(url).status_code, 404)

    def test_upstream_errors_are_sanitized(self):
        for upstream_status, expected in (
            (401, 401),
            (403, 403),
            (404, 403),
            (302, 503),
            (500, 503),
        ):
            self.http_get.side_effect = None
            self.http_get.return_value = httpx.Response(
                upstream_status,
                text="private upstream details",
                request=httpx.Request("GET", "https://care.example"),
            )
            response = self.create()
            self.assertEqual(response.status_code, expected)
            self.assertNotIn(b"private upstream details", response.content)
        self.http_get.side_effect = httpx.ConnectError("private connection details")
        self.assertEqual(self.create().status_code, 503)
        self.assertFalse(CareSession.objects.exists())

    def test_invalid_payload_and_missing_account(self):
        for data in (
            {"facility_id": "../other"},
            {"language": "en"},
            {"fields": [{"key": "x", "type": "unknown"}]},
        ):
            self.assertEqual(self.create(**data).status_code, 422)
        with override_settings(CARE_ACCOUNT_ID=0):
            self.assertEqual(self.create().status_code, 503)
        self.assertFalse(Session.objects.exists())
