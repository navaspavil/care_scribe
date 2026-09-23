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
from scribe.sessions.models import CareSession, Session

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
                    self.assertEqual(getattr(APIClient(), method)(path).status_code, 404)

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
                    {"scope": "structuring", "transcript": "edited"},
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
