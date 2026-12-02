from unittest.mock import patch

from rest_framework.test import APIClient

from scribe.models import Session
from scribe.tests.base import ROOT, ScribeAPITestCase, override_plugin


class AccessTests(ScribeAPITestCase):
    def create_payload(self, facility=None, **extra):
        return {
            "facility_id": str((facility or self.facility).external_id),
            "fields": [{"key": "symptom", "type": "string"}],
            "language": ["ml"],
            **extra,
        }

    def test_create_returns_the_session_by_external_id(self):
        response = self.client.post(f"{ROOT}/", self.create_payload(), format="json")
        self.assertEqual(response.status_code, 201, response.data)
        session = Session.objects.get()
        self.assertEqual(response.data["id"], str(session.external_id))
        self.assertEqual(response.data["language"], "ml")
        self.assertEqual(session.user_external_id, self.user.external_id)
        self.assertEqual(session.facility_external_id, self.facility.external_id)
        self.assertEqual(
            [output["type"] for output in response.data["outputs"]],
            ["transcript", "form"],
        )
        self.assertNotIn("id", response.data["outputs"][0])

    def test_requests_without_a_valid_care_token_are_rejected(self):
        # Care's authentication sends no WWW-Authenticate challenge, so DRF
        # answers a missing or invalid token with 403, as for Care's own APIs.
        session = self.api_session()
        anonymous = APIClient()
        self.assertEqual(anonymous.get(self.url(session)).status_code, 403)
        self.assertEqual(
            anonymous.post(
                f"{ROOT}/", self.create_payload(), format="json"
            ).status_code,
            403,
        )
        self.assertEqual(anonymous.get("/api/scribe/config/").status_code, 403)
        anonymous.credentials(HTTP_AUTHORIZATION="Bearer not-a-care-token")
        response = anonymous.get(self.url(session))
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.data["code"], "token_not_valid")
        self.assertEqual(Session.objects.count(), 1)

    def test_user_without_can_use_filly_is_refused(self):
        other = self.create_user()
        facility, _ = self.facility_with_permission(
            other, permissions=("can_read_facility",)
        )
        self.client.force_authenticate(user=other)
        response = self.client.post(
            f"{ROOT}/", self.create_payload(facility=facility), format="json"
        )
        self.assertEqual(response.status_code, 403)
        self.assertFalse(Session.objects.exists())

    def test_facility_the_user_does_not_belong_to_is_refused(self):
        stranger = self.create_user()
        foreign, _ = self.facility_with_permission(stranger)
        response = self.client.post(
            f"{ROOT}/", self.create_payload(facility=foreign), format="json"
        )
        self.assertEqual(response.status_code, 403)
        self.assertFalse(Session.objects.exists())

    def test_unknown_facility_is_not_found(self):
        response = self.client.post(
            f"{ROOT}/",
            {
                **self.create_payload(),
                "facility_id": "00000000-0000-0000-0000-000000000000",
            },
            format="json",
        )
        self.assertEqual(response.status_code, 404)

    def test_another_users_session_is_not_found(self):
        other = self.create_user()
        self.attach_role_facility_organization_user(
            self.organization,
            other,
            self.create_role_with_permissions(["can_use_filly"]),
        )
        session = self.api_session(user_external_id=other.external_id)
        for method, suffix in (
            ("get", ""),
            ("post", "commit/"),
            ("post", "retry/"),
            ("post", "audio/segments/"),
        ):
            with self.subTest(suffix=suffix):
                response = getattr(self.client, method)(self.url(session, suffix))
                self.assertEqual(response.status_code, 404)

    def test_losing_the_permission_closes_existing_sessions(self):
        session = self.api_session()
        self.assertEqual(self.client.get(self.url(session)).status_code, 202)
        with patch("scribe.security.ScribeAccess.can_use_filly", return_value=False):
            self.assertEqual(self.client.get(self.url(session)).status_code, 403)

    def test_malformed_session_id_is_not_found(self):
        self.assertEqual(self.client.get(f"{ROOT}/not-a-uuid/").status_code, 404)

    def test_config_reports_whether_models_are_set(self):
        self.assertEqual(
            self.client.get("/api/scribe/config/").data,
            {"enabled": False, "languages": []},
        )
        with override_plugin(
            STT_MODEL="groq/whisper-large-v3", EXTRACTION_MODEL="openai/gpt-4o-mini"
        ):
            self.assertEqual(
                self.client.get("/api/scribe/config/").data,
                {"enabled": True, "languages": []},
            )
