import json
from io import BytesIO
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings

from scribe.accounts.models import Account, ApiToken
from scribe.sessions.pipeline import (
    OpenAICompatiblePipeline,
    PipelineNotConfigured,
    ProviderResponseError,
)
from scribe.sessions.processing import process_run
from scribe.sessions.schema import build_schemas, parse_json, validate_output
from scribe.sessions.services import commit_session, create_session, store_audio

FORM = {
    "type": "form",
    "fields": [
        {"key": "complaint", "type": "string"},
        {"key": "days", "type": "number", "minimum": 0, "maximum": 30},
        {"key": "fever", "type": "boolean"},
        {"key": "severity", "type": "single_select", "enum": ["mild", "severe"]},
        {"key": "sites", "type": "multi_select", "enum": ["left", "right"]},
    ],
    "context": {"complaint": "Only the presenting complaint"},
}


def completion(data, *, finish_reason="stop", refusal=None):
    return {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"content": json.dumps(data), "refusal": refusal},
            }
        ]
    }


class ProviderHTTPMixin:
    def mock_http(self, payloads):
        self.requests = []
        client_class = httpx.Client

        def respond(request):
            self.requests.append(request)
            payload = payloads.pop(0)
            if isinstance(payload, Exception):
                raise payload
            if isinstance(payload, httpx.Response):
                return payload
            return httpx.Response(200, json=payload)

        mocked = patch(
            "scribe.sessions.pipeline.httpx.Client",
            side_effect=lambda **kwargs: client_class(
                transport=httpx.MockTransport(respond), **kwargs
            ),
        )
        mocked.start()
        self.addCleanup(mocked.stop)


@override_settings(
    STT_API_KEY="test-stt-key",
    STT_BASE_URL="https://speech.example/v1/",
    STT_MODEL="configured-whisper",
    STT_TIMEOUT_SECONDS=17,
    EXTRACTION_API_KEY="test-extraction-key",
    EXTRACTION_BASE_URL="https://extract.example/v1",
    EXTRACTION_MODEL="configured-extractor",
    EXTRACTION_TIMEOUT_SECONDS=23,
)
class ProviderContractTests(ProviderHTTPMixin, SimpleTestCase):
    def test_strict_form_sends_descriptions_once_in_schema(self):
        declaration = {
            "type": "form",
            "fields": [
                {
                    "key": "care",
                    "type": "single_select",
                    "enum": ["Nurse", "Nurse"],
                    "description": "Only extract explicitly stated care.",
                }
            ],
        }
        self.mock_http([completion({"care": "Nurse"})])
        OpenAICompatiblePipeline().structure("Care by Nurse.", declaration)
        body = json.loads(self.requests[0].content)
        self.assertEqual(
            body["messages"], [{"role": "user", "content": "Care by Nurse."}]
        )
        prop = body["response_format"]["json_schema"]["schema"]["properties"]["care"]
        self.assertEqual(prop["description"], declaration["fields"][0]["description"])
        self.assertEqual(prop["enum"], ["Nurse", None])
        self.assertEqual(
            self.requests[0].content.count(b"Only extract explicitly stated care."), 1
        )

    def test_strict_note_uses_exact_prompt_and_label(self):
        self.mock_http([completion({"note": None})])
        OpenAICompatiblePipeline().structure(
            "Synthetic transcript",
            {"type": "note", "template_ref": "Use SOAP headings"},
        )
        body = json.loads(self.requests[0].content)
        self.assertEqual(
            body["messages"],
            [
                {"role": "system", "content": "Use SOAP headings"},
                {"role": "user", "content": "Synthetic transcript"},
            ],
        )
        self.assertEqual(
            body["response_format"]["json_schema"]["schema"]["properties"]["note"][
                "description"
            ],
            "Clinical note",
        )

    def test_strict_blank_note_prompt_is_omitted(self):
        self.mock_http([completion({"note": None})])
        OpenAICompatiblePipeline().structure(
            "Synthetic transcript", {"type": "note", "template_ref": "  "}
        )
        body = json.loads(self.requests[0].content)
        self.assertEqual(
            body["messages"], [{"role": "user", "content": "Synthetic transcript"}]
        )

    def test_independent_endpoints_credentials_models_and_timeouts(self):
        self.mock_http(
            [
                {"text": "Synthetic transcript", "language": "en"},
                completion({"note": None}),
            ]
        )
        audio = BytesIO(b"unchanged bytes")
        audio.name = "recording.webm"
        pipeline = OpenAICompatiblePipeline()
        pipeline.transcribe(audio, language="ml")
        result = pipeline.structure("Synthetic transcript", {"type": "note"})
        self.assertTrue(result.valid)
        speech, extraction = self.requests
        self.assertEqual(
            str(speech.url), "https://speech.example/v1/audio/transcriptions"
        )
        self.assertEqual(speech.headers["authorization"], "Bearer test-stt-key")
        self.assertIn(b"unchanged bytes", speech.content)
        self.assertIn(b"configured-whisper", speech.content)
        self.assertIn(b'name="language"\r\n\r\nml', speech.content)
        self.assertEqual(speech.extensions["timeout"]["read"], 17)
        self.assertEqual(
            str(extraction.url), "https://extract.example/v1/chat/completions"
        )
        self.assertEqual(
            extraction.headers["authorization"], "Bearer test-extraction-key"
        )
        self.assertEqual(extraction.extensions["timeout"]["read"], 23)
        body = json.loads(extraction.content)
        self.assertEqual(body["model"], "configured-extractor")
        self.assertFalse(body["stream"])
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        self.assertEqual(body["max_completion_tokens"], 4096)

    def test_form_repairs_invalid_bounds_once(self):
        self.mock_http(
            [completion({"days": -1}), completion({"days": 4, "fever": None})]
        )
        result = OpenAICompatiblePipeline().structure("Symptoms for four days.", FORM)
        self.assertTrue(result.valid)
        self.assertEqual(result.data, {"days": 4, "fever": None})
        self.assertEqual(len(self.requests), 2)
        body = json.loads(self.requests[1].content)
        self.assertEqual(len(body["messages"]), 3)
        self.assertIn("minimum", body["messages"][-1]["content"])
        self.assertEqual(
            body["messages"][0], {"role": "user", "content": "Symptoms for four days."}
        )

    def test_second_invalid_result_is_partial_without_third_call(self):
        self.mock_http([completion({"severity": "other"}), completion({"days": -2})])
        result = OpenAICompatiblePipeline().structure("Synthetic transcript", FORM)
        self.assertFalse(result.valid)
        self.assertEqual(result.data, {"days": -2})
        self.assertEqual(result.errors[0]["rule"], "minimum")
        self.assertNotIn("-2", str(result.errors))
        self.assertEqual(len(self.requests), 2)

    def test_refusal_and_truncation_rejected_on_initial_and_repair_calls(self):
        for response in (
            completion({"days": 1}, finish_reason="length"),
            completion({"days": 1}, refusal="refused"),
            completion({"days": 1}, finish_reason="tool_calls"),
        ):
            for repairing in (False, True):
                with self.subTest(response=response, repairing=repairing):
                    payloads = (
                        [completion({"days": -1}), response]
                        if repairing
                        else [response]
                    )
                    self.mock_http(payloads)
                    with self.assertRaises(ProviderResponseError):
                        OpenAICompatiblePipeline().structure(
                            "Synthetic transcript", FORM
                        )
                    self.assertEqual(len(self.requests), 2 if repairing else 1)
                    self.doCleanups()

    def test_bad_provider_json_or_shape_fails_without_repair(self):
        for content in (
            '{"days":',
            "[]",
            "null",
            '{"days":NaN}',
            '{"days":1,"days":2}',
            '{"days":1e999}',
        ):
            with self.subTest(content=content):
                payload = completion({})
                payload["choices"][0]["message"]["content"] = content
                self.mock_http([payload])
                with self.assertRaises(ProviderResponseError):
                    OpenAICompatiblePipeline().structure("Synthetic transcript", FORM)
                self.assertEqual(len(self.requests), 1)
                self.doCleanups()

    def test_http_errors_and_timeout_are_not_retried(self):
        for response in (
            httpx.Response(401, text="secret provider details"),
            httpx.Response(429, headers={"Retry-After": "60"}),
            httpx.Response(500),
            httpx.Response(302, headers={"Location": "https://untrusted.example"}),
            httpx.ReadTimeout("secret timeout details"),
        ):
            with self.subTest(response=response):
                self.mock_http([response])
                with self.assertRaises(httpx.HTTPError):
                    OpenAICompatiblePipeline().structure("Synthetic transcript", FORM)
                self.assertEqual(len(self.requests), 1)
                self.doCleanups()

    def test_invalid_transcripts_are_rejected(self):
        for payload in (
            {"text": " "},
            {"text": 12},
            [],
            {"text": "hello", "language": []},
        ):
            with self.subTest(payload=payload):
                self.mock_http([payload])
                audio = BytesIO(b"audio")
                audio.name = "audio.wav"
                with self.assertRaises(ProviderResponseError):
                    OpenAICompatiblePipeline().transcribe(audio, language="auto")
                self.doCleanups()

    def test_missing_or_invalid_configuration_does_not_make_requests(self):
        for overrides in (
            {"EXTRACTION_API_KEY": ""},
            {"EXTRACTION_PROVIDER": "unknown"},
            {"EXTRACTION_BASE_URL": "file:///tmp/model"},
            {"EXTRACTION_BASE_URL": "https://user:secret@example.com/v1"},
            {"EXTRACTION_TIMEOUT_SECONDS": 0},
            {"EXTRACTION_RESPONSE_FORMAT": "unknown"},
            {"EXTRACTION_MAX_COMPLETION_TOKENS": 0},
        ):
            with self.subTest(overrides=overrides), override_settings(**overrides):
                self.mock_http([])
                with self.assertRaises(PipelineNotConfigured):
                    OpenAICompatiblePipeline().structure("Synthetic transcript", FORM)
                self.assertEqual(self.requests, [])
                self.doCleanups()

    @override_settings(EXTRACTION_RESPONSE_FORMAT="json_object")
    def test_json_mode_and_note_prompt(self):
        self.mock_http([completion({"note": "Synthetic note"})])
        result = OpenAICompatiblePipeline().structure(
            "Synthetic transcript",
            {"type": "note", "template_ref": "Use SOAP headings"},
        )
        self.assertTrue(result.valid)
        body = json.loads(self.requests[0].content)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertIn("Use SOAP headings", body["messages"][1]["content"])
        self.assertIn('"schema"', body["messages"][2]["content"])


class SchemaTests(SimpleTestCase):
    def test_description_fallback_bounds_context_and_enum_parity(self):
        declaration = {
            "type": "form",
            "fields": [
                {
                    "key": "value",
                    "label": "Reading",
                    "description": "  ",
                    "type": "number",
                    "minimum": 0,
                    "maximum": 30,
                },
                {"key": "unlabelled", "label": " ", "type": "string"},
                {
                    "key": "choice",
                    "type": "single_select",
                    "description": "Keep verbatim.",
                    "enum": ["A", "B", "A"],
                },
            ],
            "context": {"value": "Prior reading: 12", "unlabelled": "  "},
        }
        model, local = build_schemas(declaration)
        for schema in (model, local):
            self.assertEqual(
                schema["properties"]["value"]["description"],
                "Reading; Minimum: 0; Maximum: 30; Context: Prior reading: 12",
            )
            self.assertEqual(
                schema["properties"]["unlabelled"]["description"], "unlabelled"
            )
            self.assertEqual(
                schema["properties"]["choice"]["description"], "Keep verbatim."
            )
            self.assertEqual(schema["properties"]["choice"]["enum"], ["A", "B", None])
        self.assertEqual(local["required"], [])
        self.assertEqual(declaration["fields"][2]["enum"], ["A", "B", "A"])

    def test_empty_context_is_omitted_and_false_and_zero_are_preserved(self):
        for context, expected in [
            (None, "Reading"),
            ("", "Reading"),
            ([], "Reading"),
            ({}, "Reading"),
            (False, "Reading; Context: false"),
            (0, "Reading; Context: 0"),
        ]:
            with self.subTest(context=context):
                model, unused_local = build_schemas(
                    {
                        "type": "form",
                        "fields": [
                            {"key": "value", "label": "Reading", "type": "string"}
                        ],
                        "context": {"value": context},
                    }
                )
                self.assertEqual(model["properties"]["value"]["description"], expected)

    def test_nullable_optional_fields_and_separate_model_bounds(self):
        model, local = build_schemas(FORM)
        self.assertEqual(validate_output({}, local), [])
        self.assertEqual(validate_output(dict.fromkeys(model["properties"]), local), [])
        self.assertEqual(model["required"], list(model["properties"]))
        self.assertEqual(local["properties"]["days"]["minimum"], 0)
        self.assertNotIn("minimum", model["properties"]["days"])
        self.assertIn("Minimum: 0", model["properties"]["days"]["description"])
        self.assertIn(
            "presenting complaint", model["properties"]["complaint"]["description"]
        )
        self.assertEqual(FORM["fields"][1]["minimum"], 0)

    def test_types_enums_extra_fields_bounds_and_embedded_json(self):
        unused_model, schema = build_schemas(FORM)
        for data in (
            {"days": True},
            {"days": "4"},
            {"days": 31},
            {"fever": "no"},
            {"severity": "other"},
            {"sites": ["unknown"]},
            {"extra": 1},
            {"complaint": '{"broken":'},
        ):
            with self.subTest(data=data):
                self.assertTrue(validate_output(data, schema))
        self.assertEqual(
            validate_output({"sites": ["left", "right"], "fever": False}, schema), []
        )
        self.assertEqual(validate_output({"complaint": '{"valid":true}'}, schema), [])

    def test_strict_json_parser(self):
        for text in (
            '{"a":Infinity}',
            '{"a":-Infinity}',
            '{"a":1e999}',
            '{"a":0,"a":1}',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_json(text)


@override_settings(
    SCRIBE_PIPELINE_BACKEND="scribe.sessions.pipeline.OpenAICompatiblePipeline",
    STT_API_KEY="test-stt-key",
    EXTRACTION_API_KEY="test-extraction-key",
)
class ProviderWorkerTests(ProviderHTTPMixin, TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        override = override_settings(MEDIA_ROOT=directory.name)
        override.enable()
        self.addCleanup(override.disable)
        account = Account.objects.create(name="Synthetic test account")
        token, unused_secret = ApiToken.issue(account)
        self.session = create_session(
            token,
            {
                "mode": "consultation",
                "outputs": [{"type": "transcript"}, FORM, {"type": "note"}],
            },
        )
        store_audio(
            self.session.pk,
            SimpleUploadedFile("test.wav", b"synthetic bytes", "audio/wav"),
        )
        commit_session(self.session.pk)

    def test_worker_persists_transcript_partial_result_and_recommit(self):
        self.mock_http(
            [
                {"text": "Synthetic transcript", "language": "en"},
                completion({"days": -1}),
                completion({"days": -2}),
                completion({"note": "Synthetic note"}),
                completion({"days": 2}),
            ]
        )
        process_run(self.session.runs.get().pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "partial")
        self.assertEqual(self.session.transcript.text, "Synthetic transcript")
        self.assertEqual(
            list(self.session.outputs.values_list("status", flat=True)),
            ["success", "partial", "success"],
        )
        commit_session(self.session.pk)
        process_run(self.session.runs.latest("number").pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        self.assertEqual(len(self.requests), 5)
        self.assertEqual(
            sum(
                request.url.path.endswith("/audio/transcriptions")
                for request in self.requests
            ),
            1,
        )

    def test_provider_errors_are_sanitized_and_outputs_are_isolated(self):
        self.mock_http(
            [
                {"text": "Synthetic transcript", "language": "en"},
                httpx.Response(500, text="PRIVATE provider payload"),
                completion({"note": "Synthetic note"}),
            ]
        )
        with self.assertLogs("scribe.sessions.processing", level="WARNING") as logs:
            process_run(self.session.runs.get().pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "partial")
        self.assertEqual(
            list(self.session.outputs.values_list("status", flat=True)),
            ["success", "failure", "success"],
        )
        self.assertNotIn("PRIVATE", str(logs.output))
        self.assertNotIn(
            "PRIVATE", str(list(self.session.outputs.values_list("errors", flat=True)))
        )

    @override_settings(STT_API_KEY="")
    def test_missing_stt_key_finishes_explicitly_without_network(self):
        self.mock_http([])
        process_run(self.session.runs.get().pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "failed")
        self.assertEqual(self.session.runs.get().error_code, "pipeline_not_configured")
        self.assertEqual(self.requests, [])


@override_settings(
    STT_API_KEY="test-stt-key",
    EXTRACTION_API_KEY="test-extraction-key",
)
class PipelineTests(SimpleTestCase):
    @patch("scribe.sessions.pipeline.httpx.Client")
    def test_transcription_uses_configured_model_and_original_bytes(self, client):
        response = client.return_value.__enter__.return_value.post.return_value
        response.json.return_value = {"text": "Synthetic cough.", "language": "en"}
        audio = BytesIO(b"original audio bytes")
        audio.name = "test.wav"

        result = OpenAICompatiblePipeline().transcribe(audio, language="auto")

        self.assertEqual(result.text, "Synthetic cough.")
        request = client.return_value.__enter__.return_value.post.call_args
        self.assertEqual(request.kwargs["data"]["model"], "whisper-large-v3")
        self.assertNotIn("language", request.kwargs["data"])
        self.assertIs(request.kwargs["files"]["file"][1], audio)
