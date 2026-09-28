import json
import os
import wave
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

import httpx
import litellm
import openai
from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings

from scribe.accounts.models import Account, ApiToken
from scribe.sessions.pipeline import (
    LiteLLMPipeline,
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


def completion(data, *, finish_reason="stop", refusal=None, usage=None):
    return {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"content": json.dumps(data), "refusal": refusal},
            }
        ],
        "usage": usage or {"prompt_tokens": 1200, "completion_tokens": 300},
    }


def wav_audio(seconds, rate=16000):
    audio = BytesIO()
    with wave.open(audio, "wb") as recording:
        recording.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        recording.writeframes(b"\x00\x00" * int(rate * seconds))
    audio.seek(0)
    audio.name = "segment.wav"
    return audio


class ProviderSDKMixin:
    def mock_sdk(self, payloads):
        self.requests = []

        def respond(**kwargs):
            self.requests.append(
                {
                    key: value if key == "file" else deepcopy(value)
                    for key, value in kwargs.items()
                }
            )
            payload = payloads.pop(0)
            if isinstance(payload, Exception):
                raise payload
            return payload

        for method in ("transcription", "completion"):
            mocked = patch(
                f"scribe.sessions.pipeline.litellm.{method}", side_effect=respond
            )
            mocked.start()
            self.addCleanup(mocked.stop)


@override_settings(
    STT_PROVIDER="openai",
    STT_API_KEY="test-stt-key",
    STT_BASE_URL="https://speech.example/v1/",
    STT_MODEL="configured-whisper",
    STT_TIMEOUT_SECONDS=17,
    EXTRACTION_PROVIDER="anthropic",
    EXTRACTION_API_KEY="test-extraction-key",
    EXTRACTION_BASE_URL="https://extract.example/v1",
    EXTRACTION_MODEL="configured-extractor",
    EXTRACTION_TIMEOUT_SECONDS=23,
)
class ProviderContractTests(ProviderSDKMixin, SimpleTestCase):
    @override_settings(
        EXTRACTION_INPUT_PRICE_PER_MILLION=2.0,
        EXTRACTION_OUTPUT_PRICE_PER_MILLION=10.0,
    )
    def test_extraction_usage_reports_tokens_and_configured_price(self):
        self.mock_sdk([completion({"note": "Synthetic note"})])
        usage = (
            LiteLLMPipeline().structure("Synthetic transcript", {"type": "note"}).usage
        )
        self.assertEqual(usage["function"], "extraction")
        self.assertEqual(usage["model"], "configured-extractor")
        self.assertEqual(usage["input_tokens"], 1200)
        self.assertEqual(usage["output_tokens"], 300)
        # 1200 * 2/1e6 + 300 * 10/1e6
        self.assertAlmostEqual(usage["cost"], 0.0054)

    @override_settings(
        EXTRACTION_INPUT_PRICE_PER_MILLION=2.0,
        EXTRACTION_OUTPUT_PRICE_PER_MILLION=10.0,
    )
    def test_repair_call_adds_to_reported_usage(self):
        self.mock_sdk(
            [
                completion({"days": -1}),
                completion(
                    {"days": 4},
                    usage={"prompt_tokens": 800, "completion_tokens": 100},
                ),
            ]
        )
        usage = LiteLLMPipeline().structure("Symptoms for four days.", FORM).usage
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(usage["input_tokens"], 2000)
        self.assertEqual(usage["output_tokens"], 400)
        self.assertAlmostEqual(usage["cost"], 0.008)

    @override_settings(STT_PRICE_PER_MINUTE=0.6)
    def test_transcription_usage_measures_audio_and_configured_price(self):
        self.mock_sdk([{"text": "Synthetic transcript", "language": "en"}])
        usage = LiteLLMPipeline().transcribe(wav_audio(30), language="en").usage
        self.assertEqual(usage["function"], "stt")
        self.assertEqual(usage["audio_seconds"], 30.0)
        self.assertAlmostEqual(usage["cost"], 0.3)

    @override_settings(STT_MODEL="groq/whisper-large-v3", STT_PRICE_PER_MINUTE=0)
    def test_transcription_falls_back_to_the_litellm_cost_map(self):
        self.mock_sdk([{"text": "Synthetic transcript", "language": "en"}])
        usage = LiteLLMPipeline().transcribe(wav_audio(10), language="en").usage
        self.assertEqual(usage["audio_seconds"], 10.0)
        self.assertAlmostEqual(usage["cost"], 10 * 3.083e-05)

    @override_settings(
        STT_PROVIDER="groq", STT_MODEL="whisper-large-v3", STT_PRICE_PER_MINUTE=0
    )
    def test_cost_map_lookup_adds_the_provider_prefix(self):
        self.mock_sdk([{"text": "Synthetic transcript", "language": "en"}])
        usage = LiteLLMPipeline().transcribe(wav_audio(10), language="en").usage
        self.assertAlmostEqual(usage["cost"], 10 * 3.083e-05)

    def test_unreadable_audio_reports_no_duration_without_failing(self):
        self.mock_sdk([{"text": "Synthetic transcript", "language": "en"}])
        audio = BytesIO(b"not a wav container")
        audio.name = "segment.webm"
        usage = LiteLLMPipeline().transcribe(audio, language="en").usage
        self.assertEqual(usage["audio_seconds"], 0.0)
        self.assertEqual(usage["cost"], 0)
        self.assertEqual(self.requests[0]["file"][1].getvalue(), b"not a wav container")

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
        self.mock_sdk([completion({"care": "Nurse"})])
        LiteLLMPipeline().structure("Care by Nurse.", declaration)
        body = self.requests[0]
        self.assertEqual(
            body["messages"], [{"role": "user", "content": "Care by Nurse."}]
        )
        prop = body["response_format"]["json_schema"]["schema"]["properties"]["care"]
        self.assertEqual(prop["description"], declaration["fields"][0]["description"])
        self.assertEqual(prop["enum"], ["Nurse", None])
        self.assertEqual(
            json.dumps(self.requests[0]).count("Only extract explicitly stated care."),
            1,
        )

    def test_strict_note_uses_exact_prompt_and_label(self):
        self.mock_sdk([completion({"note": None})])
        LiteLLMPipeline().structure(
            "Synthetic transcript",
            {"type": "note", "template_ref": "Use SOAP headings"},
        )
        body = self.requests[0]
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
        self.mock_sdk([completion({"note": None})])
        LiteLLMPipeline().structure(
            "Synthetic transcript", {"type": "note", "template_ref": "  "}
        )
        body = self.requests[0]
        self.assertEqual(
            body["messages"], [{"role": "user", "content": "Synthetic transcript"}]
        )

    def test_independent_endpoints_credentials_models_and_timeouts(self):
        self.mock_sdk(
            [
                {"text": "Synthetic transcript", "language": "en"},
                completion({"note": None}),
            ]
        )
        audio = BytesIO(b"unchanged bytes")
        audio.name = "recording.webm"
        pipeline = LiteLLMPipeline()
        pipeline.transcribe(audio, language="ml")
        result = pipeline.structure("Synthetic transcript", {"type": "note"})
        self.assertTrue(result.valid)
        speech, extraction = self.requests
        self.assertEqual(speech["api_base"], "https://speech.example/v1")
        self.assertEqual(speech["api_key"], "test-stt-key")
        self.assertIs(speech["file"][1], audio)
        self.assertEqual(speech["file"][1].getvalue(), b"unchanged bytes")
        self.assertEqual(speech["model"], "configured-whisper")
        self.assertEqual(speech["language"], "ml")
        self.assertEqual(speech["timeout"], 17)
        self.assertEqual(speech["custom_llm_provider"], "openai")
        self.assertEqual(extraction["custom_llm_provider"], "anthropic")
        self.assertEqual(extraction["api_base"], "https://extract.example/v1")
        self.assertEqual(extraction["api_key"], "test-extraction-key")
        self.assertEqual(extraction["timeout"], 23)
        for options in (speech, extraction):
            self.assertEqual(options["num_retries"], 0)
            self.assertEqual(options["max_retries"], 0)
        body = extraction
        self.assertEqual(body["model"], "configured-extractor")
        self.assertFalse(body["stream"])
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        self.assertEqual(body["max_completion_tokens"], 4096)

    def test_form_repairs_invalid_bounds_once(self):
        self.mock_sdk(
            [completion({"days": -1}), completion({"days": 4, "fever": None})]
        )
        result = LiteLLMPipeline().structure("Symptoms for four days.", FORM)
        self.assertTrue(result.valid)
        self.assertEqual(result.data, {"days": 4, "fever": None})
        self.assertEqual(len(self.requests), 2)
        body = self.requests[1]
        self.assertEqual(len(body["messages"]), 3)
        self.assertIn("minimum", body["messages"][-1]["content"])
        self.assertEqual(
            body["messages"][0], {"role": "user", "content": "Symptoms for four days."}
        )

    def test_second_invalid_result_is_partial_without_third_call(self):
        self.mock_sdk([completion({"severity": "other"}), completion({"days": -2})])
        result = LiteLLMPipeline().structure("Synthetic transcript", FORM)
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
                    self.mock_sdk(payloads)
                    with self.assertRaises(ProviderResponseError):
                        LiteLLMPipeline().structure("Synthetic transcript", FORM)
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
                self.mock_sdk([payload])
                with self.assertRaises(ProviderResponseError):
                    LiteLLMPipeline().structure("Synthetic transcript", FORM)
                self.assertEqual(len(self.requests), 1)
                self.doCleanups()

    def test_http_errors_and_timeout_are_not_retried(self):
        for response in (
            litellm.AuthenticationError("secret", "test", "openai"),
            litellm.RateLimitError("secret", "test", "openai"),
            litellm.InternalServerError("secret", "openai", "test"),
            litellm.Timeout("secret", "test", "openai"),
        ):
            with self.subTest(response=response):
                self.mock_sdk([response])
                with self.assertRaises(type(response)):
                    LiteLLMPipeline().structure("Synthetic transcript", FORM)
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
                self.mock_sdk([payload])
                audio = BytesIO(b"audio")
                audio.name = "audio.wav"
                with self.assertRaises(ProviderResponseError):
                    LiteLLMPipeline().transcribe(audio, language="auto")
                self.doCleanups()

    def test_missing_or_invalid_configuration_does_not_make_requests(self):
        for overrides in (
            {"EXTRACTION_MODEL": ""},
            {"EXTRACTION_PROVIDER": "unknown"},
            {"EXTRACTION_BASE_URL": "file:///tmp/model"},
            {"EXTRACTION_BASE_URL": "https://user:secret@example.com/v1"},
            {"EXTRACTION_TIMEOUT_SECONDS": 0},
            {"EXTRACTION_RESPONSE_FORMAT": "unknown"},
            {"EXTRACTION_MAX_COMPLETION_TOKENS": 0},
        ):
            with self.subTest(overrides=overrides), override_settings(**overrides):
                self.mock_sdk([])
                with self.assertRaises(PipelineNotConfigured):
                    LiteLLMPipeline().structure("Synthetic transcript", FORM)
                self.assertEqual(self.requests, [])
                self.doCleanups()

    @override_settings(EXTRACTION_RESPONSE_FORMAT="json_object")
    def test_json_mode_and_note_prompt(self):
        self.mock_sdk([completion({"note": "Synthetic note"})])
        result = LiteLLMPipeline().structure(
            "Synthetic transcript",
            {"type": "note", "template_ref": "Use SOAP headings"},
        )
        self.assertTrue(result.valid)
        body = self.requests[0]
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
    SCRIBE_PIPELINE_BACKEND="scribe.sessions.pipeline.LiteLLMPipeline",
    STT_PROVIDER="openai",
    STT_MODEL="whisper-1",
    EXTRACTION_PROVIDER="openai",
    EXTRACTION_MODEL="gpt-4o-mini",
    STT_API_KEY="test-stt-key",
    EXTRACTION_API_KEY="test-extraction-key",
)
class ProviderWorkerTests(ProviderSDKMixin, TestCase):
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
        self.mock_sdk(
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
            sum("file" in request for request in self.requests),
            1,
        )

    def test_provider_errors_are_sanitized_and_outputs_are_isolated(self):
        self.mock_sdk(
            [
                {"text": "Synthetic transcript", "language": "en"},
                litellm.InternalServerError(
                    "PRIVATE provider payload", "openai", "test"
                ),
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


@override_settings(
    STT_PROVIDER="openai",
    STT_MODEL="whisper-1",
    STT_API_KEY="test-stt-key",
    EXTRACTION_API_KEY="test-extraction-key",
)
class PipelineTests(SimpleTestCase):
    @override_settings(
        STT_PROVIDER="", STT_MODEL="deepgram/nova-3", STT_API_KEY="", STT_BASE_URL=""
    )
    @patch("scribe.sessions.pipeline.litellm.transcription")
    def test_model_prefix_and_native_credentials(self, client):
        client.return_value = litellm.TranscriptionResponse(text="Synthetic transcript")
        audio = BytesIO(b"audio")
        audio.name = "audio.wav"
        LiteLLMPipeline().transcribe(audio, language=None)
        options = client.call_args.kwargs
        self.assertEqual(options["model"], "deepgram/nova-3")
        for key in ("api_key", "api_base", "custom_llm_provider", "language"):
            self.assertNotIn(key, options)


@override_settings(
    STT_PROVIDER="openai",
    STT_MODEL="whisper-1",
    STT_API_KEY="test-speech",
    STT_TRANSLATION_PROVIDER="groq",
    STT_TRANSLATION_MODEL="whisper-large-v3",
    STT_TRANSLATION_API_KEY="test-translation",
    STT_TRANSLATION_RESPONSE_FORMAT="json",
    STT_TRANSLATION_TIMEOUT_SECONDS=37,
    EXTRACTION_PROVIDER="openai",
    EXTRACTION_MODEL="gpt-4o-mini",
    EXTRACTION_API_KEY="test-extract",
)
class LiteLLMWireTests(SimpleTestCase):
    def setUp(self):
        self.requests = []
        self.responses = []
        requests, responses = self.requests, self.responses

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                requests.append((self.path, dict(self.headers), body))
                status, payload = responses.pop(0) if responses else (500, {})
                encoded = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        base_url = f"http://127.0.0.1:{server.server_port}/v1"
        override = override_settings(
            STT_BASE_URL=base_url,
            STT_TRANSLATION_BASE_URL=f"{base_url}/translation/",
            STT_SEGMENT_BASE_URL=f"{base_url}/sarvam/",
            EXTRACTION_BASE_URL=base_url,
        )
        override.enable()
        self.addCleanup(override.disable)

    @override_settings(
        STT_TASK="transcribe",
        STT_TRANSLATION_PROVIDER="invalid",
        STT_TRANSLATION_MODEL="",
        STT_TRANSLATION_API_KEY="wrong-key",
        STT_TRANSLATION_TIMEOUT_SECONDS=0,
        STT_TRANSLATION_RESPONSE_FORMAT="invalid",
        STT_TRANSLATION_BASE_URL="invalid-url",
    )
    def test_actual_sdk_transcription_and_extraction_ignore_translation_config(self):
        self.responses.extend(
            [(200, {"text": "Synthetic cough"}), (200, completion({"note": "Cough"}))]
        )
        audio = BytesIO(b"original audio bytes")
        audio.name = "original.wav"
        pipeline = LiteLLMPipeline()
        self.assertEqual(
            pipeline.transcribe(audio, language="en").text, "Synthetic cough"
        )
        self.assertEqual(
            pipeline.structure("Synthetic cough", {"type": "note"}).data,
            {"note": "Cough"},
        )
        speech, extraction = self.requests
        self.assertEqual(speech[0], "/v1/audio/transcriptions")
        self.assertEqual(speech[1]["Authorization"], "Bearer test-speech")
        self.assertIn(b"whisper-1", speech[2])
        self.assertIn(b"original audio bytes", speech[2])
        self.assertEqual(extraction[0], "/v1/chat/completions")
        self.assertEqual(extraction[1]["Authorization"], "Bearer test-extract")
        self.assertEqual(
            json.loads(extraction[2])["response_format"]["type"], "json_schema"
        )

    @override_settings(STT_TASK="translate")
    def test_translation_uses_english_endpoint_and_original_audio(self):
        for provider, model in [("groq", "whisper-large-v3"), ("openai", "whisper-1")]:
            for language in [None, "auto", "ml", "hi", "en"]:
                with (
                    self.subTest(provider=provider, language=language),
                    override_settings(
                        STT_TRANSLATION_PROVIDER=provider,
                        STT_TRANSLATION_MODEL=model,
                    ),
                ):
                    self.responses.append((200, {"text": "Cough for three days."}))
                    audio = BytesIO(b"original multilingual audio")
                    audio.name = "original.wav"
                    result = LiteLLMPipeline().transcribe(audio, language=language)
                    self.assertEqual(result.text, "Cough for three days.")
                    self.assertEqual(result.language, "en")
                    path, headers, body = self.requests[-1]
                    self.assertEqual(path, "/v1/translation/audio/translations")
                    self.assertEqual(
                        headers["Authorization"], "Bearer test-translation"
                    )
                    self.assertIn(b"original multilingual audio", body)
                    self.assertIn(model.encode(), body)
                    self.assertNotIn(b'name="language"', body)

    @override_settings(
        STT_TASK="translate",
        STT_TRANSLATION_PROVIDER="",
        STT_TRANSLATION_MODEL="groq/whisper-large-v3",
        STT_TRANSLATION_API_KEY="",
        STT_TRANSLATION_RESPONSE_FORMAT="verbose_json",
    )
    def test_translation_model_prefix_and_native_credentials(self):
        self.responses.append((200, {"text": "No fever.", "language": "hindi"}))
        with patch.dict(os.environ, {"GROQ_API_KEY": "synthetic-groq-key"}):
            audio = BytesIO(b"audio")
            audio.name = "audio.wav"
            result = LiteLLMPipeline().transcribe(audio, language="hi")
        self.assertEqual(result.language, "en")
        _, headers, body = self.requests[0]
        self.assertEqual(headers["Authorization"], "Bearer synthetic-groq-key")
        self.assertIn(b"whisper-large-v3", body)
        self.assertNotIn(b"groq/whisper-large-v3", body)
        self.assertIn(b"verbose_json", body)

    @override_settings(STT_TASK="translate")
    def test_translation_does_not_retry_provider_errors(self):
        self.responses.append((500, {"error": {"message": "Synthetic failure"}}))
        audio = BytesIO(b"audio")
        audio.name = "audio.wav"
        with self.assertRaises(openai.InternalServerError):
            LiteLLMPipeline().transcribe(audio, language="ml")
        self.assertEqual(len(self.requests), 1)

    @override_settings(STT_TASK="translate")
    def test_translation_rejects_empty_results(self):
        self.responses.append((200, {"text": " "}))
        audio = BytesIO(b"audio")
        audio.name = "audio.wav"
        with self.assertRaises(ProviderResponseError):
            LiteLLMPipeline().transcribe(audio, language="ml")

    def test_translation_rejects_unsupported_configuration_without_request(self):
        for overrides in [
            {"STT_TASK": "invalid"},
            {"STT_TASK": "translate", "STT_TRANSLATION_PROVIDER": "bedrock"},
            {"STT_TASK": "translate", "STT_TRANSLATION_API_VERSION": "2024-01-01"},
            {"STT_TASK": "translate", "STT_TRANSLATION_API_KEY": ""},
            {"STT_TASK": "translate", "STT_TRANSLATION_MODEL": ""},
            {"STT_TASK": "translate", "STT_TRANSLATION_TIMEOUT_SECONDS": 0},
            {"STT_TASK": "translate", "STT_TRANSLATION_RESPONSE_FORMAT": "invalid"},
            {"STT_TASK": "translate", "STT_TRANSLATION_BASE_URL": ""},
            {
                "STT_TASK": "translate",
                "STT_TRANSLATION_BASE_URL": "ftp://speech.example",
            },
            {
                "STT_TASK": "translate",
                "STT_TRANSLATION_BASE_URL": "https://user:secret@speech.example",
            },
            {
                "STT_TASK": "translate",
                "STT_TRANSLATION_BASE_URL": "https://speech.example?key=secret",
            },
        ]:
            with (
                self.subTest(overrides=overrides),
                override_settings(**overrides),
                patch.dict(os.environ, {}, clear=True),
            ):
                audio = BytesIO(b"audio")
                audio.name = "audio.wav"
                with self.assertRaises(PipelineNotConfigured):
                    LiteLLMPipeline().transcribe(audio, language="ml")
        self.assertEqual(self.requests, [])

    @override_settings(STT_TASK="translate")
    def test_translation_configuration_is_independent(self):
        with (
            override_settings(
                STT_PROVIDER="invalid",
                STT_MODEL="",
                STT_API_KEY="wrong-key",
                STT_TIMEOUT_SECONDS=0,
                STT_RESPONSE_FORMAT="invalid",
                STT_API_VERSION="unused",
                STT_BASE_URL="invalid-url",
            ),
            patch("scribe.sessions.pipeline.OpenAI") as sdk,
        ):
            sdk.return_value.__enter__.return_value.audio.translations.create.return_value = {
                "text": "English translation"
            }
            audio = BytesIO(b"audio")
            audio.name = "audio.wav"
            self.assertEqual(
                LiteLLMPipeline().transcribe(audio, language="ml").language, "en"
            )
            self.assertEqual(sdk.call_args.kwargs["api_key"], "test-translation")
            self.assertEqual(
                sdk.call_args.kwargs["base_url"],
                settings.STT_TRANSLATION_BASE_URL.rstrip("/"),
            )
            self.assertEqual(sdk.call_args.kwargs["timeout"], 37)
            request = sdk.return_value.__enter__.return_value.audio.translations.create.call_args
            self.assertEqual(request.kwargs["model"], "whisper-large-v3")
            self.assertEqual(request.kwargs["response_format"], "json")

    @override_settings(
        STT_SEGMENT_PROVIDER="sarvam",
        STT_SEGMENT_MODEL="saaras:v4",
        STT_SEGMENT_API_KEY="test-sarvam",
        STT_SEGMENT_TIMEOUT_SECONDS=30,
    )
    def test_sarvam_segment_stage_transcribes_and_translates(self):
        for task, language, code, expected in [
            ("transcribe", "ml", b"ml-IN", "ml-IN"),
            ("transcribe", None, b"unknown", "ml-IN"),
            ("transcribe", "auto", b"unknown", "ml-IN"),
            ("translate", "ml-IN", b"ml-IN", "en"),
            ("translate", "hi", b"hi-IN", "en"),
        ]:
            with (
                self.subTest(task=task, language=language),
                override_settings(STT_TASK=task),
            ):
                self.responses.append(
                    (
                        200,
                        {
                            "transcript": "Cough for three days.",
                            "language_code": "ml-IN",
                        },
                    )
                )
                audio = BytesIO(b"segment audio")
                audio.name = "0.wav"
                result = LiteLLMPipeline().transcribe(
                    audio, language=language, segment=True
                )
                self.assertEqual(result.text, "Cough for three days.")
                self.assertEqual(result.language, expected)
                path, headers, body = self.requests[-1]
                self.assertEqual(path, "/v1/sarvam/speech-to-text")
                self.assertEqual(headers["api-subscription-key"], "test-sarvam")
                self.assertNotIn("Authorization", headers)
                self.assertIn(b"segment audio", body)
                self.assertIn(b"saaras:v4", body)
                self.assertIn(task.encode(), body)
                self.assertIn(code, body)

    @override_settings(
        STT_SEGMENT_PROVIDER="sarvam",
        STT_SEGMENT_MODEL="saaras:v4",
        STT_SEGMENT_API_KEY="test-sarvam",
    )
    def test_whole_recording_keeps_the_configured_speech_provider(self):
        for task, expected in [
            ("transcribe", "/v1/audio/transcriptions"),
            ("translate", "/v1/translation/audio/translations"),
        ]:
            with self.subTest(task=task), override_settings(STT_TASK=task):
                self.responses.append((200, {"text": "Synthetic cough"}))
                audio = BytesIO(b"whole recording")
                audio.name = "full-recording.wav"
                LiteLLMPipeline().transcribe(audio, language="ml")
                self.assertEqual(self.requests[-1][0], expected)

    def test_sarvam_rejects_incomplete_configuration_without_request(self):
        stage = {
            "STT_SEGMENT_PROVIDER": "sarvam",
            "STT_SEGMENT_MODEL": "saaras:v4",
            "STT_SEGMENT_API_KEY": "test-sarvam",
        }
        for overrides in [
            {"STT_SEGMENT_API_KEY": ""},
            {"STT_SEGMENT_BASE_URL": ""},
            {"STT_SEGMENT_API_VERSION": "2024-01-01"},
            {"STT_SEGMENT_BASE_URL": "ftp://speech.example"},
            {"STT_SEGMENT_BASE_URL": "https://user:secret@speech.example"},
        ]:
            with (
                self.subTest(overrides=overrides),
                override_settings(**stage | overrides),
            ):
                audio = BytesIO(b"segment audio")
                audio.name = "0.wav"
                with self.assertRaises(PipelineNotConfigured):
                    LiteLLMPipeline().transcribe(audio, language="ml", segment=True)
        self.assertEqual(self.requests, [])

    @override_settings(
        STT_SEGMENT_PROVIDER="sarvam",
        STT_SEGMENT_MODEL="saaras:v4",
        STT_SEGMENT_API_KEY="test-sarvam",
    )
    def test_sarvam_failures_are_surfaced_without_retries(self):
        for response, expected in [
            (
                (403, {"error": {"code": "invalid_api_key_error"}}),
                httpx.HTTPStatusError,
            ),
            (
                (500, {"error": {"code": "internal_server_error"}}),
                httpx.HTTPStatusError,
            ),
            ((200, {"transcript": " "}), ProviderResponseError),
            (
                (200, {"transcript": "Cough", "language_code": []}),
                ProviderResponseError,
            ),
        ]:
            with self.subTest(response=response):
                self.responses.append(response)
                before = len(self.requests)
                audio = BytesIO(b"segment audio")
                audio.name = "0.wav"
                with self.assertRaises(expected):
                    LiteLLMPipeline().transcribe(audio, language="ml", segment=True)
                self.assertEqual(len(self.requests), before + 1)

    def test_actual_sdk_does_not_retry_provider_errors(self):
        self.responses.append((500, {"error": {"message": "Synthetic failure"}}))
        with self.assertRaises(litellm.InternalServerError):
            LiteLLMPipeline().structure("Synthetic transcript", {"type": "note"})
        self.assertEqual(len(self.requests), 1)

    @override_settings(
        EXTRACTION_PROVIDER="anthropic",
        EXTRACTION_MODEL="claude-sonnet-4-5",
        EXTRACTION_RESPONSE_FORMAT="json_object",
    )
    def test_actual_sdk_translates_anthropic_extraction(self):
        self.responses.append(
            (
                200,
                {
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": '{"note":"Cough"}'}],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            )
        )
        with override_settings(
            EXTRACTION_BASE_URL=settings.EXTRACTION_BASE_URL.removesuffix("/v1")
        ):
            result = LiteLLMPipeline().structure("Synthetic cough", {"type": "note"})
        self.assertEqual(result.data, {"note": "Cough"})
        self.assertEqual(len(self.requests), 1)
        path, headers, body = self.requests[0]
        self.assertEqual(path, "/v1/messages")
        self.assertEqual(headers["x-api-key"], "test-extract")
        self.assertEqual(json.loads(body)["model"], "claude-sonnet-4-5")

    @override_settings(
        EXTRACTION_PROVIDER="bedrock",
        EXTRACTION_MODEL="anthropic.claude-3-5-sonnet-20240620-v1:0",
        EXTRACTION_API_KEY="",
        EXTRACTION_API_VERSION="",
        EXTRACTION_RESPONSE_FORMAT="json_schema",
    )
    def test_actual_sdk_bedrock_structured_extraction_with_aws_credentials(self):
        self.responses.append(
            (
                200,
                {
                    "output": {
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "toolUse": {
                                        "toolUseId": "synthetic-tool-use",
                                        "name": "json_tool_call",
                                        "input": {"note": "Cough"},
                                    }
                                }
                            ],
                        }
                    },
                    "stopReason": "tool_use",
                    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                    "metrics": {"latencyMs": 1},
                },
            )
        )
        with patch.dict(
            os.environ,
            {
                "AWS_ACCESS_KEY_ID": "synthetic-access-key",
                "AWS_SECRET_ACCESS_KEY": "synthetic-secret-key",
                "AWS_SESSION_TOKEN": "synthetic-session-token",
                "AWS_REGION_NAME": "us-east-1",
                "AWS_BEARER_TOKEN_BEDROCK": "",
                "AWS_EC2_METADATA_DISABLED": "true",
            },
            clear=True,
        ):
            result = LiteLLMPipeline().structure("Synthetic cough", {"type": "note"})
        self.assertEqual(result.data, {"note": "Cough"})
        self.assertEqual(len(self.requests), 1)
        path, headers, body = self.requests[0]
        self.assertIn("/model/anthropic.claude-3-5-sonnet-20240620-v1", path)
        self.assertTrue(path.endswith("/converse"))
        headers = {key.lower(): value for key, value in headers.items()}
        self.assertIn("AWS4-HMAC-SHA256", headers["authorization"])
        self.assertIn("/us-east-1/bedrock/aws4_request", headers["authorization"])
        self.assertEqual(headers["x-amz-security-token"], "synthetic-session-token")
        payload = json.loads(body)
        self.assertIn("Synthetic cough", json.dumps(payload["messages"]))
        tool = payload["toolConfig"]["tools"][0]["toolSpec"]
        self.assertEqual(tool["name"], "json_tool_call")
        self.assertEqual(
            tool["inputSchema"]["json"], build_schemas({"type": "note"})[0]
        )

    @override_settings(
        EXTRACTION_PROVIDER="",
        EXTRACTION_MODEL="bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
        EXTRACTION_API_KEY="",
        EXTRACTION_API_VERSION="",
        EXTRACTION_RESPONSE_FORMAT="json_schema",
    )
    def test_actual_sdk_bedrock_prefixed_model_and_bearer_key(self):
        for api_key in ("", "synthetic-stage-bedrock-key"):
            with self.subTest(stage_api_key=bool(api_key)):
                self.responses.append(
                    (
                        200,
                        {
                            "output": {
                                "message": {
                                    "role": "assistant",
                                    "content": [{"text": '{"note":"Cough"}'}],
                                }
                            },
                            "stopReason": "end_turn",
                            "usage": {
                                "inputTokens": 10,
                                "outputTokens": 5,
                                "totalTokens": 15,
                            },
                            "metrics": {"latencyMs": 1},
                        },
                    )
                )
                with (
                    patch.dict(
                        os.environ,
                        {
                            "AWS_REGION_NAME": "us-west-2",
                            "AWS_BEARER_TOKEN_BEDROCK": "synthetic-bedrock-key",
                            "AWS_EC2_METADATA_DISABLED": "true",
                        },
                        clear=True,
                    ),
                    override_settings(EXTRACTION_API_KEY=api_key),
                ):
                    result = LiteLLMPipeline().structure(
                        "Synthetic cough", {"type": "note"}
                    )
                self.assertEqual(result.data, {"note": "Cough"})
                path, headers, body = self.requests[-1]
                self.assertTrue(path.endswith("/converse"))
                headers = {key.lower(): value for key, value in headers.items()}
                self.assertEqual(
                    headers["authorization"],
                    f"Bearer {api_key or 'synthetic-bedrock-key'}",
                )
                self.assertNotIn("x-amz-security-token", headers)
                self.assertIn(
                    "Synthetic cough", json.dumps(json.loads(body)["messages"])
                )
        self.assertEqual(len(self.requests), 2)

    @override_settings(
        EXTRACTION_PROVIDER="bedrock",
        EXTRACTION_MODEL="anthropic.claude-3-5-sonnet-20240620-v1:0",
        EXTRACTION_API_KEY="synthetic-bedrock-key",
        EXTRACTION_API_VERSION="",
    )
    def test_actual_sdk_bedrock_does_not_retry_provider_errors(self):
        self.responses.append((500, {"message": "Synthetic failure"}))
        with (
            patch.dict(os.environ, {"AWS_REGION_NAME": "us-east-1"}),
            self.assertRaises(litellm.ServiceUnavailableError),
        ):
            LiteLLMPipeline().structure("Synthetic transcript", {"type": "note"})
        self.assertEqual(len(self.requests), 1)

    def test_actual_sdk_does_not_retry_transcription_errors(self):
        self.responses.append((500, {"error": {"message": "Synthetic failure"}}))
        audio = BytesIO(b"audio")
        audio.name = "audio.wav"
        with self.assertRaises(openai.InternalServerError):
            LiteLLMPipeline().transcribe(audio, language=None)
        self.assertEqual(len(self.requests), 1)
