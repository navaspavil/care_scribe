import json
import os
import wave
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Thread
from unittest.mock import patch

import httpx
import openai
from django.test import SimpleTestCase, TestCase

from scribe import sarvam
from scribe.llm import (
    TRANSLATION_POLICY,
    LiteLLMPipeline,
    OutputTruncated,
    PipelineNotConfigured,
    ProviderResponseError,
    audio_duration,
    is_transient,
    litellm,
)
from scribe.processing import process_run
from scribe.schema import build_schemas, parse_json, validate_output
from scribe.services import commit_session
from scribe.streaming import process_segment
from scribe.tests.base import (
    ScribeTestMixin,
    float_wav_bytes,
    override_plugin,
    wav_bytes,
)

# Through scribe.llm, so LiteLLM loads its bundled cost map, not the network's.
LITELLM = litellm()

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
    content = data if isinstance(data, str) else json.dumps(data)
    return {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"content": content, "refusal": refusal},
            }
        ],
        "usage": usage or {"prompt_tokens": 1200, "completion_tokens": 300},
    }


def wav_audio(seconds, rate=16000, name="segment.wav"):
    audio = BytesIO()
    with wave.open(audio, "wb") as recording:
        recording.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        recording.writeframes(b"\x00\x00" * int(rate * seconds))
    audio.seek(0)
    audio.name = name
    return audio


def raw_audio(data=b"audio", name="audio.wav"):
    audio = BytesIO(data)
    audio.name = name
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
            mocked = patch.object(LITELLM, method, side_effect=respond)
            mocked.start()
            self.addCleanup(mocked.stop)


class ProviderContractTests(ProviderSDKMixin, ScribeTestMixin, SimpleTestCase):
    plugin = {
        "STT_MODEL": "openai/configured-whisper",
        "STT_API_KEY": "test-stt-key",
        "STT_BASE_URL": "https://speech.example/v1/",
        "STT_TIMEOUT_SECONDS": 17,
        "EXTRACTION_MODEL": "anthropic/configured-extractor",
        "EXTRACTION_API_KEY": "test-extraction-key",
        "EXTRACTION_BASE_URL": "https://extract.example/v1",
        "EXTRACTION_TIMEOUT_SECONDS": 23,
    }

    @override_plugin(
        EXTRACTION_INPUT_PRICE_PER_MILLION=2.0,
        EXTRACTION_OUTPUT_PRICE_PER_MILLION=10.0,
    )
    def test_extraction_usage_reports_tokens_and_configured_price(self):
        self.mock_sdk([completion({"note": "Synthetic note"})])
        usage = (
            LiteLLMPipeline().structure("Synthetic transcript", {"type": "note"}).usage
        )
        self.assertEqual(usage["function"], "extraction")
        self.assertEqual(usage["provider"], "anthropic")
        self.assertEqual(usage["model"], "anthropic/configured-extractor")
        self.assertEqual(usage["input_tokens"], 1200)
        self.assertEqual(usage["output_tokens"], 300)
        # 1200 * 2/1e6 + 300 * 10/1e6
        self.assertAlmostEqual(usage["cost"], 0.0054)

    @override_plugin(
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

    @override_plugin(STT_PRICE_PER_MINUTE=0.6)
    def test_transcription_usage_measures_audio_and_configured_price(self):
        self.mock_sdk([{"text": "Synthetic transcript", "language": "en"}])
        usage = LiteLLMPipeline().transcribe(wav_audio(30), language="en").usage
        self.assertEqual(usage["function"], "stt")
        self.assertEqual(usage["provider"], "openai")
        self.assertEqual(usage["audio_seconds"], 30.0)
        self.assertAlmostEqual(usage["cost"], 0.3)
        self.assertEqual(usage["currency"], "USD")

    @override_plugin(STT_MODEL="groq/whisper-large-v3", STT_PRICE_PER_MINUTE=0)
    def test_transcription_falls_back_to_the_litellm_cost_map(self):
        self.mock_sdk([{"text": "Synthetic transcript", "language": "en"}])
        usage = LiteLLMPipeline().transcribe(wav_audio(10), language="en").usage
        self.assertEqual(usage["provider"], "groq")
        self.assertEqual(usage["audio_seconds"], 10.0)
        self.assertAlmostEqual(usage["cost"], 10 * 3.083e-05)

    def test_latency_is_measured_around_each_provider_call(self):
        self.mock_sdk(
            [
                {"text": "Synthetic transcript", "language": "en"},
                completion({"days": -1}),
                completion({"days": 4}),
            ]
        )
        with patch("scribe.llm.time") as clock:
            clock.monotonic.side_effect = [10.0, 10.25, 20.0, 21.5, 30.0, 30.75]
            stt = LiteLLMPipeline().transcribe(wav_audio(1), language="en").usage
            extraction = LiteLLMPipeline().structure("Four days.", FORM).usage
        self.assertEqual(stt["latency_ms"], 250)
        # The extraction and its repair.
        self.assertEqual(extraction["latency_ms"], 2250)

    @override_plugin(
        STT_PRICE_PER_MINUTE=0.6,
        EXTRACTION_INPUT_PRICE_PER_MILLION=2.0,
        EXTRACTION_OUTPUT_PRICE_PER_MILLION=10.0,
    )
    def test_unusable_answers_still_carry_what_they_cost(self):
        timeout = LITELLM.Timeout("secret", "test", "openai")
        for name, payloads, error, tokens in (
            ("bad json", [completion('{"days":')], ProviderResponseError, 1200),
            (
                "cut off",
                [completion({"days": 1}, finish_reason="length")],
                OutputTruncated,
                1200,
            ),
            (
                "repair cut off",
                [completion({"days": -1}), completion("{", finish_reason="length")],
                OutputTruncated,
                2400,
            ),
            (
                "repair timed out",
                [completion({"days": -1}), timeout],
                type(timeout),
                1200,
            ),
        ):
            with self.subTest(name):
                self.mock_sdk(payloads)
                with self.assertRaises(error) as raised:
                    LiteLLMPipeline().structure("Synthetic transcript", FORM)
                usage = raised.exception.usage
                self.assertEqual(usage["function"], "extraction")
                self.assertEqual(usage["input_tokens"], tokens)
                self.assertAlmostEqual(usage["cost"], tokens / 1200 * 0.0054)
                self.assertIn("latency_ms", usage)

        self.mock_sdk([completion("  ", usage={"prompt_tokens": 100})])
        with self.assertRaises(ProviderResponseError) as raised:
            LiteLLMPipeline().translate_to_english("Synthetic", "ml")
        self.assertEqual(raised.exception.usage["function"], "translation")
        self.assertEqual(raised.exception.usage["input_tokens"], 100)

        self.mock_sdk([{"text": 12}])
        with self.assertRaises(ProviderResponseError) as raised:
            LiteLLMPipeline().transcribe(wav_audio(30), language="en")
        self.assertEqual(raised.exception.usage["function"], "stt")
        self.assertEqual(raised.exception.usage["audio_seconds"], 30.0)
        self.assertAlmostEqual(raised.exception.usage["cost"], 0.3)

    def test_provider_errors_before_an_answer_carry_no_usage(self):
        self.mock_sdk([LITELLM.Timeout("secret", "test", "openai")])
        with self.assertRaises(LITELLM.Timeout) as raised:
            LiteLLMPipeline().structure("Synthetic transcript", FORM)
        self.assertFalse(getattr(raised.exception, "usage", None))

    @override_plugin(STT_MODEL="openai/whisper-1", STT_PRICE_PER_MINUTE=0)
    def test_cost_map_lookup_falls_back_to_the_bare_model_name(self):
        # LiteLLM prices OpenAI's whisper-1 without the provider prefix.
        self.mock_sdk([{"text": "Synthetic transcript", "language": "en"}])
        usage = LiteLLMPipeline().transcribe(wav_audio(10), language="en").usage
        self.assertAlmostEqual(
            usage["cost"], 10 * LITELLM.model_cost["whisper-1"]["input_cost_per_second"]
        )

    def test_unreadable_audio_reports_no_duration_without_failing(self):
        self.mock_sdk([{"text": "Synthetic transcript", "language": "en"}])
        audio = raw_audio(b"not a wav container", "segment.webm")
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
        self.assertEqual(
            prop["description"],
            'Only extract explicitly stated care.; Allowed values: "Nurse", null',
        )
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
        audio = raw_audio(b"unchanged bytes", "recording.webm")
        pipeline = LiteLLMPipeline()
        pipeline.transcribe(audio, language="ml-IN")
        result = pipeline.structure("Synthetic transcript", {"type": "note"})
        self.assertTrue(result.valid)
        speech, extraction = self.requests
        self.assertEqual(speech["api_base"], "https://speech.example/v1")
        self.assertEqual(speech["api_key"], "test-stt-key")
        self.assertEqual(speech["file"][0], "recording.webm")
        self.assertIs(speech["file"][1], audio)
        self.assertEqual(speech["file"][1].getvalue(), b"unchanged bytes")
        self.assertEqual(speech["model"], "openai/configured-whisper")
        self.assertEqual(speech["language"], "ml")
        self.assertEqual(speech["response_format"], "json")
        self.assertEqual(speech["timeout"], 17)
        self.assertEqual(extraction["api_base"], "https://extract.example/v1")
        self.assertEqual(extraction["api_key"], "test-extraction-key")
        self.assertEqual(extraction["timeout"], 23)
        for options in (speech, extraction):
            self.assertEqual(options["num_retries"], 0)
            self.assertEqual(options["max_retries"], 0)
            # The provider travels in the model's prefix.
            self.assertNotIn("custom_llm_provider", options)
            for key in (
                "aws_region_name",
                "aws_access_key_id",
                "aws_secret_access_key",
            ):
                self.assertNotIn(key, options)
        body = extraction
        self.assertEqual(body["model"], "anthropic/configured-extractor")
        self.assertFalse(body["stream"])
        self.assertFalse(body["drop_params"])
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
        self.assertIn('"days": the minimum is 0', body["messages"][-1]["content"])
        self.assertEqual(
            body["messages"][0], {"role": "user", "content": "Symptoms for four days."}
        )

    def test_repair_names_the_allowed_values(self):
        # Without native structured outputs (Bedrock, for most models) the
        # schema's enums are only a hint, so the repair must say what is
        # allowed: Filly's yes/no questions take "true"/"false", not "yes".
        filly_form = {
            "type": "form",
            "fields": [
                {
                    "key": "Fever",
                    "type": "single_select",
                    "enum": ["true", "false", "not_mentioned"],
                },
                {"key": "Sites", "type": "multi_select", "enum": ["left", "right"]},
                {"key": "Pulse", "type": "number", "maximum": 300},
            ],
        }
        self.mock_sdk(
            [
                completion(
                    {"Fever": "yes", "Sites": ["left", "both"], "Pulse": "ninety"}
                ),
                completion({"Fever": "true", "Sites": ["left"], "Pulse": 90}),
            ]
        )
        result = LiteLLMPipeline().structure("Synthetic transcript", filly_form)
        self.assertTrue(result.valid)
        request = self.requests[1]["messages"][-1]["content"]
        self.assertIn(
            '"Fever": must be one of ["true", "false", "not_mentioned", null]', request
        )
        self.assertIn('"Sites" item 1: must be one of ["left", "right"]', request)
        self.assertIn('"Pulse": must be a number or null', request)
        # The answer's own values are not repeated.
        for value in ("yes", "both", "ninety"):
            self.assertNotIn(f'"{value}"', request)

    def test_repair_names_unknown_fields_and_broken_embedded_json(self):
        self.mock_sdk(
            [
                completion({"complaint": '[{"a":', "Temperature": 101}),
                completion({"complaint": "[]"}),
            ]
        )
        result = LiteLLMPipeline().structure("Synthetic transcript", FORM)
        self.assertTrue(result.valid)
        request = self.requests[1]["messages"][-1]["content"]
        self.assertIn('"Temperature": not a field of this form', request)
        self.assertIn('"complaint": JSON that does not parse', request)

    def test_a_repair_with_only_the_corrected_fields_keeps_the_others(self):
        # Seen on Bedrock: asked to fix one field, the model sent back that
        # field alone, which would have emptied the rest of the form.
        self.mock_sdk(
            [
                completion({"complaint": "Cough", "severity": "other", "extra": 1}),
                completion({"severity": "mild"}),
            ]
        )
        result = LiteLLMPipeline().structure("Synthetic transcript", FORM)
        self.assertTrue(result.valid)
        self.assertEqual(result.data, {"complaint": "Cough", "severity": "mild"})
        self.assertIn(
            "Return the whole object", self.requests[1]["messages"][-1]["content"]
        )

    def test_second_invalid_result_is_partial_without_third_call(self):
        self.mock_sdk(
            [
                completion({"severity": "other"}),
                completion({"severity": None, "days": -2}),
            ]
        )
        result = LiteLLMPipeline().structure("Synthetic transcript", FORM)
        self.assertFalse(result.valid)
        self.assertEqual(result.data, {"severity": None, "days": -2})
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
                self.mock_sdk([completion(content)])
                with self.assertRaises(ProviderResponseError):
                    LiteLLMPipeline().structure("Synthetic transcript", FORM)
                self.assertEqual(len(self.requests), 1)

    def test_http_errors_and_timeout_are_not_retried(self):
        for response in (
            LITELLM.AuthenticationError("secret", "test", "openai"),
            LITELLM.RateLimitError("secret", "test", "openai"),
            LITELLM.InternalServerError("secret", "openai", "test"),
            LITELLM.Timeout("secret", "test", "openai"),
        ):
            with self.subTest(response=response):
                self.mock_sdk([response])
                with self.assertRaises(type(response)):
                    LiteLLMPipeline().structure("Synthetic transcript", FORM)
                self.assertEqual(len(self.requests), 1)

    def test_invalid_transcripts_are_rejected(self):
        for payload in (
            {"text": 12},
            [],
            {"text": "hello", "language": []},
        ):
            with self.subTest(payload=payload):
                self.mock_sdk([payload])
                with self.assertRaises(ProviderResponseError):
                    LiteLLMPipeline().transcribe(raw_audio(), language="auto")

    def test_audio_with_no_words_is_an_empty_transcript(self):
        for payload in ({"text": " "}, {"text": ""}, {"text": None}):
            with self.subTest(payload=payload):
                self.mock_sdk([payload])
                result = LiteLLMPipeline().transcribe(raw_audio(), language="en")
                self.assertEqual(result.text.strip(), "")
                self.assertEqual(result.usage["function"], "stt")

    def test_only_timeouts_dropped_connections_rate_limits_and_server_errors_are_transient(
        self,
    ):
        request = httpx.Request("POST", "https://speech.example")

        def status(code):
            return httpx.HTTPStatusError(
                "status", request=request, response=httpx.Response(code)
            )

        for error in (
            LITELLM.Timeout("secret", "test", "openai"),
            LITELLM.RateLimitError("secret", "test", "openai"),
            LITELLM.InternalServerError("secret", "openai", "test"),
            LITELLM.ServiceUnavailableError("secret", "openai", "test"),
            LITELLM.APIConnectionError("secret", "openai", "test"),
            httpx.ConnectError("refused", request=request),
            httpx.ReadTimeout("slow", request=request),
            status(429),
            status(503),
        ):
            with self.subTest(error=type(error).__name__):
                self.assertTrue(is_transient(error))
        for error in (
            LITELLM.AuthenticationError("secret", "test", "openai"),
            LITELLM.BadRequestError("secret", "test", "openai"),
            status(400),
            status(403),
            ProviderResponseError(),
            sarvam.SarvamError(),
            PipelineNotConfigured(),
            ValueError(),
        ):
            with self.subTest(error=type(error).__name__):
                self.assertFalse(is_transient(error))

    def test_missing_or_invalid_configuration_does_not_make_requests(self):
        for overrides in (
            {"EXTRACTION_MODEL": ""},
            # No provider prefix, and not a model LiteLLM knows.
            {"EXTRACTION_MODEL": "configured-extractor"},
            {"EXTRACTION_BASE_URL": "file:///tmp/model"},
            {"EXTRACTION_BASE_URL": "https://user:secret@example.com/v1"},
            {"EXTRACTION_BASE_URL": "https://example.com/v1?key=secret"},
            {"EXTRACTION_BASE_URL": "https://example.com/v1#fragment"},
            {"EXTRACTION_TIMEOUT_SECONDS": 0},
            {"EXTRACTION_RESPONSE_FORMAT": "unknown"},
            {"EXTRACTION_MAX_COMPLETION_TOKENS": 0},
        ):
            with self.subTest(overrides=overrides), override_plugin(**overrides):
                self.mock_sdk([])
                with self.assertRaises(PipelineNotConfigured):
                    LiteLLMPipeline().structure("Synthetic transcript", FORM)
                self.assertEqual(self.requests, [])

    def test_unsupported_speech_configuration_does_not_make_requests(self):
        for overrides in (
            {"STT_MODEL": ""},
            {"STT_MODEL": "configured-whisper"},
            {"STT_TIMEOUT_SECONDS": 0},
            {"STT_RESPONSE_FORMAT": "text"},
            {"STT_BASE_URL": "ftp://speech.example"},
        ):
            with self.subTest(overrides=overrides), override_plugin(**overrides):
                self.mock_sdk([])
                with self.assertRaises(PipelineNotConfigured):
                    LiteLLMPipeline().transcribe(raw_audio(), language="en")
                self.assertEqual(self.requests, [])

    @override_plugin(EXTRACTION_RESPONSE_FORMAT="json_object")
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

    @override_plugin(
        EXTRACTION_INPUT_PRICE_PER_MILLION=2.0,
        EXTRACTION_OUTPUT_PRICE_PER_MILLION=10.0,
    )
    def test_translation_to_english_uses_the_extraction_model(self):
        self.mock_sdk(
            [
                completion(
                    " Cough for three days. ",
                    usage={"prompt_tokens": 100, "completion_tokens": 20},
                )
            ]
        )
        english, usage = LiteLLMPipeline().translate_to_english("മൂന്ന് ദിവസമായി ചുമ", "ml")
        self.assertEqual(english, "Cough for three days.")
        self.assertIsInstance(usage.pop("latency_ms"), int)
        self.assertEqual(
            usage,
            {
                "function": "translation",
                "provider": "anthropic",
                "model": "anthropic/configured-extractor",
                "input_tokens": 100,
                "output_tokens": 20,
                "cost": 0.0004,
                "currency": "USD",
            },
        )
        body = self.requests[0]
        self.assertEqual(body["model"], "anthropic/configured-extractor")
        self.assertEqual(body["api_base"], "https://extract.example/v1")
        self.assertEqual(body["api_key"], "test-extraction-key")
        self.assertEqual(body["timeout"], 23)
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertTrue(body["messages"][0]["content"].startswith(TRANSLATION_POLICY))
        self.assertIn("'ml'", body["messages"][0]["content"])
        self.assertEqual(
            body["messages"][1], {"role": "user", "content": "മൂന്ന് ദിവസമായി ചുമ"}
        )
        self.assertNotIn("temperature", body)
        self.assertFalse(body["drop_params"])
        self.assertFalse(body["stream"])
        self.assertNotIn("response_format", body)

    def test_translation_rejects_empty_refused_and_unconfigured_results(self):
        for payloads, error in (
            ([completion("  ")], ProviderResponseError),
            ([completion("Cough", refusal="refused")], ProviderResponseError),
            ([completion("Cough", finish_reason="length")], OutputTruncated),
        ):
            with self.subTest(payloads=payloads):
                self.mock_sdk(payloads)
                with self.assertRaises(error):
                    LiteLLMPipeline().translate_to_english("Synthetic", "ml")
        with override_plugin(EXTRACTION_MODEL=""):
            self.mock_sdk([])
            with self.assertRaises(PipelineNotConfigured):
                LiteLLMPipeline().translate_to_english("Synthetic", "ml")
            self.assertEqual(self.requests, [])


class ModelConfigurationTests(ScribeTestMixin, SimpleTestCase):
    def test_provider_comes_from_the_model_prefix(self):
        for model, provider in (
            ("groq/whisper-large-v3", "groq"),
            ("openai/gpt-4o-transcribe", "openai"),
            ("azure/scribe-deployment", "azure"),
            ("deepgram/nova-3", "deepgram"),
            ("bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0", "bedrock"),
            ("sarvam/saaras:v4", "sarvam"),
            ("Sarvam/saarika:v2.5", "sarvam"),
            # LiteLLM knows some models without a prefix.
            ("whisper-1", "openai"),
        ):
            with self.subTest(model=model), override_plugin(STT_MODEL=model):
                options, resolved = LiteLLMPipeline().configuration("STT")
                self.assertEqual(resolved, provider)
                self.assertEqual(options["model"], model)
                self.assertNotIn("custom_llm_provider", options)

    @override_plugin(
        AWS_REGION_NAME="us-east-1",
        AWS_ACCESS_KEY_ID="synthetic-access-key",
        AWS_SECRET_ACCESS_KEY="synthetic-secret-key",
    )
    def test_bedrock_models_take_aws_credentials_from_settings(self):
        aws = {
            "aws_region_name": "us-east-1",
            "aws_access_key_id": "synthetic-access-key",
            "aws_secret_access_key": "synthetic-secret-key",
        }
        with override_plugin(
            EXTRACTION_MODEL="bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0"
        ):
            options, provider = LiteLLMPipeline().configuration("EXTRACTION")
        self.assertEqual(provider, "bedrock")
        self.assertEqual({key: options[key] for key in aws}, aws)
        with override_plugin(EXTRACTION_MODEL="openai/gpt-4o-mini"):
            options, provider = LiteLLMPipeline().configuration("EXTRACTION")
        self.assertEqual(provider, "openai")
        self.assertFalse(set(aws) & set(options))
        # Unset settings are not sent, so LiteLLM's own lookup still applies.
        with override_plugin(
            EXTRACTION_MODEL="bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
            AWS_ACCESS_KEY_ID="",
            AWS_SECRET_ACCESS_KEY="",
        ):
            options, provider = LiteLLMPipeline().configuration("EXTRACTION")
        self.assertEqual(options["aws_region_name"], "us-east-1")
        self.assertNotIn("aws_access_key_id", options)

    @override_plugin(
        STT_MODEL="openai/whisper-1", STT_TIMEOUT_SECONDS=40, STT_API_KEY="stt-key"
    )
    def test_segment_stage_falls_back_to_the_recording_stage(self):
        pipeline = LiteLLMPipeline()
        with patch.object(
            LITELLM, "transcription", return_value={"text": "Synthetic"}
        ) as transcription:
            pipeline.transcribe(raw_audio(), language="en", segment=True)
            self.assertEqual(
                transcription.call_args.kwargs["model"], "openai/whisper-1"
            )
            with override_plugin(
                STT_SEGMENT_MODEL="groq/whisper-large-v3",
                STT_SEGMENT_API_KEY="segment-key",
            ):
                pipeline.transcribe(raw_audio(), language="en", segment=True)
                options = transcription.call_args.kwargs
                self.assertEqual(options["model"], "groq/whisper-large-v3")
                self.assertEqual(options["api_key"], "segment-key")
                # STT_SEGMENT_TIMEOUT_SECONDS=0 takes the recording's timeout.
                self.assertEqual(options["timeout"], 40)
                pipeline.transcribe(raw_audio(), language="en", segment=False)
                self.assertEqual(
                    transcription.call_args.kwargs["model"], "openai/whisper-1"
                )

    @override_plugin(STT_MODEL="deepgram/nova-3")
    def test_model_prefix_and_native_credentials(self):
        with patch.object(
            LITELLM,
            "transcription",
            return_value=LITELLM.TranscriptionResponse(text="Synthetic transcript"),
        ) as transcription:
            result = LiteLLMPipeline().transcribe(raw_audio(), language=None)
        self.assertEqual(result.text, "Synthetic transcript")
        self.assertFalse(result.translated)
        options = transcription.call_args.kwargs
        self.assertEqual(options["model"], "deepgram/nova-3")
        for key in ("api_key", "api_base", "custom_llm_provider", "language"):
            self.assertNotIn(key, options)


def sarvam_reply(transcript="Cough for three days.", language_code="ml-IN"):
    return httpx.Response(
        200,
        json={"transcript": transcript, "language_code": language_code},
        request=httpx.Request("POST", "https://api.sarvam.ai/speech-to-text"),
    )


class SarvamTests(ScribeTestMixin, SimpleTestCase):
    plugin = {
        "STT_MODEL": "openai/whisper-1",
        "STT_SEGMENT_MODEL": "sarvam/saaras:v4",
        "STT_SEGMENT_API_KEY": "test-sarvam",
    }

    def setUp(self):
        super().setUp()
        self.post = self.enterContext(
            patch("scribe.sarvam.httpx.post", return_value=sarvam_reply())
        )

    def transcribe(self, language="ml", audio=None):
        return LiteLLMPipeline().transcribe(
            audio or wav_audio(2, name="0.wav"), language=language, segment=True
        )

    def test_language_codes(self):
        for language, code in (
            ("ml", "ml-IN"),
            ("ML", "ml-IN"),
            ("hi", "hi-IN"),
            ("en", "en-IN"),
            ("ml-IN", "ml-IN"),
            (None, "unknown"),
            ("", "unknown"),
            ("auto", "unknown"),
            ("unknown", "unknown"),
        ):
            with self.subTest(language=language):
                self.assertEqual(sarvam.language_code(language), code)

    def test_saaras_translates_unless_the_speech_is_english(self):
        for language, code, mode in (
            ("ml", "ml-IN", "translate"),
            ("hi", "hi-IN", "translate"),
            (None, "unknown", "translate"),
            ("auto", "unknown", "translate"),
            ("en", "en-IN", "transcribe"),
            ("en-IN", "en-IN", "transcribe"),
        ):
            with self.subTest(language=language):
                result = self.transcribe(language)
                self.assertEqual(result.text, "Cough for three days.")
                self.assertEqual(result.language, "ml-IN")
                self.assertTrue(result.translated)
                url = self.post.call_args.args[0]
                options = self.post.call_args.kwargs
                self.assertEqual(url, "https://api.sarvam.ai/speech-to-text")
                self.assertEqual(
                    options["data"],
                    {"model": "saaras:v4", "language_code": code, "mode": mode},
                )
                self.assertEqual(
                    options["headers"], {"api-subscription-key": "test-sarvam"}
                )
                name, unused_audio, content_type = options["files"]["file"]
                self.assertEqual((name, content_type), ("0.wav", "audio/wav"))
                self.assertFalse(options["follow_redirects"])
                self.assertEqual(options["timeout"], 120)
                usage = dict(result.usage)
                self.assertIsInstance(usage.pop("latency_ms"), int)
                # Pay as you go: ₹0.49 a minute, kept in rupees.
                self.assertAlmostEqual(usage.pop("cost"), 2 / 60 * 0.49)
                self.assertEqual(
                    usage,
                    {
                        "function": "stt",
                        "provider": "sarvam",
                        "model": "sarvam/saaras:v4",
                        "audio_seconds": 2.0,
                        "currency": "INR",
                    },
                )

    @override_plugin(STT_SEGMENT_MODEL="sarvam/saarika:v2.5")
    def test_saarika_only_transcribes(self):
        result = self.transcribe("ml")
        self.assertNotIn("mode", self.post.call_args.kwargs["data"])
        self.assertEqual(self.post.call_args.kwargs["data"]["model"], "saarika:v2.5")
        self.assertFalse(result.translated)
        self.assertTrue(self.transcribe("en").translated)
        # Every Sarvam model and mode has the same price.
        self.assertAlmostEqual(result.usage["cost"], 2 / 60 * 0.49)

    def test_audio_over_thirty_seconds_is_refused_without_a_request(self):
        with self.assertRaises(ProviderResponseError):
            self.transcribe(audio=wav_audio(31))
        self.post.assert_not_called()
        self.transcribe(audio=wav_audio(30))
        self.post.assert_called_once()

    @override_plugin(STT_SEGMENT_BASE_URL="https://sarvam-proxy.example/v1/")
    def test_base_url_and_configured_price(self):
        with override_plugin(STT_SEGMENT_PRICE_PER_MINUTE=0.6):
            result = self.transcribe()
        self.assertEqual(
            self.post.call_args.args[0],
            "https://sarvam-proxy.example/v1/speech-to-text",
        )
        # The setting is in Sarvam's own currency.
        self.assertAlmostEqual(result.usage["cost"], 0.02)
        self.assertEqual(result.usage["currency"], "INR")

    def test_incomplete_configuration_makes_no_request(self):
        for overrides in (
            {"STT_SEGMENT_API_KEY": ""},
            {"STT_SEGMENT_API_VERSION": "2024-01-01"},
            {"STT_SEGMENT_BASE_URL": "ftp://speech.example"},
            {"STT_SEGMENT_BASE_URL": "https://user:secret@speech.example"},
        ):
            with self.subTest(overrides=overrides), override_plugin(**overrides):
                with self.assertRaises(PipelineNotConfigured):
                    self.transcribe()
        self.post.assert_not_called()

    def test_a_reply_with_no_words_is_an_empty_transcript(self):
        for transcript in (" ", None):
            with self.subTest(transcript=transcript):
                self.post.return_value = sarvam_reply(transcript, None)
                result = self.transcribe()
                self.assertEqual(result.text.strip(), "")
                self.assertEqual(result.usage["currency"], "INR")

    def test_invalid_replies_are_rejected(self):
        for reply, error in (
            (sarvam_reply(12), ProviderResponseError),
            (sarvam_reply("Cough", []), ProviderResponseError),
            (
                httpx.Response(
                    200,
                    text="not json",
                    request=httpx.Request("POST", "https://api.sarvam.ai"),
                ),
                sarvam.SarvamError,
            ),
            (
                httpx.Response(
                    200, json=[], request=httpx.Request("POST", "https://api.sarvam.ai")
                ),
                sarvam.SarvamError,
            ),
        ):
            with self.subTest(reply=reply):
                self.post.return_value = reply
                with self.assertRaises(error):
                    self.transcribe()

    def test_whole_recording_keeps_the_recording_model(self):
        with patch.object(
            LITELLM, "transcription", return_value={"text": "Synthetic"}
        ) as transcription:
            result = LiteLLMPipeline().transcribe(
                wav_audio(40, name="full-recording.wav"), language="ml"
            )
        self.post.assert_not_called()
        self.assertEqual(transcription.call_args.kwargs["model"], "openai/whisper-1")
        self.assertFalse(result.translated)

    @override_plugin(STT_MODEL="sarvam/saaras:v4", STT_API_KEY="test-sarvam-full")
    def test_sarvam_recording_model_serves_the_full_retry(self):
        result = LiteLLMPipeline().transcribe(
            wav_audio(20, name="3.wav"), language="ml", segment=False
        )
        self.assertTrue(result.translated)
        self.assertEqual(
            self.post.call_args.kwargs["headers"],
            {"api-subscription-key": "test-sarvam-full"},
        )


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
                schema["properties"]["choice"]["description"],
                'Keep verbatim.; Allowed values: "A", "B", null',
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
            'Allowed items: "left", "right"',
            model["properties"]["sites"]["description"],
        )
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


class ProviderWorkerTests(ProviderSDKMixin, ScribeTestMixin, TestCase):
    plugin = {
        "STT_MODEL": "openai/whisper-1",
        "STT_API_KEY": "test-stt-key",
        "EXTRACTION_MODEL": "openai/gpt-4o-mini",
        "EXTRACTION_API_KEY": "test-extraction-key",
    }

    def setUp(self):
        super().setUp()
        self.session = self.new_session(
            outputs=[{"type": "transcript"}, FORM, {"type": "note"}], language="en"
        )
        self.store(self.session, 0, wav_bytes())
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
        process_segment(self.session.audio_segments.get().pk)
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
        self.assertEqual(sum("file" in request for request in self.requests), 1)
        # English speech is not translated.
        self.assertEqual(
            list(self.session.usage_events.values_list("function", flat=True)),
            ["stt", "extraction", "extraction", "extraction"],
        )

    def test_provider_errors_are_sanitized_and_outputs_are_isolated(self):
        self.mock_sdk(
            [
                {"text": "Synthetic transcript", "language": "en"},
                LITELLM.InternalServerError(
                    "PRIVATE provider payload", "openai", "test"
                ),
                completion({"note": "Synthetic note"}),
            ]
        )
        process_segment(self.session.audio_segments.get().pk)
        with self.assertLogs("scribe.processing", level="WARNING") as logs:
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

    def test_unusable_answers_are_metered_and_a_cut_off_answer_is_named(self):
        self.mock_sdk(
            [
                {"text": "Synthetic transcript", "language": "en"},
                completion({"days": 1}, finish_reason="length"),
                completion('{"note":'),
            ]
        )
        process_segment(self.session.audio_segments.get().pk)
        with self.assertLogs("scribe.processing", level="WARNING"):
            process_run(self.session.runs.get().pk)
        self.assertEqual(
            [
                output.errors[0]["code"] if output.errors else None
                for output in self.session.outputs.all()
            ],
            [None, "output_truncated", "extraction_failed"],
        )
        events = list(self.session.usage_events.all())
        self.assertEqual(
            [event.function for event in events], ["stt", "extraction", "extraction"]
        )
        self.assertEqual([event.input_tokens for event in events], [0, 1200, 1200])
        self.assertTrue(all(event.latency_ms is not None for event in events))

    def test_a_segment_with_no_words_is_done_and_metered(self):
        self.mock_sdk([{"text": " ", "language": "en"}])
        segment = self.session.audio_segments.get()
        process_segment(segment.pk)
        segment.refresh_from_db()
        self.assertEqual((segment.status, segment.error_code), ("done", ""))
        event = self.session.usage_events.get()
        self.assertEqual((event.function, event.run_id), ("stt", None))
        self.assertIsNotNone(event.latency_ms)


class AudioDurationTests(SimpleTestCase):
    def test_float_wav_from_the_recorder_is_measured(self):
        audio = BytesIO(float_wav_bytes([0.0] * 24000))
        self.assertEqual(audio_duration(audio), 1.5)
        self.assertEqual(audio.tell(), 0)

    def test_pcm_wav_is_measured_and_unreadable_audio_is_zero(self):
        self.assertEqual(audio_duration(wav_audio(2)), 2.0)
        audio = raw_audio(b"not audio")
        self.assertEqual(audio_duration(audio), 0.0)
        self.assertEqual(audio.tell(), 0)


class LiteLLMWireTests(ScribeTestMixin, SimpleTestCase):
    """The real LiteLLM and httpx clients against a local server."""

    plugin = {
        "STT_MODEL": "openai/whisper-1",
        "STT_API_KEY": "test-speech",
        "EXTRACTION_MODEL": "openai/gpt-4o-mini",
        "EXTRACTION_API_KEY": "test-extract",
    }

    def setUp(self):
        super().setUp()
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
        self.base_url = f"http://127.0.0.1:{server.server_port}/v1"
        self.enterContext(
            override_plugin(
                STT_BASE_URL=self.base_url,
                STT_SEGMENT_BASE_URL=f"{self.base_url}/sarvam/",
                EXTRACTION_BASE_URL=self.base_url,
            )
        )

    def test_actual_sdk_transcription_and_extraction(self):
        self.responses.extend(
            [(200, {"text": "Synthetic cough"}), (200, completion({"note": "Cough"}))]
        )
        pipeline = LiteLLMPipeline()
        self.assertEqual(
            pipeline.transcribe(
                raw_audio(b"original audio bytes", "original.wav"), language="en"
            ).text,
            "Synthetic cough",
        )
        self.assertEqual(
            pipeline.structure("Synthetic cough", {"type": "note"}).data,
            {"note": "Cough"},
        )
        speech, extraction = self.requests
        self.assertEqual(speech[0], "/v1/audio/transcriptions")
        self.assertEqual(speech[1]["Authorization"], "Bearer test-speech")
        self.assertIn(b"whisper-1", speech[2])
        self.assertNotIn(b"openai/whisper-1", speech[2])
        self.assertIn(b"original audio bytes", speech[2])
        self.assertEqual(extraction[0], "/v1/chat/completions")
        self.assertEqual(extraction[1]["Authorization"], "Bearer test-extract")
        self.assertEqual(
            json.loads(extraction[2])["response_format"]["type"], "json_schema"
        )

    def test_actual_sdk_translation_to_english(self):
        self.responses.append((200, completion("Cough for three days.")))
        english, usage = LiteLLMPipeline().translate_to_english("മൂന്ന് ദിവസമായി ചുമ", "ml")
        self.assertEqual(english, "Cough for three days.")
        self.assertEqual(usage["function"], "translation")
        path, headers, body = self.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer test-extract")
        payload = json.loads(body)
        self.assertEqual(payload["model"], "gpt-4o-mini")
        self.assertNotIn("temperature", payload)
        self.assertEqual(payload["messages"][1]["content"], "മൂന്ന് ദിവസമായി ചുമ")

    @override_plugin(
        STT_SEGMENT_MODEL="sarvam/saaras:v4",
        STT_SEGMENT_API_KEY="test-sarvam",
        STT_SEGMENT_TIMEOUT_SECONDS=30,
    )
    def test_sarvam_segment_stage_transcribes_and_translates(self):
        for language, code, mode in [
            ("ml", b"ml-IN", b"translate"),
            (None, b"unknown", b"translate"),
            ("auto", b"unknown", b"translate"),
            ("hi", b"hi-IN", b"translate"),
            ("en", b"en-IN", b"transcribe"),
        ]:
            with self.subTest(language=language):
                self.responses.append(
                    (
                        200,
                        {
                            "transcript": "Cough for three days.",
                            "language_code": "ml-IN",
                        },
                    )
                )
                result = LiteLLMPipeline().transcribe(
                    raw_audio(b"segment audio", "0.wav"),
                    language=language,
                    segment=True,
                )
                self.assertEqual(result.text, "Cough for three days.")
                self.assertEqual(result.language, "ml-IN")
                self.assertTrue(result.translated)
                path, headers, body = self.requests[-1]
                self.assertEqual(path, "/v1/sarvam/speech-to-text")
                self.assertEqual(headers["api-subscription-key"], "test-sarvam")
                self.assertNotIn("Authorization", headers)
                self.assertIn(b"segment audio", body)
                self.assertIn(b'name="model"\r\n\r\nsaaras:v4\r\n', body)
                self.assertIn(b'name="mode"\r\n\r\n' + mode + b"\r\n", body)
                self.assertIn(b'name="language_code"\r\n\r\n' + code + b"\r\n", body)

    @override_plugin(STT_SEGMENT_MODEL="sarvam/saaras:v4", STT_SEGMENT_API_KEY="k")
    def test_whole_recording_keeps_the_configured_speech_model(self):
        self.responses.append((200, {"text": "Synthetic cough"}))
        LiteLLMPipeline().transcribe(
            raw_audio(b"whole recording", "full-recording.wav"), language="ml"
        )
        self.assertEqual(self.requests[-1][0], "/v1/audio/transcriptions")

    @override_plugin(STT_SEGMENT_MODEL="sarvam/saaras:v4", STT_SEGMENT_API_KEY="k")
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
            ((200, {"transcript": 12}), ProviderResponseError),
            (
                (200, {"transcript": "Cough", "language_code": []}),
                ProviderResponseError,
            ),
        ]:
            with self.subTest(response=response):
                self.responses.append(response)
                before = len(self.requests)
                with self.assertRaises(expected):
                    LiteLLMPipeline().transcribe(
                        raw_audio(b"segment audio", "0.wav"),
                        language="ml",
                        segment=True,
                    )
                self.assertEqual(len(self.requests), before + 1)

    def test_actual_sdk_does_not_retry_provider_errors(self):
        self.responses.append((500, {"error": {"message": "Synthetic failure"}}))
        with self.assertRaises(LITELLM.InternalServerError):
            LiteLLMPipeline().structure("Synthetic transcript", {"type": "note"})
        self.assertEqual(len(self.requests), 1)

    def test_actual_sdk_does_not_retry_transcription_errors(self):
        self.responses.append((500, {"error": {"message": "Synthetic failure"}}))
        with self.assertRaises(
            (openai.InternalServerError, LITELLM.InternalServerError)
        ):
            LiteLLMPipeline().transcribe(raw_audio(), language=None)
        self.assertEqual(len(self.requests), 1)

    @override_plugin(
        EXTRACTION_MODEL="anthropic/claude-sonnet-4-5",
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
        with override_plugin(EXTRACTION_BASE_URL=self.base_url.removesuffix("/v1")):
            result = LiteLLMPipeline().structure("Synthetic cough", {"type": "note"})
        self.assertEqual(result.data, {"note": "Cough"})
        self.assertEqual(len(self.requests), 1)
        path, headers, body = self.requests[0]
        self.assertEqual(path, "/v1/messages")
        self.assertEqual(headers["x-api-key"], "test-extract")
        self.assertEqual(json.loads(body)["model"], "claude-sonnet-4-5")

    def bedrock_reply(self, content):
        return (
            200,
            {
                "output": {"message": {"role": "assistant", "content": content}},
                "stopReason": "tool_use" if "toolUse" in content[0] else "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                "metrics": {"latencyMs": 1},
            },
        )

    @override_plugin(
        EXTRACTION_MODEL="bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
        EXTRACTION_API_KEY="",
        AWS_REGION_NAME="us-east-1",
        AWS_ACCESS_KEY_ID="synthetic-access-key",
        AWS_SECRET_ACCESS_KEY="synthetic-secret-key",
    )
    def test_actual_sdk_bedrock_signs_with_the_plugin_aws_credentials(self):
        self.responses.append(
            self.bedrock_reply(
                [
                    {
                        "toolUse": {
                            "toolUseId": "synthetic-tool-use",
                            "name": "json_tool_call",
                            "input": {"note": "Cough"},
                        }
                    }
                ]
            )
        )
        # Care's own AWS environment must not be used for model calls.
        with patch.dict(
            os.environ,
            {
                "AWS_ACCESS_KEY_ID": "care-access-key",
                "AWS_SECRET_ACCESS_KEY": "care-secret-key",
                "AWS_REGION_NAME": "ap-south-1",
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
        self.assertIn("Credential=synthetic-access-key/", headers["authorization"])
        self.assertIn("/us-east-1/bedrock/aws4_request", headers["authorization"])
        self.assertNotIn("x-amz-security-token", headers)
        payload = json.loads(body)
        self.assertIn("Synthetic cough", json.dumps(payload["messages"]))
        tool = payload["toolConfig"]["tools"][0]["toolSpec"]
        self.assertEqual(tool["name"], "json_tool_call")
        self.assertEqual(
            tool["inputSchema"]["json"], build_schemas({"type": "note"})[0]
        )

    @override_plugin(
        EXTRACTION_MODEL="bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
        EXTRACTION_API_KEY="synthetic-stage-bedrock-key",
        AWS_REGION_NAME="us-west-2",
    )
    def test_actual_sdk_bedrock_api_key_is_a_bearer_token(self):
        self.responses.append(self.bedrock_reply([{"text": '{"note":"Cough"}'}]))
        with patch.dict(os.environ, {"AWS_EC2_METADATA_DISABLED": "true"}, clear=True):
            result = LiteLLMPipeline().structure("Synthetic cough", {"type": "note"})
        self.assertEqual(result.data, {"note": "Cough"})
        path, headers, body = self.requests[-1]
        self.assertTrue(path.endswith("/converse"))
        headers = {key.lower(): value for key, value in headers.items()}
        self.assertEqual(headers["authorization"], "Bearer synthetic-stage-bedrock-key")
        self.assertNotIn("x-amz-security-token", headers)

    @override_plugin(
        EXTRACTION_MODEL="bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
        EXTRACTION_API_KEY="synthetic-bedrock-key",
        AWS_REGION_NAME="us-east-1",
    )
    def test_actual_sdk_bedrock_does_not_retry_provider_errors(self):
        self.responses.append((500, {"message": "Synthetic failure"}))
        with (
            patch.dict(os.environ, {"AWS_EC2_METADATA_DISABLED": "true"}, clear=True),
            self.assertRaises(LITELLM.ServiceUnavailableError),
        ):
            LiteLLMPipeline().structure("Synthetic transcript", {"type": "note"})
        self.assertEqual(len(self.requests), 1)
