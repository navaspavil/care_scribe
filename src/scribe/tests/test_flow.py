"""End to end through the API: recording, the English transcript, and retries.

Model calls go through the real LiteLLMPipeline, with LiteLLM's and Sarvam's
network calls replaced.
"""

import json
import os
import struct
import wave
from unittest.mock import patch

import httpx

from scribe.llm import TRANSLATION_POLICY, OutputResult, litellm
from scribe.models import Session, Transcript, UsageEvent
from scribe.processing import process_run
from scribe.streaming import process_segment
from scribe.tests.base import ROOT, ScribeAPITestCase, override_plugin, wav_bytes

LITELLM = litellm()
FORM_FIELDS = [{"key": "symptom", "type": "string"}]
FORM_OUTPUTS = [{"type": "transcript"}, {"type": "form", "fields": FORM_FIELDS}]


def chat(content, usage=None):
    return {
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        "usage": usage or {"prompt_tokens": 100, "completion_tokens": 20},
    }


def pcm_samples(audio):
    with wave.open(audio, "rb") as recording:
        frames = recording.getnframes()
        return struct.unpack(f"<{frames}h", recording.readframes(frames))


class FlowTests(ScribeAPITestCase):
    plugin = {
        "STT_MODEL": "groq/whisper-large-v3",
        "EXTRACTION_MODEL": "openai/gpt-4o-mini",
    }

    def setUp(self):
        super().setUp()
        self.transcriptions = []
        self.completions = []
        self.sarvam_calls = []
        self.transcription_replies = []
        self.completion_replies = []
        self.sarvam_replies = []
        self.enterContext(
            patch.object(LITELLM, "transcription", side_effect=self.fake_transcription)
        )
        self.enterContext(
            patch.object(LITELLM, "completion", side_effect=self.fake_completion)
        )
        self.enterContext(
            patch("scribe.sarvam.httpx.post", side_effect=self.fake_sarvam)
        )

    def fake_transcription(self, *, file, **options):
        name, audio = file
        self.transcriptions.append({"name": name, "audio": audio, **options})
        self.transcriptions[-1]["samples"] = pcm_samples(audio)
        reply = self.transcription_replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def fake_completion(self, **options):
        self.completions.append(options)
        reply = self.completion_replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def fake_sarvam(self, url, **options):
        name, audio, content_type = options["files"]["file"]
        self.sarvam_calls.append({"url": url, "samples": pcm_samples(audio), **options})
        transcript = self.sarvam_replies.pop(0)
        return httpx.Response(
            200,
            json={"transcript": transcript, "language_code": "ml-IN"},
            request=httpx.Request("POST", url),
        )

    def record(self, session, *recordings):
        """Uploads and transcribes each segment, then commits."""
        for seq, samples in enumerate(recordings):
            response = self.upload(session, seq, wav_bytes(samples), name=f"{seq}.wav")
            self.assertEqual(response.status_code, 200, response.data)
        for segment in session.audio_segments.all():
            process_segment(segment.pk)
        response = self.client.post(self.url(session, "commit/"))
        self.assertEqual(response.status_code, 202, response.data)
        return session.runs.get()

    def retry(self, session, body=None):
        return self.client.post(self.url(session, "retry/"), body, format="json")

    def functions(self, session):
        return list(session.usage_events.values_list("function", flat=True))

    # The English transcript

    def test_non_english_speech_is_translated_with_the_extraction_model(self):
        session = self.api_session(language="ml", outputs=FORM_OUTPUTS)
        self.transcription_replies = [{"text": "മൂന്ന് ദിവസമായി ചുമ", "language": "ml"}]
        self.completion_replies = [
            chat("Cough for three days."),
            chat(json.dumps({"symptom": "cough"})),
        ]
        run = self.record(session, [100, 200])
        self.assertEqual(self.transcriptions[0]["language"], "ml")
        self.assertFalse(session.audio_segments.get().translated)
        # The live transcript is not English yet, so it is not shown.
        self.assertIsNone(self.client.get(self.url(session)).data["transcript"])
        process_run(run.pk)
        session.refresh_from_db()
        self.assertEqual(session.status, "completed")
        self.assertEqual(session.transcript.text, "Cough for three days.")
        self.assertEqual(session.transcript.language, "en")
        translation, extraction = self.completions
        self.assertEqual(translation["model"], "openai/gpt-4o-mini")
        self.assertTrue(
            translation["messages"][0]["content"].startswith(TRANSLATION_POLICY)
        )
        self.assertIn("'ml'", translation["messages"][0]["content"])
        self.assertEqual(
            translation["messages"][1],
            {"role": "user", "content": "മൂന്ന് ദിവസമായി ചുമ"},
        )
        self.assertNotIn("temperature", translation)
        self.assertEqual(
            extraction["messages"][-1],
            {"role": "user", "content": "Cough for three days."},
        )
        response = self.client.get(self.url(session))
        self.assertEqual(
            response.data["transcript"],
            {"text": "Cough for three days.", "language": "en", "edited": False},
        )
        self.assertEqual(
            [output["result"] for output in response.data["outputs"]],
            [{"text": "Cough for three days.", "language": "en"}, {"symptom": "cough"}],
        )
        self.assertEqual(self.functions(session), ["stt", "translation", "extraction"])
        translation_event = session.usage_events.get(function="translation")
        self.assertEqual(translation_event.run_id, run.pk)
        self.assertEqual(translation_event.input_tokens, 100)
        self.assertEqual(
            response.data["usage"]["by_function"]["translation"]["total_tokens"], 120
        )

    def test_english_sessions_skip_translation(self):
        session = self.api_session(language="en")
        self.transcription_replies = [{"text": "Cough for three days."}]
        run = self.record(session, [100, 200])
        self.assertTrue(session.audio_segments.get().translated)
        self.assertEqual(
            self.client.get(self.url(session)).data["transcript"]["text"],
            "Cough for three days.",
        )
        process_run(run.pk)
        session.refresh_from_db()
        self.assertEqual(session.status, "completed")
        self.assertEqual(session.transcript.text, "Cough for three days.")
        self.assertEqual(self.completions, [])
        self.assertEqual(self.functions(session), ["stt"])

    @override_plugin(
        STT_SEGMENT_MODEL="sarvam/saaras:v4", STT_SEGMENT_API_KEY="test-sarvam"
    )
    def test_segments_sarvam_already_translated_skip_translation(self):
        session = self.api_session(language="ml")
        self.sarvam_replies = ["Cough for three days."]
        run = self.record(session, [100, 200])
        call = self.sarvam_calls[0]
        self.assertEqual(call["url"], "https://api.sarvam.ai/speech-to-text")
        self.assertEqual(
            call["data"],
            {"model": "saaras:v4", "language_code": "ml-IN", "mode": "translate"},
        )
        segment = session.audio_segments.get()
        self.assertTrue(segment.translated)
        self.assertEqual(segment.language, "ml-IN")
        self.assertEqual(
            self.client.get(self.url(session)).data["transcript"],
            {"text": "Cough for three days.", "language": "en", "edited": False},
        )
        process_run(run.pk)
        session.refresh_from_db()
        self.assertEqual(session.transcript.text, "Cough for three days.")
        self.assertEqual(session.transcript.language, "en")
        self.assertEqual(self.transcriptions, [])
        self.assertEqual(self.completions, [])
        self.assertEqual(
            list(session.usage_events.values_list("function", "provider")),
            [("stt", "sarvam")],
        )

    def test_interim_transcript_waits_until_every_done_segment_is_english(self):
        session = self.api_session(language="ml")
        for seq in range(3):
            self.upload(session, seq, wav_bytes(), name=f"{seq}.wav")
        session.audio_segments.filter(seq=0).update(
            status="done", text="Cough.", translated=True
        )
        session.audio_segments.filter(seq=1).update(
            status="done", text="ചുമ", translated=False
        )

        def transcript():
            return self.client.get(self.url(session)).data["transcript"]

        self.assertIsNone(transcript())
        session.audio_segments.filter(seq=1).update(text="No fever.", translated=True)
        # Segments still pending do not hold it back.
        self.assertEqual(
            transcript(),
            {"text": "Cough. No fever.", "language": "en", "edited": False},
        )
        Session.objects.filter(pk=session.pk).update(
            transcription_source="full_recording"
        )
        self.assertIsNone(transcript())

    def test_translation_failure_fails_the_outputs(self):
        session = self.api_session(language="ml", outputs=FORM_OUTPUTS)
        self.transcription_replies = [{"text": "ചുമ"}]
        self.completion_replies = [
            LITELLM.InternalServerError("PRIVATE provider detail", "openai", "test")
        ]
        run = self.record(session, [100, 200])
        with self.assertLogs("scribe.processing", "WARNING"):
            process_run(run.pk)
        run.refresh_from_db()
        session.refresh_from_db()
        self.assertEqual(run.error_code, "translation_failed")
        self.assertEqual(session.status, "failed")
        self.assertFalse(Transcript.objects.filter(session=session).exists())
        for output in session.outputs.all():
            self.assertEqual(output.status, "failure")
            self.assertEqual(output.errors[0]["code"], "translation_failed")
        response = self.client.get(self.url(session))
        self.assertEqual(
            response.data["outputs"][0]["errors"], ["Processing could not complete"]
        )
        self.assertNotIn("PRIVATE", str(response.data))
        self.assertEqual(self.functions(session), ["stt"])

    # Retrying the whole recording

    def test_litellm_full_retry_stitches_the_recording(self):
        session = self.api_session(language="en")
        self.transcription_replies = [
            {"text": "Cough."},
            {"text": "No fever."},
            {"text": "Cough. No fever. Recovered."},
        ]
        run = self.record(session, [100, 200], [300, 400])
        process_run(run.pk)
        response = self.retry(session, {"scope": "transcription"})
        self.assertEqual(response.status_code, 202, response.data)
        self.assertEqual(response.data["transcription_source"], "full_recording")
        process_run(session.runs.latest("number").pk)
        self.assertEqual(len(self.transcriptions), 3)
        whole = self.transcriptions[-1]
        self.assertEqual(whole["model"], "groq/whisper-large-v3")
        self.assertEqual(whole["samples"], (100, 200, 300, 400))
        # The stitched recording is not stored: only the two segments are.
        self.assertEqual(len(os.listdir(self.storage_root)), 2)
        retry_run = session.runs.latest("number")
        self.assertEqual(
            session.usage_events.filter(function="stt", run=retry_run).count(), 1
        )
        session.refresh_from_db()
        self.assertEqual(session.transcript.text, "Cough. No fever. Recovered.")
        self.assertEqual(
            list(session.audio_segments.values_list("text", flat=True)),
            ["Cough.", "No fever."],
        )

    @override_plugin(
        STT_MODEL="sarvam/saaras:v4",
        STT_API_KEY="test-sarvam",
        STT_SEGMENT_MODEL="groq/whisper-large-v3",
    )
    def test_sarvam_full_retry_transcribes_every_segment_again(self):
        session = self.api_session(language="ml")
        self.transcription_replies = [{"text": "ചുമ"}, {"text": "പനിയില്ല"}]
        self.completion_replies = [chat("First run English.")]
        run = self.record(session, [100, 200], [300, 400])
        process_run(run.pk)
        session.refresh_from_db()
        self.assertEqual(session.transcript.text, "First run English.")
        segments = list(session.audio_segments.all())
        with (
            patch("scribe.tasks.transcribe_segment.apply_async") as segment_job,
            patch("scribe.tasks.process_session_run.apply_async") as run_job,
            self.captureOnCommitCallbacks(execute=True),
        ):
            response = self.retry(session, {"scope": "transcription"})
        self.assertEqual(response.status_code, 202, response.data)
        self.assertEqual(response.data["transcription_source"], "segment_retry")
        self.assertIsNone(response.data["transcript"])
        self.assertEqual(
            response.data["segments"],
            [
                {"seq": 0, "status": "pending", "error_code": None},
                {"seq": 1, "status": "pending", "error_code": None},
            ],
        )
        self.assertEqual(
            [call.kwargs for call in segment_job.call_args_list],
            [{"args": [segment.pk], "retry": False} for segment in segments],
        )
        retry_run = session.runs.latest("number")
        run_job.assert_called_once_with(args=[retry_run.pk], retry=False)
        process_run(retry_run.pk)
        retry_run.refresh_from_db()
        self.assertEqual(retry_run.status, "pending")
        self.sarvam_replies = ["Cough.", "No fever."]
        for segment in segments:
            process_segment(segment.pk)
        process_run(retry_run.pk)
        # The recording model (Sarvam), one call per stored segment.
        self.assertEqual(
            [call["samples"] for call in self.sarvam_calls], [(100, 200), (300, 400)]
        )
        self.assertEqual(
            {call["headers"]["api-subscription-key"] for call in self.sarvam_calls},
            {"test-sarvam"},
        )
        self.assertEqual(
            {call["data"]["mode"] for call in self.sarvam_calls}, {"translate"}
        )
        self.assertEqual(len(self.transcriptions), 2)
        self.assertEqual(len(self.completions), 1)
        self.assertEqual(len(os.listdir(self.storage_root)), 2)
        session.refresh_from_db()
        self.assertEqual(session.status, "completed")
        self.assertEqual(session.transcript.text, "Cough. No fever.")
        self.assertEqual(session.transcript.language, "en")
        self.assertEqual(
            retry_run.previous_result["transcript"]["text"], "First run English."
        )
        self.assertEqual(
            list(
                UsageEvent.objects.filter(session=session).values_list(
                    "function", "provider"
                )
            ),
            [
                ("stt", "groq"),
                ("stt", "groq"),
                ("translation", "openai"),
                ("stt", "sarvam"),
                ("stt", "sarvam"),
            ],
        )

    def test_chosen_language_reaches_segments_and_full_recording_retries(self):
        cases = (
            ({}, None, None),
            ({"language": None}, None, None),
            ({"language": []}, None, None),
            ({"language": ["auto"]}, "auto", None),
            ({"language": ["ml"]}, "ml", "ml"),
            ({"language": ["ml-IN"]}, "ml-IN", "ml"),
            ({"language": ["hi"]}, "hi", "hi"),
            ({"language": ["ta", "en"]}, "ta", "ta"),
            ({"language": ["en"]}, "en", "en"),
        )
        for payload, stored, sent in cases:
            with (
                self.subTest(payload=payload),
                patch(
                    "scribe.llm.LiteLLMPipeline.translate_to_english",
                    return_value=("Synthetic transcript", {}),
                ) as translate,
            ):
                self.transcriptions.clear()
                self.transcription_replies = [{"text": "Synthetic transcript"}] * 2
                self.completion_replies = [chat(json.dumps({"symptom": "cough"}))] * 2
                created = self.client.post(
                    f"{ROOT}/",
                    {
                        "facility_id": str(self.facility.external_id),
                        "fields": FORM_FIELDS,
                        **payload,
                    },
                    format="json",
                )
                self.assertEqual(created.status_code, 201, created.data)
                self.assertEqual(created.data["language"], stored)
                session = Session.objects.get(external_id=created.data["id"])
                process_run(self.record(session, [100, 200]).pk)
                self.assertEqual(self.retry(session).status_code, 202)
                process_run(session.runs.latest("number").pk)
                self.assertEqual(len(self.transcriptions), 2)
                for call in self.transcriptions:
                    self.assertEqual(call.get("language"), sent)
                self.assertEqual(translate.call_count, 0 if sent == "en" else 2)
                session.refresh_from_db()
                self.assertEqual(session.status, "completed")
                self.assertEqual(session.transcription_source, "full_recording")

    def test_transcription_retry_takes_no_transcript_and_uses_the_full_audio(self):
        session = self.api_session()
        self.assertEqual(self.upload(session, 0, wav_bytes()).status_code, 200)
        self.assertEqual(
            self.client.post(self.url(session, "commit/")).status_code, 202
        )
        session.runs.update(status="finished")
        Session.objects.filter(pk=session.pk).update(status="failed")
        response = self.retry(
            session, {"scope": "transcription", "transcript": "edited"}
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.data,
            {
                "error": {
                    "code": "validation_error",
                    "message": "transcript cannot be supplied with scope=transcription",
                }
            },
        )
        response = self.retry(session, {"scope": "transcription"})
        self.assertEqual(response.status_code, 202, response.data)
        self.assertEqual(response.data["transcription_source"], "full_recording")

    # Retrying the extraction, with or without a corrected transcript

    def finished_session(self, language="ml"):
        session = self.api_session(language=language, outputs=FORM_OUTPUTS)
        Transcript.objects.create(session=session, text="Original text", language="en")
        session.outputs.update(status="success", result={"old": "result"})
        session.status = "completed"
        session.save()
        return session

    def structuring(self, result=None):
        """Replaces extraction; transcription and translation must not run."""
        structure = self.enterContext(
            patch(
                "scribe.llm.LiteLLMPipeline.structure",
                return_value=OutputResult(result or {"symptom": "synthetic"}),
            )
        )
        self.enterContext(
            patch(
                "scribe.llm.LiteLLMPipeline.transcribe",
                side_effect=AssertionError("Must not transcribe"),
            )
        )
        self.enterContext(
            patch(
                "scribe.llm.LiteLLMPipeline.translate_to_english",
                side_effect=AssertionError("Must not translate"),
            )
        )
        return structure

    def test_edited_transcript_retry_only_extracts_from_corrected_text(self):
        session = self.finished_session(language="ml")
        response = self.retry(
            session,
            {"scope": "structuring", "transcript": "Corrected synthetic symptom"},
        )
        self.assertEqual(response.status_code, 202, response.data)
        self.assertEqual(
            response.data["transcript"],
            {"text": "Corrected synthetic symptom", "language": "en", "edited": True},
        )
        run = session.runs.get()
        self.assertEqual(run.previous_result["transcript"]["text"], "Original text")
        structure = self.structuring({"symptom": "corrected"})
        process_run(run.pk)
        structure.assert_called_once_with(
            "Corrected synthetic symptom",
            session.outputs.get(output_type="form").declaration,
        )
        session.refresh_from_db()
        self.assertEqual(session.status, "completed")
        self.assertTrue(session.transcript.edited)
        self.assertEqual(session.transcript.language, "en")
        self.assertEqual(
            session.outputs.get(output_type="transcript").result,
            {"text": "Corrected synthetic symptom", "language": "en"},
        )
        self.assertEqual(
            self.client.get(self.url(session)).data["outputs"][1]["result"],
            {"symptom": "corrected"},
        )
        self.assertNotIn("translation", self.functions(session))

    def test_invalid_retry_bodies_preserve_previous_results(self):
        session = self.finished_session()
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
                response = self.retry(session, body)
                self.assertEqual(response.status_code, 400, response.data)
                self.assertEqual(response.data["error"]["code"], "validation_error")
        session.refresh_from_db()
        self.assertEqual(session.status, "completed")
        self.assertEqual(session.transcript.text, "Original text")
        self.assertFalse(session.transcript.edited)
        self.assertFalse(session.runs.exists())
        self.assertEqual(
            list(session.outputs.values_list("attempt", flat=True)), [0, 0]
        )

    def test_edit_requires_a_finished_session_and_may_supply_the_transcript(self):
        session = self.finished_session()
        body = {"scope": "structuring", "transcript": "Correction"}
        for status in ("created", "uploading", "processing"):
            with self.subTest(status=status):
                Session.objects.filter(pk=session.pk).update(status=status)
                self.assertEqual(self.retry(session, body).status_code, 409)
        self.assertFalse(session.runs.exists())
        # A failed transcription leaves no transcript; the clinician's text
        # becomes it.
        Session.objects.filter(pk=session.pk).update(status="failed")
        Transcript.objects.filter(session=session).delete()
        response = self.retry(session, body)
        self.assertEqual(response.status_code, 202, response.data)
        transcript = Transcript.objects.get(session=session)
        self.assertEqual(
            (transcript.text, transcript.language, transcript.edited),
            ("Correction", "en", True),
        )
        self.assertEqual(session.runs.count(), 1)
        self.assertEqual(
            list(session.outputs.values_list("status", flat=True)),
            ["pending", "pending"],
        )

    def test_structuring_without_edit_keeps_successful_transcript_output(self):
        session = self.finished_session()
        echo = {"text": "Original text", "language": "en"}
        session.outputs.filter(output_type="transcript").update(result=echo, attempt=3)
        response = self.retry(session, {"scope": "structuring"})
        self.assertEqual(response.status_code, 202, response.data)
        structure = self.structuring()
        process_run(session.runs.get().pk)
        self.assertEqual(structure.call_args.args[0], "Original text")
        output = session.outputs.get(output_type="transcript")
        self.assertEqual(output.result, echo)
        self.assertEqual(output.status, "success")
        self.assertEqual(output.attempt, 3)
        self.assertFalse(Transcript.objects.get(session=session).edited)
        self.assertEqual(session.outputs.get(output_type="form").attempt, 1)
        # A correction regenerates the transcript output too, which is spent.
        response = self.retry(
            session, {"scope": "structuring", "transcript": "Correction"}
        )
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.data["error"]["code"], "retry_limit_exceeded")

    def test_structuring_retry_limit_and_maximum_text_length(self):
        session = self.finished_session()
        body = {"scope": "structuring", "transcript": "x" * 100_000}
        self.structuring()
        for attempt in range(1, 4):
            response = self.retry(session, body)
            self.assertEqual(response.status_code, 202, response.data)
            process_run(session.runs.latest("number").pk)
            self.assertEqual(session.outputs.get(output_type="form").attempt, attempt)
        response = self.retry(session, body)
        self.assertEqual(response.status_code, 429)
        self.assertEqual(
            response.data,
            {
                "error": {
                    "code": "retry_limit_exceeded",
                    "message": "Structuring retry limit reached",
                }
            },
        )
        self.assertEqual(session.runs.count(), 3)

    def test_structuring_enqueue_failure_rolls_back_correction(self):
        session = self.finished_session()
        self.client.raise_request_exception = False
        with (
            patch(
                "scribe.services.OutboxEvent.objects.create",
                side_effect=RuntimeError,
            ),
            self.assertLogs("django.request", "ERROR"),
        ):
            response = self.retry(
                session, {"scope": "structuring", "transcript": "Correction"}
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
        session = self.finished_session()
        Session.objects.filter(pk=session.pk).update(status="uploading")
        segment = self.store(session, 0, b"original bytes")
        session.audio_segments.update(status="done", text="Original text", attempts=1)
        Session.objects.filter(pk=session.pk).update(
            status="completed", transcription_source="full_recording"
        )
        response = self.retry(
            session, {"scope": "structuring", "transcript": "Correction"}
        )
        self.assertEqual(response.status_code, 202)
        self.structuring()
        with patch("scribe.processing.stitched_recording") as assemble:
            process_run(session.runs.get().pk)
        assemble.assert_not_called()
        segment.refresh_from_db()
        self.assertEqual(segment.status, "done")
        self.assertEqual(segment.attempts, 1)
        self.assertEqual(segment.text, "Original text")
        with segment.data.open("rb") as source:
            self.assertEqual(source.read(), b"original bytes")
        session.refresh_from_db()
        self.assertEqual(session.status, "completed")
        self.assertEqual(session.transcription_source, "full_recording")
        session.outputs.filter(output_type="form").update(attempt=3)
        response = self.retry(session, {"scope": "transcription"})
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.data["error"]["code"], "retry_limit_exceeded")
