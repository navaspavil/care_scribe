import uuid
from datetime import timedelta
from unittest.mock import Mock, patch

from django.test import TestCase
from django.utils import timezone

from scribe.llm import (
    OutputResult,
    OutputTruncated,
    ProviderResponseError,
    TranscriptResult,
    litellm,
)
from scribe.models import (
    OutboxEvent,
    Output,
    ProcessingRun,
    Session,
    Transcript,
)
from scribe.processing import (
    claim_run,
    dispatch_outbox,
    finalize,
    process_run,
    save_if_owned,
)
from scribe.services import (
    commit_session,
    retry_full_recording,
    retry_structuring,
)
from scribe.streaming import process_segment
from scribe.tests.base import ScribeTestMixin, override_plugin, wav_bytes


class FakePipeline:
    def transcribe(self, audio, *, language, segment=False):
        return TranscriptResult(
            "Synthetic transcription",
            language or "en",
            {
                "function": "stt",
                "provider": "groq",
                "model": "groq/whisper-large-v3",
                "audio_seconds": 12.5,
                "cost": 0.0004,
            },
            translated=True,
        )

    def structure(self, transcript, declaration):
        if declaration.get("template_ref") == "fail":
            raise ValueError("Sensitive provider failure detail")
        return OutputResult(
            {"note": "Synthetic note"},
            usage={
                "function": "extraction",
                "provider": "bedrock",
                "model": "bedrock/synthetic-model",
                "input_tokens": 1000,
                "output_tokens": 200,
                "cost": 0.002,
            },
        )


class ProcessingTests(ScribeTestMixin, TestCase):
    plugin = {"PIPELINE_BACKEND": "scribe.tests.test_processing.FakePipeline"}

    def setUp(self):
        super().setUp()
        self.session = self.new_session(
            outputs=[
                {"type": "transcript"},
                {"type": "note"},
                {"type": "note", "template_ref": "fail"},
            ]
        )
        self.store(self.session, 0, wav_bytes())
        commit_session(self.session.pk)
        process_segment(self.session.audio_segments.get().pk)
        self.run = self.session.runs.get()

    def test_shared_transcript_output_isolation_and_duplicate_job(self):
        process_run(self.run.pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "partial")
        transcript = Transcript.objects.get(session=self.session)
        self.assertEqual(transcript.text, "Synthetic transcription")
        self.assertEqual(transcript.language, "en")
        self.assertEqual(
            list(self.session.outputs.values_list("status", flat=True)),
            ["success", "success", "failure"],
        )
        self.assertNotIn(
            "Sensitive",
            str(list(self.session.outputs.values_list("errors", flat=True))),
        )
        with patch.object(FakePipeline, "transcribe") as transcribe:
            process_run(self.run.pk)
            transcribe.assert_not_called()
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, "finished")
        self.assertEqual(self.run.attempts, 1)

    def test_recommit_skips_successful_outputs_and_reuses_transcript(self):
        process_run(self.run.pk)
        commit_session(self.session.pk)
        rerun = self.session.runs.latest("number")
        with (
            patch.object(FakePipeline, "transcribe") as transcribe,
            patch.object(
                FakePipeline,
                "structure",
                return_value=OutputResult({"note": "Recovered"}),
            ) as structure,
        ):
            process_run(rerun.pk)
        transcribe.assert_not_called()
        self.assertEqual(structure.call_count, 1)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")

    def test_usage_is_recorded_per_attempt_and_accumulates_on_retry(self):
        process_run(self.run.pk)
        events = list(self.session.usage_events.all())
        self.assertEqual([event.function for event in events], ["stt", "extraction"])
        self.assertEqual(events[0].audio_seconds, 12.5)
        self.assertEqual(events[0].model, "groq/whisper-large-v3")
        self.assertEqual(events[1].input_tokens, 1000)
        self.assertEqual(float(events[1].cost), 0.002)
        # The live segment is transcribed before any run exists.
        self.assertEqual([event.run_id for event in events], [None, self.run.pk])

        commit_session(self.session.pk)
        process_run(self.session.runs.latest("number").pk)
        functions = list(self.session.usage_events.values_list("function", flat=True))
        # Recommit reuses the transcript and the successful output, so nothing
        # new is charged; the failing output never reaches the provider.
        self.assertEqual(functions, ["stt", "extraction"])

        retry_full_recording(self.session.pk)
        process_run(self.session.runs.latest("number").pk)
        functions = list(self.session.usage_events.values_list("function", flat=True))
        self.assertEqual(functions, ["stt", "extraction", "stt", "extraction"])
        self.assertAlmostEqual(
            float(sum(event.cost for event in self.session.usage_events.all())),
            0.0048,
        )

    def test_unusable_full_recording_transcription_is_metered(self):
        process_run(self.run.pk)
        retry_full_recording(self.session.pk)
        run = self.session.runs.latest("number")
        failure = ProviderResponseError(
            usage={"function": "stt", "audio_seconds": 12.5, "latency_ms": 900}
        )
        with (
            patch.object(FakePipeline, "transcribe", side_effect=failure),
            self.assertLogs("scribe.processing", level="WARNING"),
        ):
            process_run(run.pk)
        event = self.session.usage_events.latest("id")
        self.assertEqual(
            (event.function, event.run_id, event.audio_seconds, event.latency_ms),
            ("stt", run.pk, 12.5, 900),
        )

    def test_cut_off_translation_is_metered_and_named(self):
        Session.objects.filter(pk=self.session.pk).update(language="ml")
        self.session.audio_segments.update(translated=False)
        failure = OutputTruncated(
            usage={"function": "translation", "input_tokens": 400, "latency_ms": 5}
        )
        with (
            patch.object(
                FakePipeline, "translate_to_english", create=True, side_effect=failure
            ),
            self.assertLogs("scribe.processing", level="WARNING"),
        ):
            process_run(self.run.pk)
        event = self.session.usage_events.get(function="translation")
        self.assertEqual((event.input_tokens, event.run_id), (400, self.run.pk))
        self.assertEqual(
            {output.errors[0]["code"] for output in self.session.outputs.all()},
            {"output_truncated"},
        )

    def test_expired_lease_revokes_old_worker(self):
        old_run = claim_run(self.run.pk)
        self.assertIsNone(claim_run(self.run.pk))
        ProcessingRun.objects.filter(pk=self.run.pk).update(
            lease_expires_at=timezone.now() - timedelta(seconds=1)
        )
        current = claim_run(self.run.pk)
        self.assertNotEqual(old_run.lease_token, current.lease_token)
        action = Mock()
        self.assertFalse(save_if_owned(old_run, action))
        action.assert_not_called()
        self.assertTrue(save_if_owned(current, action))

    def test_failed_publish_is_durable_and_redelivered(self):
        self.assertEqual(dispatch_outbox(Mock(side_effect=ConnectionError())), 0)
        event = OutboxEvent.objects.get(run=self.run)
        self.assertIsNone(event.last_published_at)
        OutboxEvent.objects.filter(pk=event.pk).update(available_at=timezone.now())
        publisher = Mock()
        self.assertEqual(dispatch_outbox(publisher), 1)
        publisher.assert_called_once_with(self.run.pk)
        OutboxEvent.objects.filter(pk=event.pk).update(available_at=timezone.now())
        self.assertEqual(dispatch_outbox(publisher), 1)
        process_run(self.run.pk)
        OutboxEvent.objects.filter(pk=event.pk).update(available_at=timezone.now())
        self.assertEqual(dispatch_outbox(publisher), 0)

    def test_retries_dispatch_after_commit(self):
        process_run(self.run.pk)
        for retry in (retry_structuring, retry_full_recording):
            with self.subTest(retry=retry.__name__):
                with (
                    patch("scribe.tasks.process_session_run.apply_async") as publish,
                    self.captureOnCommitCallbacks(execute=True),
                ):
                    retry(self.session.pk)
                    publish.assert_not_called()
                run = self.session.runs.latest("number")
                publish.assert_called_once_with(args=[run.pk], retry=False)
                process_run(run.pk)

    def test_targeted_dispatch_does_not_publish_other_runs(self):
        other_session = Session.objects.create(
            status="processing",
            user_external_id=uuid.uuid4(),
            facility_external_id=uuid.uuid4(),
        )
        other_run = ProcessingRun.objects.create(session=other_session, number=1)
        other_event = OutboxEvent.objects.create(run=other_run)
        publish = Mock()
        self.assertEqual(dispatch_outbox(publish, run_id=self.run.pk), 1)
        publish.assert_called_once_with(self.run.pk)
        other_event.refresh_from_db()
        self.assertEqual(other_event.deliveries, 0)

    def test_unconfigured_provider_fails_explicitly_without_transcript(self):
        session = self.new_session(outputs=[{"type": "transcript"}, {"type": "note"}])
        self.store(session, 0, wav_bytes())
        commit_session(session.pk)
        with (
            override_plugin(PIPELINE_BACKEND="scribe.llm.LiteLLMPipeline"),
            patch.object(litellm(), "transcription") as transcription,
        ):
            segment = session.audio_segments.get()
            process_segment(segment.pk)
            segment.refresh_from_db()
            self.assertEqual(segment.status, "failed")
            self.assertEqual(segment.error_code, "pipeline_not_configured")
            run = session.runs.get()
            process_run(run.pk)
            run.refresh_from_db()
            self.assertEqual(run.error_code, "segment_transcription_failed")
            # The whole recording fails the same way.
            retry_full_recording(session.pk)
            run = session.runs.latest("number")
            process_run(run.pk)
        transcription.assert_not_called()
        session.refresh_from_db()
        run.refresh_from_db()
        self.assertEqual(session.status, "failed")
        self.assertEqual(run.error_code, "pipeline_not_configured")
        self.assertFalse(Transcript.objects.filter(session=session).exists())
        self.assertFalse(session.outputs.exclude(status="failure").exists())
        self.assertEqual(
            session.outputs.first().errors[0]["code"], "pipeline_not_configured"
        )

    def test_exhausted_worker_recovery_finishes(self):
        ProcessingRun.objects.filter(pk=self.run.pk).update(attempts=3)
        process_run(self.run.pk)
        self.run.refresh_from_db()
        self.assertEqual(self.run.error_code, "worker_retry_exhausted")
        self.assertEqual(self.run.status, "finished")
        self.assertFalse(Output.objects.exclude(status="failure").exists())

    def test_finalization_is_atomic_when_lease_deadline_crosses(self):
        run = claim_run(self.run.pk)
        self.session.outputs.update(status="success")
        original_save = Session.save

        def save_then_expire(session, *args, **kwargs):
            original_save(session, *args, **kwargs)
            ProcessingRun.objects.filter(pk=run.pk).update(
                lease_expires_at=timezone.now() - timedelta(seconds=1)
            )

        with patch.object(Session, "save", save_then_expire):
            self.assertTrue(finalize(run))
        self.session.refresh_from_db()
        run.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        self.assertEqual(run.status, "finished")
