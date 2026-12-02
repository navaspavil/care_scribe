from datetime import timedelta
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.utils import timezone

from scribe.accounts.models import Account, ApiToken
from scribe.sessions.models import (
    OutboxEvent,
    Output,
    ProcessingRun,
    Session,
    Transcript,
)
from scribe.sessions.pipeline import OutputResult, TranscriptResult
from scribe.sessions.processing import (
    claim_run,
    dispatch_outbox,
    finalize,
    process_run,
    save_if_owned,
)
from scribe.sessions.services import (
    commit_session,
    create_session,
    retry_full_recording,
    retry_structuring,
    store_audio,
)


class FakePipeline:
    def transcribe(self, audio, *, language, segment=False):
        if audio.read() != b"first-recording":
            raise AssertionError(
                "Whole-file transcription must use the first attachment"
            )
        return TranscriptResult(
            "Synthetic transcription",
            language or "en",
            {
                "function": "stt",
                "provider": "groq",
                "model": "whisper-large-v3",
                "audio_seconds": 12.5,
                "cost": 0.0004,
            },
        )

    def structure(self, transcript, declaration):
        if declaration.get("template_ref") == "fail":
            raise ValueError("Sensitive provider failure detail")
        return OutputResult(
            {"note": "Synthetic note"},
            usage={
                "function": "extraction",
                "provider": "bedrock",
                "model": "gpt-5.6-luna",
                "input_tokens": 1000,
                "output_tokens": 200,
                "cost": 0.002,
            },
        )


@override_settings(
    SCRIBE_PIPELINE_BACKEND="scribe.sessions.tests.test_processing.FakePipeline"
)
class ProcessingTests(TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        settings = override_settings(MEDIA_ROOT=self.directory.name)
        settings.enable()
        self.addCleanup(settings.disable)
        account = Account.objects.create(name="Clinic")
        token, unused_secret = ApiToken.issue(account)
        self.session = create_session(
            token,
            {
                "mode": "consultation",
                "outputs": [
                    {"type": "transcript"},
                    {"type": "note"},
                    {"type": "note", "template_ref": "fail"},
                ],
            },
        )
        store_audio(
            self.session.pk,
            SimpleUploadedFile("first.wav", b"first-recording", "audio/wav"),
        )
        store_audio(
            self.session.pk,
            SimpleUploadedFile("second.wav", b"second-recording", "audio/wav"),
        )
        commit_session(self.session.pk)
        self.run = self.session.runs.get()

    def test_first_file_shared_transcript_output_isolation_and_duplicate_job(self):
        process_run(self.run.pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "partial")
        self.assertEqual(
            Transcript.objects.get(session=self.session).text, "Synthetic transcription"
        )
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

    def test_usage_is_recorded_per_attempt_and_accumulates_on_recommit(self):
        process_run(self.run.pk)
        events = list(self.session.usage_events.all())
        self.assertEqual([event.function for event in events], ["stt", "extraction"])
        self.assertEqual(events[0].audio_seconds, 12.5)
        self.assertEqual(events[0].model, "whisper-large-v3")
        self.assertEqual(events[1].input_tokens, 1000)
        self.assertEqual(float(events[1].cost), 0.002)
        self.assertEqual([event.run_id for event in events], [self.run.pk] * 2)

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
                    patch(
                        "scribe.sessions.tasks.process_session_run.apply_async"
                    ) as publish,
                    self.captureOnCommitCallbacks(execute=True),
                ):
                    retry(self.session.pk)
                    publish.assert_not_called()
                run = self.session.runs.latest("number")
                publish.assert_called_once_with(args=[run.pk], retry=False)
                process_run(run.pk)

    def test_targeted_dispatch_does_not_publish_other_runs(self):
        other_session = Session.objects.create(
            account=self.session.account, status="processing"
        )
        other_run = ProcessingRun.objects.create(session=other_session, number=1)
        other_event = OutboxEvent.objects.create(run=other_run)
        publish = Mock()
        self.assertEqual(dispatch_outbox(publish, run_id=self.run.pk), 1)
        publish.assert_called_once_with(self.run.pk)
        other_event.refresh_from_db()
        self.assertEqual(other_event.deliveries, 0)

    @override_settings(
        SCRIBE_PIPELINE_BACKEND="scribe.sessions.pipeline.LiteLLMPipeline",
        STT_MODEL="",
    )
    def test_unconfigured_provider_fails_explicitly_without_transcript(self):
        with patch("scribe.sessions.pipeline.litellm.transcription") as transcription:
            process_run(self.run.pk)
        transcription.assert_not_called()
        self.session.refresh_from_db()
        self.run.refresh_from_db()
        self.assertEqual(self.session.status, "failed")
        self.assertEqual(self.run.error_code, "pipeline_not_configured")
        self.assertFalse(Transcript.objects.exists())
        self.assertFalse(Output.objects.exclude(status="failure").exists())

    def test_exhausted_worker_recovery_finishes(self):
        ProcessingRun.objects.filter(pk=self.run.pk).update(attempts=3)
        process_run(self.run.pk)
        self.run.refresh_from_db()
        self.assertEqual(self.run.error_code, "worker_retry_exhausted")
        self.assertEqual(self.run.status, "finished")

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
