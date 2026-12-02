from datetime import timedelta
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import transaction
from django.test import TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from scribe.accounts.authentication import mint_session_token
from scribe.accounts.models import Account, ApiToken
from scribe.sessions.api.errors import SessionError
from scribe.sessions.models import AudioChunk, AudioSegment, Session
from scribe.sessions.pipeline import OutputResult, TranscriptResult
from scribe.sessions.processing import defer_for_segments, process_run
from scribe.sessions.services import create_session, store_audio, store_part
from scribe.sessions.streaming import (
    claim_segment,
    dispatch_segments,
    finish_segment,
    process_segment,
)

ROOT = "/api/v1/scribe_sessions"


class StreamingPipeline:
    def transcribe(self, audio, *, language, segment=False):
        text = audio.read().decode()
        if text == "fail":
            raise ValueError("Sensitive provider detail")
        return TranscriptResult(text, "en")

    def structure(self, transcript, declaration):
        return OutputResult({"note": transcript})


@override_settings(
    SCRIBE_PIPELINE_BACKEND="scribe.sessions.tests.test_streaming.StreamingPipeline"
)
class StreamingAPITests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        override = override_settings(MEDIA_ROOT=directory.name)
        override.enable()
        self.addCleanup(override.disable)
        account = Account.objects.create(name="Synthetic stream clinic")
        token, unused_secret = ApiToken.issue(account)
        self.session = create_session(
            token, {"mode": "consultation", "outputs": [{"type": "transcript"}]}
        )
        secret, unused_expiry = mint_session_token(self.session)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
        self.url = f"{ROOT}/{self.session.pk}"

    @override_settings(
        SCRIBE_PIPELINE_BACKEND="scribe.sessions.pipeline.LiteLLMPipeline"
    )
    def test_segment_transcription_requests_the_short_audio_stage(self):
        self.upload("segments", 0)
        with patch(
            "scribe.sessions.pipeline.LiteLLMPipeline.transcribe",
            return_value=TranscriptResult("Synthetic transcript", "en"),
        ) as transcribe:
            process_segment(self.session.audio_segments.get().pk)
        self.assertTrue(transcribe.call_args.kwargs["segment"])

    def upload(self, kind, seq, data=b"synthetic bytes", **extra):
        key = "chunk" if kind == "chunks" else "segment"
        return self.client.post(
            f"{self.url}/audio/{kind}",
            {
                "seq": seq,
                key: SimpleUploadedFile("audio.wav", data, "audio/wav"),
                **extra,
            },
            format="multipart",
        )

    def store_chunk(self, seq, data, **extra):
        return store_part(
            self.session.pk,
            SimpleUploadedFile("audio.wav", data, "audio/wav"),
            seq,
            **extra,
        )

    def test_stored_chunks_replace_without_continuity(self):
        self.store_chunk(2, b"last", final=True)
        self.assertEqual(self.store_chunk(0, b"first").seq, 0)
        self.store_chunk(0, b"replacement")
        parts = list(self.session.audio_chunks.all())
        self.assertEqual([part.seq for part in parts], [0, 2])
        self.assertTrue(parts[1].final)
        self.assertEqual(sum(part.byte_size for part in parts), 15)
        self.assertEqual(self.client.post(f"{self.url}/commit").status_code, 202)
        with self.assertRaises(SessionError):
            self.store_chunk(1, b"late")

    def test_segments_are_a_valid_commit_source(self):
        self.assertEqual(self.upload("segments", 0).data, {"received": 0})
        self.assertEqual(self.client.post(f"{self.url}/commit").status_code, 202)

    def test_upload_and_commit_dispatch_only_after_commit(self):
        with (
            patch(
                "scribe.sessions.tasks.transcribe_segment.apply_async"
            ) as segment_job,
            patch("scribe.sessions.tasks.process_session_run.apply_async") as run_job,
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.upload("segments", 0)
            self.client.post(f"{self.url}/commit")
            segment_job.assert_not_called()
            run_job.assert_not_called()
        segment_job.assert_called_once_with(
            args=[self.session.audio_segments.get().pk], retry=False
        )
        run_job.assert_called_once_with(args=[self.session.runs.get().pk], retry=False)

    def test_rolled_back_upload_does_not_dispatch(self):
        with (
            patch("scribe.sessions.tasks.transcribe_segment.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            with transaction.atomic():
                self.upload("segments", 0)
                transaction.set_rollback(True)
        publish.assert_not_called()
        self.assertFalse(self.session.audio_segments.exists())

    def test_targeted_dispatch_does_not_publish_other_segments(self):
        self.upload("segments", 0)
        with (
            patch("scribe.sessions.tasks.transcribe_segment.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.upload("segments", 1)
        publish.assert_called_once_with(
            args=[self.session.audio_segments.get(seq=1).pk], retry=False
        )
        self.assertEqual(self.session.audio_segments.get(seq=0).deliveries, 0)

    def test_immediate_publish_failure_keeps_recovery_work(self):
        with (
            patch(
                "scribe.sessions.tasks.transcribe_segment.apply_async",
                side_effect=ConnectionError,
            ),
            patch(
                "scribe.sessions.tasks.process_session_run.apply_async",
                side_effect=ConnectionError,
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.assertEqual(self.upload("segments", 0).status_code, 200)
            self.assertEqual(self.client.post(f"{self.url}/commit").status_code, 202)
        segment = self.session.audio_segments.get()
        run = self.session.runs.get()
        self.assertEqual(segment.status, "pending")
        self.assertEqual(run.status, "pending")
        self.assertIsNone(run.event.last_published_at)
        self.assertGreater(segment.available_at, timezone.now())
        self.assertGreater(run.event.available_at, timezone.now())

    def test_live_transcript_is_ordered_and_not_persisted_until_settlement(self):
        self.upload("segments", 5, b"later")
        self.upload("segments", 0, b"first")
        segments = list(self.session.audio_segments.all())
        process_segment(segments[1].pk)
        self.assertEqual(self.client.get(self.url).data["transcript"]["text"], "later")
        self.assertFalse(hasattr(self.session, "transcript"))
        self.client.post(f"{self.url}/commit")
        run = self.session.runs.get()
        process_run(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, "pending")
        self.assertEqual(run.attempts, 0)
        self.assertGreater(run.event.available_at, timezone.now())
        process_segment(segments[0].pk)
        self.assertEqual(
            self.client.get(self.url).data["transcript"]["text"], "first later"
        )
        with patch.object(StreamingPipeline, "transcribe") as transcribe:
            process_run(run.pk)
            process_segment(segments[0].pk)
            process_run(run.pk)
        transcribe.assert_not_called()
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        self.assertEqual(self.session.transcript.text, "first later")
        self.assertEqual(
            self.client.get(self.url).data["segments"][0]["status"], "done"
        )

    def test_only_last_segment_wakes_deferred_run_after_commit(self):
        self.upload("segments", 0, b"first")
        self.upload("segments", 1, b"last")
        self.client.post(f"{self.url}/commit")
        run = self.session.runs.get()
        process_run(run.pk)
        first, last = list(self.session.audio_segments.all())
        with (
            patch("scribe.sessions.tasks.process_session_run.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            process_segment(first.pk)
        publish.assert_not_called()
        with (
            patch("scribe.sessions.tasks.process_session_run.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            process_segment(last.pk)
            self.assertLessEqual(run.event.available_at, timezone.now())
            publish.assert_not_called()
        publish.assert_called_once_with(args=[run.pk], retry=False)
        process_run(run.pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")

    def test_last_failed_segment_wakes_deferred_run(self):
        self.upload("segments", 0, b"fail")
        self.client.post(f"{self.url}/commit")
        run = self.session.runs.get()
        process_run(run.pk)
        with (
            patch("scribe.sessions.tasks.process_session_run.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            process_segment(self.session.audio_segments.get().pk)
        publish.assert_called_once_with(args=[run.pk], retry=False)
        process_run(run.pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "failed")

    def test_exhausted_segment_wakes_deferred_run(self):
        self.upload("segments", 0)
        self.client.post(f"{self.url}/commit")
        run = self.session.runs.get()
        process_run(run.pk)
        segment = self.session.audio_segments.get()
        AudioSegment.objects.filter(pk=segment.pk).update(attempts=3)
        with (
            patch("scribe.sessions.tasks.process_session_run.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.assertIsNone(claim_segment(segment.pk))
        publish.assert_called_once_with(args=[run.pk], retry=False)

    def test_failed_wakeup_publish_remains_recoverable(self):
        self.upload("segments", 0)
        self.client.post(f"{self.url}/commit")
        run = self.session.runs.get()
        process_run(run.pk)
        with (
            patch(
                "scribe.sessions.tasks.process_session_run.apply_async",
                side_effect=ConnectionError,
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            process_segment(self.session.audio_segments.get().pk)
        run.refresh_from_db()
        self.assertEqual(run.status, "pending")
        self.assertGreater(run.event.available_at, timezone.now())
        self.assertIsNone(run.event.last_published_at)

    def test_segment_finishing_before_deferral_is_not_missed(self):
        self.upload("segments", 0, b"last")
        self.client.post(f"{self.url}/commit")
        run = self.session.runs.get()

        def finish_then_defer(claimed):
            process_segment(self.session.audio_segments.get().pk)
            defer_for_segments(claimed)

        with (
            patch(
                "scribe.sessions.processing.defer_for_segments",
                side_effect=finish_then_defer,
            ),
            patch("scribe.sessions.tasks.process_session_run.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            process_run(run.pk)
        publish.assert_called_once_with(args=[run.pk], retry=False)
        process_run(run.pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")

    def test_segment_precedence_and_retry_never_retranscribes_segments(self):
        store_audio(
            self.session.pk, SimpleUploadedFile("whole.wav", b"fallback", "audio/wav")
        )
        self.store_chunk(0, b"chunk fallback")
        self.upload("segments", 0, b"fail")
        segment = self.session.audio_segments.get()
        process_segment(segment.pk)
        self.client.post(f"{self.url}/commit")
        segment.refresh_from_db()
        self.assertEqual(segment.status, "pending")
        process_segment(segment.pk)
        run = self.session.runs.get()
        with patch.object(StreamingPipeline, "transcribe") as transcribe:
            process_run(run.pk)
        transcribe.assert_not_called()
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "failed")
        self.assertEqual(
            self.session.runs.get().error_code, "segment_transcription_failed"
        )
        self.assertNotIn("Sensitive", str(self.client.get(self.url).data))
        self.assertEqual(self.client.post(f"{self.url}/commit").status_code, 409)
        self.assertEqual(self.client.post(f"{self.url}/retry").status_code, 202)
        with patch.object(StreamingPipeline, "transcribe") as transcribe:
            process_segment(segment.pk)
        transcribe.assert_not_called()
        segment.refresh_from_db()
        self.assertEqual(segment.status, "failed")
        self.session.refresh_from_db()
        self.assertEqual(self.session.transcription_source, "full_recording")

    def test_chunk_assembly_is_durable_ordered_and_reused(self):
        self.store_chunk(2, b"last")
        self.store_chunk(0, b"first ")
        self.client.post(f"{self.url}/commit")
        run = self.session.runs.get()
        with patch.object(StreamingPipeline, "transcribe", side_effect=ValueError):
            process_run(run.pk)
        audio = self.session.audio_files.get()
        with audio.data.open("rb") as source:
            self.assertEqual(source.read(), b"first last")
        self.assertEqual(audio.byte_size, 10)
        self.assertEqual(self.session.audio_chunks.count(), 2)
        self.assertEqual(self.client.post(f"{self.url}/retry").status_code, 202)
        process_run(self.session.runs.latest("number").pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.transcript.text, "first last")
        self.assertEqual(self.session.audio_files.count(), 1)

    def test_whole_file_precedes_chunks(self):
        store_audio(
            self.session.pk, SimpleUploadedFile("whole.wav", b"whole", "audio/wav")
        )
        self.store_chunk(0, b"chunks")
        self.client.post(f"{self.url}/commit")
        process_run(self.session.runs.get().pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.transcript.text, "whole")
        self.assertEqual(self.session.audio_files.count(), 1)

    def test_replacement_revokes_old_claim_and_done_text(self):
        self.upload("segments", 0, b"old")
        segment = self.session.audio_segments.get()
        old = claim_segment(segment.pk)
        self.assertIsNone(claim_segment(segment.pk))
        self.upload("segments", 0, b"new")
        self.assertFalse(finish_segment(old, status="done", text="stale"))
        process_segment(segment.pk)
        segment.refresh_from_db()
        self.assertEqual(segment.text, "new")
        self.upload("segments", 0, b"new")
        with patch.object(StreamingPipeline, "transcribe") as transcribe:
            process_segment(segment.pk)
        transcribe.assert_not_called()
        self.upload("segments", 0, b"newest")
        self.assertIsNone(self.client.get(self.url).data["transcript"])
        process_segment(segment.pk)
        self.assertEqual(self.client.get(self.url).data["transcript"]["text"], "newest")

    def test_stale_segment_lease_and_recovery_budget(self):
        self.upload("segments", 0)
        segment = self.session.audio_segments.get()
        first = claim_segment(segment.pk)
        AudioSegment.objects.filter(pk=segment.pk).update(
            lease_expires_at=timezone.now() - timedelta(seconds=1)
        )
        second = claim_segment(segment.pk)
        self.assertNotEqual(first.lease_token, second.lease_token)
        self.assertFalse(finish_segment(first, status="done", text="stale"))
        AudioSegment.objects.filter(pk=segment.pk).update(
            attempts=3, lease_expires_at=timezone.now() - timedelta(seconds=1)
        )
        self.assertIsNone(claim_segment(segment.pk))
        segment.refresh_from_db()
        self.assertEqual(segment.status, "failed")
        self.assertEqual(segment.error_code, "segment_retry_exhausted")

    def test_broker_failure_does_not_lose_segments(self):
        self.upload("segments", 0)
        segment = self.session.audio_segments.get()
        self.assertEqual(dispatch_segments(Mock(side_effect=ConnectionError)), 0)
        segment.refresh_from_db()
        self.assertEqual(segment.status, "pending")
        self.assertGreater(segment.available_at, timezone.now())
        AudioSegment.objects.filter(pk=segment.pk).update(available_at=timezone.now())
        publisher = Mock()
        self.assertEqual(dispatch_segments(publisher), 1)
        publisher.assert_called_once_with(segment.pk)
        process_segment(segment.pk)
        self.assertEqual(dispatch_segments(publisher), 0)

    def test_part_limits_validation_and_independent_budgets(self):
        for seq in (-1, "no", "1.5", 2147483648):
            self.assertEqual(self.upload("segments", seq).status_code, 422)
        self.assertEqual(self.upload("segments", 0, b"").status_code, 422)
        with patch("scribe.sessions.services.MAX_PART_BYTES", 2):
            self.assertEqual(self.upload("segments", 0, b"123").status_code, 422)
            with self.assertRaises(SessionError):
                self.store_chunk(0, b"123")
        with patch("scribe.sessions.services.MAX_AUDIO_BYTES", 4):
            self.store_chunk(0, b"1234")
            self.assertEqual(self.upload("segments", 0, b"1234").status_code, 200)
            self.assertEqual(self.upload("segments", 1, b"1").status_code, 422)
            self.assertEqual(self.upload("segments", 0, b"1").status_code, 200)
            self.assertEqual(self.upload("segments", 1, b"123").status_code, 200)
            with self.assertRaises(SessionError):
                self.store_chunk(1, b"1")
            self.store_chunk(0, b"1")
            self.store_chunk(1, b"123")
        self.assertEqual(
            self.upload("segments", 3, b"1", final="nonsense").status_code, 422
        )

    def test_part_auth_expiry_and_state(self):
        browser = APIClient()
        self.assertEqual(browser.get(self.url).status_code, 401)
        secret, unused_expiry = mint_session_token(self.session)
        browser.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
        self.assertEqual(browser.get(self.url).status_code, 202)
        self.assertEqual(
            browser.post(
                f"{self.url}/audio/segments",
                {
                    "seq": 0,
                    "segment": SimpleUploadedFile(
                        "part.wav", b"synthetic", "audio/wav"
                    ),
                },
                format="multipart",
            ).status_code,
            200,
        )
        foreign = Account.objects.create(name="Other account")
        secret, unused_expiry = mint_session_token(
            Session.objects.create(account=foreign)
        )
        browser.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
        self.assertEqual(browser.get(self.url).status_code, 404)
        self.assertEqual(browser.post(f"{self.url}/audio/segments").status_code, 404)
        Session.objects.filter(pk=self.session.pk).update(modality="document")
        self.assertEqual(self.upload("segments", 0).status_code, 409)
        Session.objects.filter(pk=self.session.pk).update(
            modality="audio", expires_at=timezone.now() - timedelta(seconds=1)
        )
        self.assertEqual(self.upload("segments", 0).status_code, 410)

    def test_replacement_rollback_preserves_original_blob(self):
        self.store_chunk(0, b"original")
        part = self.session.audio_chunks.get()
        with (
            patch.object(AudioChunk, "save", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            store_part(
                self.session.pk, SimpleUploadedFile("audio.wav", b"new", "audio/wav"), 0
            )
        part.refresh_from_db()
        with part.data.open("rb") as source:
            self.assertEqual(source.read(), b"original")
        self.assertEqual(part.byte_size, 8)

    def test_successful_replacement_removes_only_old_attachment(self):
        self.store_chunk(0, b"original")
        original = self.session.audio_chunks.get()
        with self.captureOnCommitCallbacks(execute=True):
            self.store_chunk(0, b"replacement")
        replacement = self.session.audio_chunks.get()
        self.assertFalse(original.data.storage.exists(original.data.name))
        self.assertTrue(replacement.data.storage.exists(replacement.data.name))
