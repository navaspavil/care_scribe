from datetime import timedelta
from unittest.mock import Mock, patch

import httpx
from django.db import transaction
from django.utils import timezone
from rest_framework.test import APIClient

from scribe.errors import ScribeError
from scribe.llm import OutputResult, TranscriptResult
from scribe.models import AudioSegment, Session
from scribe.processing import defer_for_segments, process_run
from scribe.streaming import (
    claim_segment,
    dispatch_segments,
    finish_segment,
    process_segment,
)
from scribe.tests.base import ScribeAPITestCase, override_plugin


class StreamingPipeline:
    def transcribe(self, audio, *, language, segment=False):
        text = audio.read().decode()
        if text == "fail":
            raise ValueError("Sensitive provider detail")
        return TranscriptResult(text, "en", translated=True)

    def structure(self, transcript, declaration):
        return OutputResult({"note": transcript})


class StreamingAPITests(ScribeAPITestCase):
    plugin = {"PIPELINE_BACKEND": "scribe.tests.test_streaming.StreamingPipeline"}

    def setUp(self):
        super().setUp()
        self.session = self.api_session()

    def send(self, seq, data=b"synthetic bytes", **upload):
        return self.upload(self.session, seq, data, **upload)

    def commit(self):
        return self.client.post(self.url(self.session, "commit/"))

    def get(self):
        return self.client.get(self.url(self.session))

    @override_plugin(PIPELINE_BACKEND="scribe.llm.LiteLLMPipeline")
    def test_segment_transcription_requests_the_short_audio_stage(self):
        self.send(0)
        with patch(
            "scribe.llm.LiteLLMPipeline.transcribe",
            return_value=TranscriptResult(
                "Synthetic transcript", "en", translated=True
            ),
        ) as transcribe:
            process_segment(self.session.audio_segments.get().pk)
        self.assertTrue(transcribe.call_args.kwargs["segment"])
        self.assertIsNone(transcribe.call_args.kwargs["language"])
        segment = self.session.audio_segments.get()
        self.assertEqual(segment.status, "done")
        self.assertTrue(segment.translated)

    def test_segments_replace_by_sequence_without_continuity(self):
        self.store(self.session, 2, b"last")
        self.assertEqual(self.store(self.session, 0, b"first").seq, 0)
        self.store(self.session, 0, b"replacement")
        parts = list(self.session.audio_segments.all())
        self.assertEqual([part.seq for part in parts], [0, 2])
        self.assertEqual(sum(part.byte_size for part in parts), 15)
        self.assertEqual(self.commit().status_code, 202)
        with self.assertRaises(ScribeError) as raised:
            self.store(self.session, 1, b"late")
        self.assertEqual(raised.exception.status_code, 409)

    def test_segments_are_a_valid_commit_source(self):
        self.assertEqual(self.send(0).data, {"received": 0})
        self.assertEqual(self.commit().status_code, 202)

    def test_upload_and_commit_dispatch_only_after_commit(self):
        with (
            patch("scribe.tasks.transcribe_segment.apply_async") as segment_job,
            patch("scribe.tasks.process_session_run.apply_async") as run_job,
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.send(0)
            self.commit()
            segment_job.assert_not_called()
            run_job.assert_not_called()
        segment_job.assert_called_once_with(
            args=[self.session.audio_segments.get().pk], retry=False
        )
        run_job.assert_called_once_with(args=[self.session.runs.get().pk], retry=False)

    def test_rolled_back_upload_does_not_dispatch(self):
        with (
            patch("scribe.tasks.transcribe_segment.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            with transaction.atomic():
                self.send(0)
                transaction.set_rollback(True)
        publish.assert_not_called()
        self.assertFalse(self.session.audio_segments.exists())

    def test_targeted_dispatch_does_not_publish_other_segments(self):
        self.send(0)
        with (
            patch("scribe.tasks.transcribe_segment.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.send(1)
        publish.assert_called_once_with(
            args=[self.session.audio_segments.get(seq=1).pk], retry=False
        )
        self.assertEqual(self.session.audio_segments.get(seq=0).deliveries, 0)

    def test_immediate_publish_failure_keeps_recovery_work(self):
        with (
            patch(
                "scribe.tasks.transcribe_segment.apply_async",
                side_effect=ConnectionError,
            ),
            patch(
                "scribe.tasks.process_session_run.apply_async",
                side_effect=ConnectionError,
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.assertEqual(self.send(0).status_code, 200)
            self.assertEqual(self.commit().status_code, 202)
        segment = self.session.audio_segments.get()
        run = self.session.runs.get()
        self.assertEqual(segment.status, "pending")
        self.assertEqual(run.status, "pending")
        self.assertIsNone(run.event.last_published_at)
        self.assertGreater(segment.available_at, timezone.now())
        self.assertGreater(run.event.available_at, timezone.now())

    def test_live_transcript_is_ordered_and_not_persisted_until_settlement(self):
        self.send(5, b"later")
        self.send(0, b"first")
        segments = list(self.session.audio_segments.all())
        process_segment(segments[1].pk)
        transcript = self.get().data["transcript"]
        self.assertEqual(
            transcript, {"text": "later", "language": "en", "edited": False}
        )
        self.assertFalse(hasattr(self.session, "transcript"))
        self.commit()
        run = self.session.runs.get()
        process_run(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, "pending")
        self.assertEqual(run.attempts, 0)
        self.assertGreater(run.event.available_at, timezone.now())
        process_segment(segments[0].pk)
        self.assertEqual(self.get().data["transcript"]["text"], "first later")
        with patch.object(StreamingPipeline, "transcribe") as transcribe:
            process_run(run.pk)
            process_segment(segments[0].pk)
            process_run(run.pk)
        transcribe.assert_not_called()
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        self.assertEqual(self.session.transcript.text, "first later")
        self.assertEqual(self.session.transcript.language, "en")
        self.assertEqual(self.get().data["segments"][0]["status"], "done")

    def test_only_last_segment_wakes_deferred_run_after_commit(self):
        self.send(0, b"first")
        self.send(1, b"last")
        self.commit()
        run = self.session.runs.get()
        process_run(run.pk)
        first, last = list(self.session.audio_segments.all())
        with (
            patch("scribe.tasks.process_session_run.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            process_segment(first.pk)
        publish.assert_not_called()
        with (
            patch("scribe.tasks.process_session_run.apply_async") as publish,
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
        self.send(0, b"fail")
        self.commit()
        run = self.session.runs.get()
        process_run(run.pk)
        with (
            patch("scribe.tasks.process_session_run.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            process_segment(self.session.audio_segments.get().pk)
        publish.assert_called_once_with(args=[run.pk], retry=False)
        process_run(run.pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "failed")

    def test_exhausted_segment_wakes_deferred_run(self):
        self.send(0)
        self.commit()
        run = self.session.runs.get()
        process_run(run.pk)
        segment = self.session.audio_segments.get()
        AudioSegment.objects.filter(pk=segment.pk).update(attempts=3)
        with (
            patch("scribe.tasks.process_session_run.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.assertIsNone(claim_segment(segment.pk))
        publish.assert_called_once_with(args=[run.pk], retry=False)

    def test_failed_wakeup_publish_remains_recoverable(self):
        self.send(0)
        self.commit()
        run = self.session.runs.get()
        process_run(run.pk)
        with (
            patch(
                "scribe.tasks.process_session_run.apply_async",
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
        self.send(0, b"last")
        self.commit()
        run = self.session.runs.get()

        def finish_then_defer(claimed):
            process_segment(self.session.audio_segments.get().pk)
            defer_for_segments(claimed)

        with (
            patch(
                "scribe.processing.defer_for_segments",
                side_effect=finish_then_defer,
            ),
            patch("scribe.tasks.process_session_run.apply_async") as publish,
            self.captureOnCommitCallbacks(execute=True),
        ):
            process_run(run.pk)
        publish.assert_called_once_with(args=[run.pk], retry=False)
        process_run(run.pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")

    def test_failed_segment_fails_the_run_and_retry_never_retranscribes_segments(self):
        self.send(0, b"fail")
        segment = self.session.audio_segments.get()
        process_segment(segment.pk)
        self.commit()
        segment.refresh_from_db()
        # Commit gives a failed segment another chance.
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
        response = self.get()
        self.assertEqual(
            response.data["segments"][0]["error_code"], "transcription_failed"
        )
        self.assertNotIn("Sensitive", str(response.data))
        self.assertEqual(self.commit().status_code, 409)
        self.assertEqual(
            self.client.post(self.url(self.session, "retry/")).status_code, 202
        )
        with patch.object(StreamingPipeline, "transcribe") as transcribe:
            process_segment(segment.pk)
        transcribe.assert_not_called()
        segment.refresh_from_db()
        self.assertEqual(segment.status, "failed")
        self.session.refresh_from_db()
        self.assertEqual(self.session.transcription_source, "full_recording")

    def test_a_segment_with_no_words_is_done_and_the_rest_is_used(self):
        self.send(0, b"Synthetic words")
        self.send(1, b" ")
        self.send(2, b"More synthetic words")
        self.commit()
        for segment in self.session.audio_segments.all():
            process_segment(segment.pk)
        self.assertEqual(
            list(self.session.audio_segments.values_list("status", flat=True)),
            ["done", "done", "done"],
        )
        live = self.get().data["transcript"]["text"]
        self.assertEqual(live, "Synthetic words More synthetic words")
        process_run(self.session.runs.get().pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        self.assertEqual(self.session.transcript.text, live)

    def test_a_recording_with_no_words_fails(self):
        self.send(0, b" ")
        self.commit()
        process_segment(self.session.audio_segments.get().pk)
        self.assertIsNone(self.get().data["transcript"])
        with self.assertLogs("scribe.processing", level="WARNING"):
            process_run(self.session.runs.get().pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "failed")
        self.assertEqual(self.session.runs.get().error_code, "transcription_failed")

    def test_transient_segment_errors_are_tried_again_after_a_delay(self):
        self.send(0)
        self.commit()
        segment = self.session.audio_segments.get()
        publish = Mock()
        with (
            patch.object(
                StreamingPipeline,
                "transcribe",
                side_effect=[
                    httpx.ReadTimeout("slow"),
                    TranscriptResult("Synthetic words", "en", translated=True),
                ],
            ),
            self.assertLogs("scribe.streaming", level="WARNING"),
        ):
            started = timezone.now()
            process_segment(segment.pk)
            segment.refresh_from_db()
            self.assertEqual(
                (segment.status, segment.attempts, segment.error_code),
                ("pending", 1, "transcription_failed"),
            )
            self.assertGreaterEqual(
                segment.available_at, started + timedelta(seconds=3)
            )
            # Not before the delay has passed.
            self.assertEqual(dispatch_segments(publish), 0)
            AudioSegment.objects.filter(pk=segment.pk).update(
                available_at=timezone.now()
            )
            self.assertEqual(dispatch_segments(publish), 1)
            process_segment(segment.pk)
        segment.refresh_from_db()
        self.assertEqual(
            (segment.status, segment.text, segment.error_code),
            ("done", "Synthetic words", ""),
        )
        process_run(self.session.runs.get().pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")

    def test_a_segment_fails_after_three_transient_errors(self):
        self.send(0)
        self.commit()
        segment = self.session.audio_segments.get()
        busy = httpx.HTTPStatusError(
            "busy",
            request=httpx.Request("POST", "https://speech.example"),
            response=httpx.Response(503),
        )
        delays = []
        with (
            patch.object(StreamingPipeline, "transcribe", side_effect=busy) as call,
            self.assertLogs("scribe.streaming", level="WARNING"),
        ):
            for _attempt in range(3):
                started = timezone.now()
                process_segment(segment.pk)
                segment.refresh_from_db()
                if segment.status == "pending":
                    delays.append((segment.available_at - started).total_seconds())
        self.assertEqual(call.call_count, 3)
        self.assertEqual([round(delay) for delay in delays], [3, 10])
        self.assertEqual(
            (segment.status, segment.attempts, segment.error_code),
            ("failed", 3, "transcription_failed"),
        )
        process_run(self.session.runs.get().pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "failed")
        self.assertEqual(
            self.session.runs.get().error_code, "segment_transcription_failed"
        )

    def test_a_corrected_transcript_fills_a_session_whose_segment_failed(self):
        self.session = self.api_session(
            outputs=[
                {"type": "transcript"},
                {"type": "form", "fields": [{"key": "note", "type": "string"}]},
            ]
        )
        self.send(0, b"Synthetic words")
        self.send(1, b"fail")
        self.commit()
        with self.assertLogs("scribe.streaming", level="WARNING"):
            for segment in self.session.audio_segments.all():
                process_segment(segment.pk)
        process_run(self.session.runs.get().pk)
        response = self.get()
        # Filly shows the words that were transcribed, for the clinician to
        # complete.
        self.assertEqual(response.data["status"], "failed")
        self.assertEqual(response.data["transcript"]["text"], "Synthetic words")
        corrected = "Synthetic words, and what was missed"
        response = self.client.post(
            self.url(self.session, "retry/"),
            {"scope": "structuring", "transcript": corrected},
            format="json",
        )
        self.assertEqual(response.status_code, 202, response.data)
        process_run(self.session.runs.latest("number").pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        self.assertEqual(
            (self.session.transcript.text, self.session.transcript.edited),
            (corrected, True),
        )
        self.assertEqual(
            self.session.outputs.get(output_type="form").result, {"note": corrected}
        )

    def test_replacement_revokes_old_claim_and_done_text(self):
        self.send(0, b"old")
        segment = self.session.audio_segments.get()
        old = claim_segment(segment.pk)
        self.assertIsNone(claim_segment(segment.pk))
        self.send(0, b"new")
        self.assertFalse(finish_segment(old, status="done", text="stale"))
        process_segment(segment.pk)
        segment.refresh_from_db()
        self.assertEqual(segment.text, "new")
        self.send(0, b"new")
        with patch.object(StreamingPipeline, "transcribe") as transcribe:
            process_segment(segment.pk)
        transcribe.assert_not_called()
        self.send(0, b"newest")
        self.assertIsNone(self.get().data["transcript"])
        process_segment(segment.pk)
        self.assertEqual(self.get().data["transcript"]["text"], "newest")

    def test_stale_segment_lease_and_recovery_budget(self):
        self.send(0)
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
        self.send(0)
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

    def test_part_limits_and_validation(self):
        for seq in (-1, "no", "1.5", 2147483648):
            with self.subTest(seq=seq):
                self.assertEqual(self.send(seq).status_code, 400)
        self.assertEqual(self.send(0, b"").status_code, 400)
        self.assertEqual(
            self.client.post(
                self.url(self.session, "audio/segments/"),
                {"seq": 0},
                format="multipart",
            ).status_code,
            400,
        )
        with patch("scribe.services.MAX_PART_BYTES", 2):
            self.assertEqual(self.send(0, b"123").status_code, 400)
        with patch("scribe.services.MAX_AUDIO_BYTES", 4):
            self.assertEqual(self.send(0, b"1234").status_code, 200)
            self.assertEqual(self.send(1, b"1").status_code, 400)
            # A replacement only counts once.
            self.assertEqual(self.send(0, b"1").status_code, 200)
            self.assertEqual(self.send(1, b"123").status_code, 200)
        self.assertEqual(self.session.audio_segments.count(), 2)

    def test_part_access_expiry_and_state(self):
        self.assertEqual(
            APIClient().post(self.url(self.session, "audio/segments/")).status_code, 403
        )
        self.assertEqual(self.send(0).status_code, 200)
        Session.objects.filter(pk=self.session.pk).update(modality="document")
        self.assertEqual(self.send(0, b"other").status_code, 409)
        Session.objects.filter(pk=self.session.pk).update(
            modality="audio", expires_at=timezone.now() - timedelta(seconds=1)
        )
        response = self.send(0, b"other")
        self.assertEqual(response.status_code, 410)
        self.assertEqual(response.data["error"]["code"], "session_expired")

    def test_replacement_rollback_preserves_original_blob(self):
        self.store(self.session, 0, b"original")
        part = self.session.audio_segments.get()
        with (
            patch.object(AudioSegment, "save", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            self.store(self.session, 0, b"new")
        part.refresh_from_db()
        with part.data.open("rb") as source:
            self.assertEqual(source.read(), b"original")
        self.assertEqual(part.byte_size, 8)
        self.assertEqual(part.data.storage.listdir("")[1], [part.data.name])

    def test_successful_replacement_removes_only_old_attachment(self):
        self.store(self.session, 0, b"original")
        original = self.session.audio_segments.get()
        with self.captureOnCommitCallbacks(execute=True):
            self.store(self.session, 0, b"replacement")
        replacement = self.session.audio_segments.get()
        self.assertFalse(original.data.storage.exists(original.data.name))
        self.assertTrue(replacement.data.storage.exists(replacement.data.name))
