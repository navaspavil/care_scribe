import os
import struct
import wave
from datetime import timedelta
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.utils import timezone

from scribe.llm import OutputResult, TranscriptResult
from scribe.models import AudioSegment, OutboxEvent, Transcript
from scribe.processing import process_run
from scribe.services import retry_full_recording
from scribe.streaming import (
    claim_segment,
    dispatch_segments,
    finish_segment,
    process_segment,
)
from scribe.tests.base import (
    ScribeAPITestCase,
    float_wav_bytes,
    override_plugin,
    wav_bytes,
)


class FullPipeline:
    recordings = []

    def transcribe(self, audio, *, language, segment=False):
        FullPipeline.recordings.append(audio.name)
        with wave.open(audio, "rb") as recording:
            seconds = recording.getnframes() / recording.getframerate()
            if recording.readframes(recording.getnframes()) != struct.pack(
                "<4h", 100, 200, 300, 400
            ):
                raise AssertionError("Incorrect assembled PCM")
        return TranscriptResult(
            "New full-recording transcript",
            "en",
            usage={"function": "stt", "provider": "groq", "audio_seconds": seconds},
            translated=True,
        )

    def structure(self, transcript, declaration):
        return OutputResult({"note": transcript})


class SegmentRetryPipeline:
    """Records each call, as a Sarvam full retry transcribes segment by segment."""

    calls = []

    def transcribe(self, audio, *, language, segment=False):
        with wave.open(audio, "rb") as recording:
            frames = recording.getnframes()
            samples = struct.unpack(f"<{frames}h", recording.readframes(frames))
        SegmentRetryPipeline.calls.append((samples, segment))
        return TranscriptResult(f"Samples {samples[0]}", "en", translated=True)

    def structure(self, transcript, declaration):
        return OutputResult({"note": transcript})


class FullRecordingTests(ScribeAPITestCase):
    plugin = {"PIPELINE_BACKEND": "scribe.tests.test_full_recording.FullPipeline"}

    def setUp(self):
        super().setUp()
        FullPipeline.recordings = []
        self.session = self.api_session(
            outputs=[{"type": "transcript"}, {"type": "note"}]
        )
        for seq, samples in [(1, [300, 400]), (0, [100, 200])]:
            self.store(self.session, seq, wav_bytes(samples), name="part.wav")
        self.session.audio_segments.update(
            status="done", text="Old live text", translated=True
        )
        Transcript.objects.create(
            session=self.session, text="Old live transcript", language="en"
        )
        self.session.outputs.update(status="success", result={"old": "result"})
        self.session.status = "completed"
        self.session.save()

    def retry(self, body=None):
        return self.client.post(self.url(self.session, "retry/"), body, format="json")

    def stored_files(self):
        return os.listdir(self.storage_root)

    def test_full_retry_archives_rebuilds_and_regenerates_all_outputs(self):
        response = self.retry()
        self.assertEqual(response.status_code, 202, response.data)
        self.assertIsNone(response.data["transcript"])
        self.assertEqual(response.data["transcription_source"], "full_recording")
        self.assertTrue(
            all(output["status"] == "pending" for output in response.data["outputs"])
        )
        self.assertEqual(self.retry().status_code, 409)
        process_run(self.session.runs.get().pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        self.assertEqual(self.session.transcript.text, "New full-recording transcript")
        self.assertEqual(self.session.transcript.language, "en")
        self.assertEqual(
            self.session.outputs.get(output_type="note").result,
            {"note": "New full-recording transcript"},
        )
        self.assertEqual(
            list(self.session.outputs.values_list("attempt", flat=True)), [1, 1]
        )
        # Only the two segments are stored; the stitched file was temporary.
        self.assertEqual(len(self.stored_files()), 2)
        self.assertFalse(os.path.exists(FullPipeline.recordings[0]))
        usage = self.session.usage_events.get()
        self.assertEqual(usage.function, "stt")
        self.assertEqual(usage.run_id, self.session.runs.get().pk)
        self.assertEqual(usage.audio_seconds, 4 / 16000)
        self.assertEqual(self.session.audio_segments.count(), 2)
        self.assertEqual(self.session.audio_segments.first().text, "Old live text")
        previous_result = self.session.runs.get().previous_result
        self.assertEqual(previous_result["transcript"]["text"], "Old live transcript")
        self.assertEqual(previous_result["outputs"][0]["result"], {"old": "result"})
        self.assertEqual(self.session.runs.count(), 1)
        # A second retry stitches the segments again, and stores nothing either.
        self.assertEqual(self.retry().status_code, 202)
        process_run(self.session.runs.latest("number").pk)
        self.assertEqual(len(FullPipeline.recordings), 2)
        self.assertEqual(len(self.stored_files()), 2)
        self.assertEqual(self.session.usage_events.count(), 2)
        self.assertEqual(self.session.runs.count(), 2)

    def test_failed_retry_preserves_history_and_recommit_uses_full_source(self):
        self.session.audio_segments.update(status="failed", text="")
        self.retry()
        with patch.object(
            FullPipeline, "transcribe", side_effect=RuntimeError("private detail")
        ):
            process_run(self.session.runs.get().pk)
        response = self.client.get(self.url(self.session))
        self.assertEqual(response.data["status"], "failed")
        self.assertIsNone(response.data["transcript"])
        self.assertNotIn("private detail", str(response.data))
        self.assertEqual(
            self.session.runs.get().previous_result["transcript"]["text"],
            "Old live transcript",
        )
        self.assertEqual(
            self.client.post(self.url(self.session, "commit/")).status_code, 409
        )
        self.assertEqual(self.retry().status_code, 202)
        self.assertEqual(self.session.audio_segments.filter(status="failed").count(), 2)
        process_run(self.session.runs.latest("number").pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")

    def test_gaps_format_and_inflight_rejected_without_resetting_results(self):
        segment = self.session.audio_segments.get(seq=1)
        for values, status, code in (
            ({"seq": 2}, 400, "recording_incomplete"),
            ({"content_type": "audio/webm"}, 400, "unsupported_recording_format"),
            (
                {
                    "status": "transcribing",
                    "lease_expires_at": timezone.now() + timedelta(minutes=5),
                },
                409,
                "validation_error",
            ),
        ):
            with self.subTest(values=values):
                AudioSegment.objects.filter(pk=segment.pk).update(**values)
                response = self.retry()
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.data["error"]["code"], code)
                self.assertTrue(
                    Transcript.objects.filter(session=self.session).exists()
                )
                self.assertEqual(self.session.runs.count(), 0)
                AudioSegment.objects.filter(pk=segment.pk).update(
                    seq=1, content_type="audio/wav", status="done"
                )

    def test_corrupt_mismatched_and_truncated_wav_fail_without_provider_call(self):
        segment = self.session.audio_segments.get(seq=1)
        for data in (
            b"not wav",
            wav_bytes([300, 400], rate=8000),
            wav_bytes([300, 400])[:-1],
        ):
            with self.subTest(data=data):
                segment.data.save(
                    "broken.wav", SimpleUploadedFile("broken.wav", data), save=True
                )
                self.session.status = "completed"
                self.session.save()
                response = self.retry()
                self.assertEqual(response.status_code, 202)
                with patch.object(FullPipeline, "transcribe") as transcribe:
                    process_run(self.session.runs.latest("number").pk)
                transcribe.assert_not_called()
                self.assertEqual(
                    self.session.runs.latest("number").error_code,
                    "recording_assembly_failed",
                )

    def test_assembly_size_limit(self):
        self.retry()
        with (
            patch("scribe.full_recording.MAX_RECORDING_BYTES", 48),
            patch.object(FullPipeline, "transcribe") as transcribe,
        ):
            process_run(self.session.runs.get().pk)
        transcribe.assert_not_called()
        self.assertEqual(
            self.session.runs.get().error_code, "recording_assembly_failed"
        )

    def test_care_float_wav_segments_retry_without_changing_originals(self):
        originals = []
        for segment, samples in zip(
            self.session.audio_segments.all(), ([100, 200], [300, 400]), strict=True
        ):
            data = float_wav_bytes([sample / 32768 for sample in samples])
            segment.data.save("float.wav", SimpleUploadedFile("float.wav", data))
            originals.append(data)
        self.assertEqual(self.retry().status_code, 202)
        process_run(self.session.runs.get().pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        for segment, original in zip(
            self.session.audio_segments.all(), originals, strict=True
        ):
            with segment.data.open("rb") as source:
                self.assertEqual(source.read(), original)

    def test_invalid_float_audio_fails_without_provider_call(self):
        segment = self.session.audio_segments.get(seq=1)
        for index, data in enumerate(
            (
                float_wav_bytes([float("nan")]),
                float_wav_bytes([float("inf")]),
                float_wav_bytes([0.5])[:-1],
            )
        ):
            with self.subTest(index=index):
                segment.data.save(
                    "invalid.wav", SimpleUploadedFile("invalid.wav", data)
                )
                self.session.status = "completed"
                self.session.save()
                self.assertEqual(self.retry().status_code, 202)
                with patch.object(FullPipeline, "transcribe") as transcribe:
                    process_run(self.session.runs.latest("number").pk)
                transcribe.assert_not_called()
                self.assertEqual(
                    self.session.runs.latest("number").error_code,
                    "recording_assembly_failed",
                )

    def test_retry_limit_expiry_and_access(self):
        # An expired session can still be retried: only uploads and commits expire.
        self.session.expires_at = timezone.now() - timedelta(days=1)
        self.session.save()
        for _attempt in range(3):
            self.assertEqual(self.retry().status_code, 202)
            self.assertEqual(self.retry().status_code, 409)
            process_run(self.session.runs.latest("number").pk)
        response = self.retry()
        self.assertEqual(response.status_code, 429)
        self.assertEqual(
            response.data,
            {
                "error": {
                    "code": "retry_limit_exceeded",
                    "message": "Full-recording retry limit reached",
                }
            },
        )
        self.assertEqual(self.session.runs.count(), 3)
        self.client.force_authenticate(user=self.create_user())
        self.assertEqual(self.retry().status_code, 404)
        self.client.force_authenticate(user=None)
        self.assertEqual(self.retry().status_code, 403)

    def test_invalid_bodies_are_rejected(self):
        for body in (
            {"scope": "unknown"},
            {"scope": "transcription", "transcript": "Correction"},
            {"scope": "transcription", "unexpected": True},
            ["transcription"],
        ):
            with self.subTest(body=body):
                response = self.retry(body)
                self.assertEqual(response.status_code, 400, response.data)
                self.assertEqual(response.data["error"]["code"], "validation_error")
        self.assertFalse(self.session.runs.exists())
        self.assertEqual(self.retry({"scope": "transcription"}).status_code, 202)
        self.assertEqual(self.client.get(self.url(self.session)).status_code, 202)

    def test_retry_admission_rollback_preserves_previous_results(self):
        with (
            patch.object(OutboxEvent.objects, "create", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            retry_full_recording(self.session.pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        self.assertEqual(self.session.transcription_source, "automatic")
        self.assertEqual(self.session.transcript.text, "Old live transcript")
        self.assertEqual(self.session.outputs.first().result, {"old": "result"})
        self.assertEqual(self.session.runs.count(), 0)

    def test_expired_segment_claim_is_revoked_for_full_retry(self):
        self.session.status = "uploading"
        self.session.save()
        segment = self.session.audio_segments.first()
        self.session.audio_segments.update(status="pending")
        claimed = claim_segment(segment.pk)
        self.session.status = "failed"
        self.session.save()
        AudioSegment.objects.filter(pk=segment.pk).update(
            lease_expires_at=timezone.now() - timedelta(seconds=1)
        )
        self.assertEqual(self.retry().status_code, 202)
        self.assertFalse(finish_segment(claimed, status="done", text="stale"))
        self.assertIsNone(claim_segment(self.session.audio_segments.last().pk))
        self.assertEqual(
            dispatch_segments(lambda unused: self.fail("Must not dispatch segments")), 0
        )
        process_run(self.session.runs.get().pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")

    @override_plugin(
        STT_MODEL="sarvam/saaras:v4",
        PIPELINE_BACKEND="scribe.tests.test_full_recording.SegmentRetryPipeline",
    )
    def test_sarvam_full_retry_transcribes_each_stored_segment_again(self):
        SegmentRetryPipeline.calls = []
        # Sarvam takes each segment as it was recorded, so no WAV is needed.
        self.session.audio_segments.filter(seq=1).update(content_type="audio/webm")
        segments = list(self.session.audio_segments.all())
        with (
            patch("scribe.tasks.transcribe_segment.apply_async") as segment_job,
            patch("scribe.tasks.process_session_run.apply_async") as run_job,
            self.captureOnCommitCallbacks(execute=True),
        ):
            response = self.retry()
        self.assertEqual(response.status_code, 202, response.data)
        self.assertEqual(response.data["transcription_source"], "segment_retry")
        self.assertIsNone(response.data["transcript"])
        self.assertEqual(
            [segment["status"] for segment in response.data["segments"]],
            ["pending", "pending"],
        )
        run = self.session.runs.get()
        self.assertEqual(
            sorted(call.kwargs["args"][0] for call in segment_job.call_args_list),
            sorted(segment.pk for segment in segments),
        )
        run_job.assert_called_once_with(args=[run.pk], retry=False)
        self.assertEqual(
            run.previous_result["transcript"]["text"], "Old live transcript"
        )
        process_run(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, "pending")
        for segment in segments:
            process_segment(segment.pk)
        process_run(run.pk)
        self.assertEqual(
            SegmentRetryPipeline.calls,
            [((100, 200), False), ((300, 400), False)],
        )
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        self.assertEqual(self.session.transcript.text, "Samples 100 Samples 300")
        self.assertEqual(len(self.stored_files()), 2)
        self.assertEqual(
            list(self.session.outputs.values_list("attempt", flat=True)), [1, 1]
        )
