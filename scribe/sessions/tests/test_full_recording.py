import struct
import wave
from datetime import timedelta
from io import BytesIO
from tempfile import TemporaryDirectory
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from scribe.accounts.models import Account, ApiToken
from scribe.sessions.models import AudioSegment, FullRecording, OutboxEvent, Transcript
from scribe.sessions.pipeline import OutputResult, TranscriptResult
from scribe.sessions.processing import process_run
from scribe.sessions.services import (
    create_session,
    retry_full_recording,
    store_audio,
    store_part,
)
from scribe.sessions.streaming import claim_segment, dispatch_segments, finish_segment


def wav_bytes(samples, rate=16000):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buffer.getvalue()


def float_wav_bytes(samples):
    data = struct.pack(f"<{len(samples)}f", *samples)
    return (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 3, 1, 16000, 64000, 4, 32)
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )


class FullPipeline:
    def transcribe(self, audio, *, language):
        with wave.open(audio, "rb") as recording:
            if recording.readframes(recording.getnframes()) != struct.pack(
                "<4h", 100, 200, 300, 400
            ):
                raise AssertionError("Incorrect assembled PCM")
        return TranscriptResult("New full-recording transcript", "en")

    def structure(self, transcript, declaration):
        return OutputResult({"note": transcript})


@override_settings(
    SCRIBE_PIPELINE_BACKEND="scribe.sessions.tests.test_full_recording.FullPipeline"
)
class FullRecordingTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        override = override_settings(MEDIA_ROOT=directory.name)
        override.enable()
        self.addCleanup(override.disable)
        self.account = Account.objects.create(name="Synthetic retry clinic")
        token, secret = ApiToken.issue(self.account)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
        self.session = create_session(
            token,
            {
                "mode": "consultation",
                "outputs": [{"type": "transcript"}, {"type": "note"}],
            },
        )
        for seq, samples in [(1, [300, 400]), (0, [100, 200])]:
            store_part(
                self.session.pk,
                SimpleUploadedFile("part.wav", wav_bytes(samples), "audio/wav"),
                seq,
                segment=True,
            )
        self.session.audio_segments.update(status="done", text="Old live text")
        Transcript.objects.create(
            session=self.session, text="Old live transcript", language="en"
        )
        self.session.outputs.update(status="success", result={"old": "result"})
        self.session.status = "completed"
        self.session.save()
        self.url = f"/api/v1/scribe_sessions/{self.session.pk}"

    def retry(self, key="retry-one"):
        return self.client.post(
            f"{self.url}/retry",
            HTTP_IDEMPOTENCY_KEY=key,
        )

    def test_full_retry_archives_rebuilds_and_regenerates_all_outputs(self):
        response = self.retry()
        self.assertEqual(response.status_code, 202, response.data)
        self.assertIsNone(response.data["transcript"])
        self.assertEqual(response.data["transcription_source"], "full_recording")
        self.assertTrue(
            all(output["status"] == "pending" for output in response.data["outputs"])
        )
        process_run(self.session.runs.get().pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        self.assertEqual(self.session.transcript.text, "New full-recording transcript")
        self.assertEqual(
            self.session.outputs.get(output_type="note").result,
            {"note": "New full-recording transcript"},
        )
        self.assertEqual(
            list(self.session.outputs.values_list("attempt", flat=True)), [1, 1]
        )
        recording = FullRecording.objects.get(session=self.session)
        self.assertEqual(recording.byte_size, 52)
        self.assertEqual(self.session.audio_files.count(), 0)
        self.assertEqual(self.session.audio_segments.count(), 2)
        self.assertEqual(self.session.audio_segments.first().text, "Old live text")
        history = self.client.get(f"{self.url}/history").data["history"]
        self.assertEqual(
            history[0]["previous_result"]["transcript"]["text"], "Old live transcript"
        )
        self.assertEqual(
            history[0]["previous_result"]["outputs"][0]["result"], {"old": "result"}
        )
        self.assertEqual(self.retry().data, response.data)
        self.assertEqual(self.session.runs.count(), 1)
        self.assertEqual(self.retry("retry-two").status_code, 202)
        with (
            patch(
                "scribe.sessions.full_recording.wave.open",
                side_effect=AssertionError("Must use cache"),
            ),
            patch.object(
                FullPipeline,
                "transcribe",
                return_value=TranscriptResult("Second transcript", "en"),
            ),
        ):
            process_run(self.session.runs.latest("number").pk)
        self.assertEqual(FullRecording.objects.count(), 1)

    def test_failed_retry_preserves_history_and_recommit_uses_full_source(self):
        self.session.audio_segments.update(status="failed", text="")
        self.retry()
        with patch.object(
            FullPipeline, "transcribe", side_effect=RuntimeError("private detail")
        ):
            process_run(self.session.runs.get().pk)
        response = self.client.get(self.url)
        self.assertEqual(response.data["status"], "failed")
        self.assertIsNone(response.data["transcript"])
        self.assertNotIn("private detail", str(response.data))
        self.assertEqual(
            self.client.get(f"{self.url}/history").data["history"][0][
                "previous_result"
            ]["transcript"]["text"],
            "Old live transcript",
        )
        self.assertEqual(self.client.post(f"{self.url}/commit").status_code, 409)
        self.assertEqual(self.retry("retry-after-failure").status_code, 202)
        self.assertEqual(self.session.audio_segments.filter(status="failed").count(), 2)
        process_run(self.session.runs.latest("number").pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")

    def test_gaps_format_and_inflight_rejected_without_resetting_results(self):
        segment = self.session.audio_segments.get(seq=1)
        for values in (
            {"seq": 2},
            {"content_type": "audio/webm"},
            {
                "status": "transcribing",
                "lease_expires_at": timezone.now() + timedelta(minutes=5),
            },
        ):
            with self.subTest(values=values):
                AudioSegment.objects.filter(pk=segment.pk).update(**values)
                self.assertIn(self.retry().status_code, [409, 422])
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
                response = self.retry(key=f"retry-{len(data)}")
                self.assertEqual(response.status_code, 202)
                with patch.object(FullPipeline, "transcribe") as transcribe:
                    process_run(self.session.runs.latest("number").pk)
                transcribe.assert_not_called()
                self.assertEqual(
                    self.session.runs.latest("number").error_code,
                    "recording_assembly_failed",
                )
                self.assertFalse(FullRecording.objects.exists())

    def test_assembly_size_limit(self):
        self.retry()
        with (
            patch("scribe.sessions.full_recording.MAX_RECORDING_BYTES", 48),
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
                self.assertEqual(
                    self.retry(key=f"invalid-float-{index}").status_code, 202
                )
                with patch.object(FullPipeline, "transcribe") as transcribe:
                    process_run(self.session.runs.latest("number").pk)
                transcribe.assert_not_called()
                self.assertEqual(
                    self.session.runs.latest("number").error_code,
                    "recording_assembly_failed",
                )
                self.assertFalse(FullRecording.objects.exists())

    def test_retry_limit_expiry_and_auth(self):
        self.session.expires_at = timezone.now() - timedelta(days=1)
        self.session.save()
        for attempt in range(3):
            self.assertEqual(self.retry(str(attempt)).status_code, 202)
            self.assertEqual(self.retry(f"concurrent-{attempt}").status_code, 409)
            process_run(self.session.runs.latest("number").pk)
        self.assertEqual(self.retry("fourth").status_code, 429)
        self.assertEqual(self.session.runs.count(), 3)
        foreign = Account.objects.create(name="Foreign clinic")
        unused_token, secret = ApiToken.issue(foreign)
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {secret}")
        self.assertEqual(self.retry().status_code, 404)
        self.assertEqual(self.client.get(f"{self.url}/history").status_code, 404)
        self.client.credentials()
        self.assertEqual(self.retry().status_code, 401)

    def test_invalid_body_and_scope_token(self):
        self.assertEqual(
            self.client.post(
                f"{self.url}/retry", {"scope": "transcription"}, format="json"
            ).status_code,
            422,
        )
        response = self.client.post(f"{self.url}/tokens")
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {response.data['token']}")
        self.assertEqual(self.retry().status_code, 202)
        self.assertEqual(self.client.get(f"{self.url}/history").status_code, 200)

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

    def test_retry_whole_file_and_byte_chunks(self):
        self.session.audio_segments.all().delete()
        for chunks in (False, True):
            with self.subTest(chunks=chunks):
                self.session.status = "uploading"
                self.session.save()
                audio = wav_bytes([100, 200, 300, 400])
                if chunks:
                    self.session.audio_files.all().delete()
                    store_part(
                        self.session.pk,
                        SimpleUploadedFile("whole.wav", audio[:30], "audio/wav"),
                        0,
                    )
                    store_part(
                        self.session.pk,
                        SimpleUploadedFile("whole.wav", audio[30:], "audio/wav"),
                        1,
                    )
                else:
                    store_audio(
                        self.session.pk,
                        SimpleUploadedFile("whole.wav", audio, "audio/wav"),
                    )
                self.session.status = "completed"
                self.session.save()
                self.assertEqual(self.retry(str(chunks)).status_code, 202)
                process_run(self.session.runs.latest("number").pk)
                self.session.refresh_from_db()
                self.assertEqual(self.session.status, "completed")
                self.assertEqual(
                    self.session.transcript.text, "New full-recording transcript"
                )
