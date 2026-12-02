from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import close_old_connections, connections
from django.test import TransactionTestCase, override_settings

from scribe.accounts.models import Account, ApiToken
from scribe.sessions.api.errors import SessionError
from scribe.sessions.models import OutboxEvent, ProcessingRun, Transcript
from scribe.sessions.processing import process_run
from scribe.sessions.services import (
    commit_session,
    create_session,
    retry_full_recording,
    retry_structuring,
    store_audio,
    store_part,
)
from scribe.sessions.streaming import claim_segment, finish_segment


class ConcurrencyTests(TransactionTestCase):
    def setUp(self):
        run_publisher = patch("scribe.sessions.tasks.process_session_run.apply_async")
        self.run_publisher = run_publisher.start()
        self.addCleanup(run_publisher.stop)
        segment_publisher = patch(
            "scribe.sessions.tasks.transcribe_segment.apply_async"
        )
        segment_publisher.start()
        self.addCleanup(segment_publisher.stop)
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        settings = override_settings(MEDIA_ROOT=self.directory.name)
        settings.enable()
        self.addCleanup(settings.disable)
        account = Account.objects.create(name="Concurrency clinic")
        self.token, self.secret = ApiToken.issue(account)
        self.session = create_session(
            self.token, {"mode": "consultation", "outputs": [{"type": "transcript"}]}
        )

    def test_concurrent_commits_create_one_run(self):
        store_audio(
            self.session.pk, SimpleUploadedFile("audio.wav", b"synthetic", "audio/wav")
        )
        barrier = Barrier(2)

        def commit():
            close_old_connections()
            try:
                barrier.wait(timeout=10)
                try:
                    commit_session(self.session.pk)
                    return 202
                except SessionError as error:
                    return error.status_code
            finally:
                connections.close_all()

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda unused: commit(), range(2)))
        self.assertEqual(sorted(results), [202, 409])
        self.assertEqual(ProcessingRun.objects.count(), 1)
        self.assertEqual(OutboxEvent.objects.count(), 1)

    def test_concurrent_final_segments_wake_one_run(self):
        segments = [
            store_part(
                self.session.pk,
                SimpleUploadedFile("audio.wav", b"synthetic", "audio/wav"),
                seq,
                segment=True,
            )
            for seq in range(2)
        ]
        commit_session(self.session.pk)
        run = self.session.runs.get()
        process_run(run.pk)
        claimed = [claim_segment(segment.pk) for segment in segments]
        self.run_publisher.reset_mock()
        barrier = Barrier(2)

        def finish(segment):
            close_old_connections()
            try:
                barrier.wait(timeout=10)
                return finish_segment(segment, status="done", text="synthetic")
            finally:
                connections.close_all()

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(finish, claimed)), [True, True])
        self.run_publisher.assert_called_once_with(args=[run.pk], retry=False)
        process_run(run.pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")

    def test_concurrent_full_retries_archive_once(self):
        store_audio(
            self.session.pk,
            SimpleUploadedFile("whole.wav", b"stored bytes", "audio/wav"),
        )
        self.session.status = "completed"
        self.session.save()
        barrier = Barrier(2)

        def retry():
            close_old_connections()
            try:
                barrier.wait(timeout=10)
                try:
                    retry_full_recording(self.session.pk)
                    return 202
                except SessionError as error:
                    return error.status_code
            finally:
                connections.close_all()

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda unused: retry(), range(2)))
        self.assertEqual(sorted(results), [202, 409])
        self.assertEqual(
            self.session.runs.filter(previous_result__isnull=False).count(), 1
        )
        self.assertEqual(self.session.outputs.get().attempt, 1)

    def test_concurrent_transcript_edits_archive_and_queue_once(self):
        Transcript.objects.create(session=self.session, text="Original", language="en")
        self.session.status = "completed"
        self.session.save()
        barrier = Barrier(2)

        def retry(text):
            close_old_connections()
            try:
                barrier.wait(timeout=10)
                try:
                    retry_structuring(self.session.pk, transcript=text)
                    return 202
                except SessionError as error:
                    return error.status_code
            finally:
                connections.close_all()

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(retry, ["First correction", "Second correction"]))
        self.assertEqual(sorted(results), [202, 409])
        run = self.session.runs.get()
        self.assertEqual(run.previous_result["transcript"]["text"], "Original")
        self.assertEqual(OutboxEvent.objects.filter(run=run).count(), 1)
        self.assertEqual(self.session.outputs.get().attempt, 1)
        self.assertIn(
            Transcript.objects.get(session=self.session).text,
            ["First correction", "Second correction"],
        )

    def test_concurrent_uploads_enforce_combined_limit(self):
        barrier = Barrier(2)

        def upload():
            close_old_connections()
            try:
                barrier.wait(timeout=10)
                try:
                    store_audio(
                        self.session.pk,
                        SimpleUploadedFile("audio.wav", b"123", "audio/wav"),
                    )
                    return 200
                except SessionError as error:
                    return error.status_code
            finally:
                connections.close_all()

        with (
            patch("scribe.sessions.services.MAX_AUDIO_BYTES", 4),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            results = list(pool.map(lambda unused: upload(), range(2)))
        self.assertEqual(sorted(results), [200, 422])
        self.assertEqual(self.session.audio_files.count(), 1)

    def test_concurrent_segment_uploads_enforce_stream_budget(self):
        barrier = Barrier(2)

        def upload(seq):
            close_old_connections()
            try:
                barrier.wait(timeout=10)
                try:
                    store_part(
                        self.session.pk,
                        SimpleUploadedFile("audio.wav", b"123", "audio/wav"),
                        seq,
                        segment=True,
                    )
                    return 200
                except SessionError as error:
                    return error.status_code
            finally:
                connections.close_all()

        with (
            patch("scribe.sessions.services.MAX_AUDIO_BYTES", 4),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            results = list(pool.map(upload, [0, 1]))
        self.assertEqual(sorted(results), [200, 422])
        self.assertEqual(self.session.audio_segments.count(), 1)

    def test_duplicate_chunk_sequence_has_one_consistent_record(self):
        barrier = Barrier(2)

        def upload(data):
            close_old_connections()
            try:
                barrier.wait(timeout=10)
                return store_part(
                    self.session.pk,
                    SimpleUploadedFile("audio.wav", data, "audio/wav"),
                    0,
                ).pk
            finally:
                connections.close_all()

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(upload, [b"first", b"second"]))
        self.assertEqual(results[0], results[1])
        part = self.session.audio_chunks.get()
        with part.data.open("rb") as stored:
            data = stored.read()
        self.assertIn(data, [b"first", b"second"])
        self.assertEqual(part.byte_size, len(data))

    def test_part_upload_and_commit_share_session_lock(self):
        store_part(
            self.session.pk, SimpleUploadedFile("audio.wav", b"first", "audio/wav"), 0
        )
        barrier = Barrier(2)

        def operation(commit):
            close_old_connections()
            try:
                barrier.wait(timeout=10)
                try:
                    if commit:
                        commit_session(self.session.pk)
                        return 202
                    store_part(
                        self.session.pk,
                        SimpleUploadedFile("audio.wav", b"second", "audio/wav"),
                        1,
                    )
                    return 200
                except SessionError as error:
                    return error.status_code
            finally:
                connections.close_all()

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(operation, [True, False]))
        self.assertEqual(results[0], 202)
        self.assertIn(results[1], [200, 409])
        self.assertEqual(
            self.session.audio_chunks.count(), 2 if results[1] == 200 else 1
        )
        self.assertEqual(self.session.runs.count(), 1)
