from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

from django.db import close_old_connections, connections
from django.test import TransactionTestCase

from scribe.errors import ScribeError
from scribe.models import OutboxEvent, ProcessingRun, Transcript
from scribe.processing import process_run
from scribe.services import (
    commit_session,
    retry_full_recording,
    retry_structuring,
)
from scribe.streaming import claim_segment, finish_segment
from scribe.tests.base import ScribeTestMixin, wav_bytes


def together(operation, arguments):
    """Runs operation(argument) for each argument at the same moment, in threads."""
    barrier = Barrier(len(arguments))

    def run(argument):
        close_old_connections()
        try:
            barrier.wait(timeout=10)
            try:
                return operation(argument)
            except ScribeError as error:
                return error.status_code
        finally:
            connections.close_all()

    with ThreadPoolExecutor(max_workers=len(arguments)) as pool:
        return list(pool.map(run, arguments))


class ConcurrencyTests(ScribeTestMixin, TransactionTestCase):
    def setUp(self):
        super().setUp()
        run_publisher = patch("scribe.tasks.process_session_run.apply_async")
        self.run_publisher = run_publisher.start()
        self.addCleanup(run_publisher.stop)
        segment_publisher = patch("scribe.tasks.transcribe_segment.apply_async")
        segment_publisher.start()
        self.addCleanup(segment_publisher.stop)
        # English speech needs no translation, so no model is called.
        self.session = self.new_session(language="en")

    def test_concurrent_commits_create_one_run(self):
        self.store(self.session, 0)

        def commit(_unused):
            commit_session(self.session.pk)
            return 202

        self.assertEqual(sorted(together(commit, [0, 1])), [202, 409])
        self.assertEqual(ProcessingRun.objects.count(), 1)
        self.assertEqual(OutboxEvent.objects.count(), 1)

    def test_concurrent_final_segments_wake_one_run(self):
        segments = [self.store(self.session, seq) for seq in range(2)]
        commit_session(self.session.pk)
        run = self.session.runs.get()
        process_run(run.pk)
        claimed = [claim_segment(segment.pk) for segment in segments]
        self.run_publisher.reset_mock()

        def finish(segment):
            return finish_segment(
                segment, status="done", text="synthetic", translated=True
            )

        self.assertEqual(together(finish, claimed), [True, True])
        self.run_publisher.assert_called_once_with(args=[run.pk], retry=False)
        process_run(run.pk)
        self.session.refresh_from_db()
        self.assertEqual(self.session.status, "completed")
        self.assertEqual(self.session.transcript.text, "synthetic synthetic")

    def test_concurrent_full_retries_archive_once(self):
        self.store(self.session, 0, wav_bytes())
        self.session.status = "completed"
        self.session.save()

        def retry(_unused):
            retry_full_recording(self.session.pk)
            return 202

        self.assertEqual(sorted(together(retry, [0, 1])), [202, 409])
        self.assertEqual(
            self.session.runs.filter(previous_result__isnull=False).count(), 1
        )
        self.assertEqual(self.session.outputs.get().attempt, 1)

    def test_concurrent_transcript_edits_archive_and_queue_once(self):
        Transcript.objects.create(session=self.session, text="Original", language="en")
        self.session.status = "completed"
        self.session.save()

        def retry(text):
            retry_structuring(self.session.pk, transcript=text)
            return 202

        results = together(retry, ["First correction", "Second correction"])
        self.assertEqual(sorted(results), [202, 409])
        run = self.session.runs.get()
        self.assertEqual(run.previous_result["transcript"]["text"], "Original")
        self.assertEqual(OutboxEvent.objects.filter(run=run).count(), 1)
        self.assertEqual(self.session.outputs.get().attempt, 1)
        self.assertIn(
            Transcript.objects.get(session=self.session).text,
            ["First correction", "Second correction"],
        )

    def test_concurrent_segment_uploads_enforce_stream_budget(self):
        def upload(seq):
            self.store(self.session, seq, b"123")
            return 200

        with patch("scribe.services.MAX_AUDIO_BYTES", 4):
            results = together(upload, [0, 1])
        self.assertEqual(sorted(results), [200, 400])
        self.assertEqual(self.session.audio_segments.count(), 1)

    def test_duplicate_segment_sequence_has_one_consistent_record(self):
        results = together(
            lambda data: self.store(self.session, 0, data).pk, [b"first", b"second"]
        )
        self.assertEqual(results[0], results[1])
        segment = self.session.audio_segments.get()
        with segment.data.open("rb") as stored:
            data = stored.read()
        self.assertIn(data, [b"first", b"second"])
        self.assertEqual(segment.byte_size, len(data))
        # The replaced blob is removed once the replacement commits.
        self.assertEqual(segment.data.storage.listdir("")[1], [segment.data.name])

    def test_segment_upload_and_commit_share_session_lock(self):
        self.store(self.session, 0, b"first")

        def operation(commit):
            if commit:
                commit_session(self.session.pk)
                return 202
            self.store(self.session, 1, b"second")
            return 200

        results = together(operation, [True, False])
        self.assertEqual(results[0], 202)
        self.assertIn(results[1], [200, 409])
        self.assertEqual(
            self.session.audio_segments.count(), 2 if results[1] == 200 else 1
        )
        self.assertEqual(self.session.runs.count(), 1)
