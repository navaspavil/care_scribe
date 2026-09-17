from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import close_old_connections, connections
from django.test import TransactionTestCase, override_settings
from rest_framework.test import APIClient

from scribe.accounts.models import Account, ApiToken
from scribe.sessions.api.errors import SessionError
from scribe.sessions.models import OutboxEvent, ProcessingRun, Session
from scribe.sessions.services import (
    commit_session,
    create_session,
    retry_full_recording,
    store_audio,
    store_part,
)


class ConcurrencyTests(TransactionTestCase):
    def setUp(self):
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

    def test_in_progress_idempotency_returns_conflict(self):
        entered = Event()
        release = Event()

        def delayed_create(*args, **kwargs):
            entered.set()
            if not release.wait(timeout=10):
                raise AssertionError("Concurrent request did not finish")
            return create_session(*args, **kwargs)

        def request():
            close_old_connections()
            try:
                client = APIClient()
                client.credentials(HTTP_AUTHORIZATION=f"Bearer {self.secret}")
                return client.post(
                    "/api/v2/scribe_sessions",
                    {"outputs": [{"type": "transcript"}]},
                    format="json",
                    HTTP_IDEMPOTENCY_KEY="concurrent",
                )
            finally:
                connections.close_all()

        with (
            patch(
                "scribe.sessions.api.views.create_session", side_effect=delayed_create
            ),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            pending = pool.submit(request)
            try:
                self.assertTrue(entered.wait(timeout=10))
                conflict = request()
                self.assertEqual(conflict.status_code, 409)
                self.assertEqual(
                    conflict.data["error"]["code"], "idempotency_in_progress"
                )
            finally:
                release.set()
            self.assertEqual(pending.result(timeout=10).status_code, 201)
        self.assertEqual(Session.objects.count(), 2)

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
