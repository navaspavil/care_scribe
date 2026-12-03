from unittest.mock import patch

from celery import Celery
from celery.schedules import crontab
from django.utils import timezone

from scribe.models import AudioSegment, OutboxEvent
from scribe.tasks import relay_outbox, relay_segments, setup_periodic_tasks
from scribe.tests.base import ScribeAPITestCase, override_plugin


class QueueTests(ScribeAPITestCase):
    plugin = {"PIPELINE_BACKEND": "scribe.tests.test_streaming.StreamingPipeline"}

    def setUp(self):
        super().setUp()
        self.session = self.api_session()

    def record_and_commit(self):
        """Uploads one segment and commits; returns the publish calls."""
        with (
            patch("scribe.tasks.transcribe_segment.apply_async") as segment_job,
            patch("scribe.tasks.process_session_run.apply_async") as run_job,
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.upload(self.session, 0)
            self.client.post(self.url(self.session, "commit/"))
        return segment_job, run_job

    def relay_now(self):
        """Runs both relays with every waiting row due; returns the publish calls."""
        AudioSegment.objects.update(available_at=timezone.now())
        OutboxEvent.objects.update(available_at=timezone.now())
        with (
            patch("scribe.tasks.transcribe_segment.apply_async") as segment_job,
            patch("scribe.tasks.process_session_run.apply_async") as run_job,
        ):
            relay_segments()
            relay_outbox()
        return segment_job, run_job

    def beat_options(self):
        # Not current: the shared tasks other tests patch must stay Care's app's.
        app = Celery("scribe-test", broker="memory://", set_as_current=False)
        setup_periodic_tasks(app)
        schedule = app.conf.beat_schedule
        self.assertEqual(
            schedule["scribe: delete expired audio"]["schedule"],
            crontab(minute=0, hour=0),
        )
        return {name: entry["options"] for name, entry in schedule.items()}

    def test_without_a_queue_tasks_go_to_the_default_queue(self):
        for segment_job, run_job in (self.record_and_commit(), self.relay_now()):
            segment_job.assert_called_once_with(
                args=[self.session.audio_segments.get().pk], retry=False
            )
            run_job.assert_called_once_with(
                args=[self.session.runs.get().pk], retry=False
            )
        self.assertEqual(
            self.beat_options(),
            {
                "scribe: relay segments": {},
                "scribe: relay outbox": {},
                "scribe: delete expired audio": {},
            },
        )

    @override_plugin(CELERY_QUEUE="scribe")
    def test_a_set_queue_takes_every_task(self):
        for segment_job, run_job in (self.record_and_commit(), self.relay_now()):
            segment_job.assert_called_once_with(
                args=[self.session.audio_segments.get().pk],
                retry=False,
                queue="scribe",
            )
            run_job.assert_called_once_with(
                args=[self.session.runs.get().pk], retry=False, queue="scribe"
            )
        self.assertEqual(
            self.beat_options(),
            {
                "scribe: relay segments": {"queue": "scribe"},
                "scribe: relay outbox": {"queue": "scribe"},
                "scribe: delete expired audio": {"queue": "scribe"},
            },
        )
