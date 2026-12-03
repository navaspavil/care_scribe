"""Celery tasks, and the relays Celery Beat runs to pick up missed work.

Imported from CareScribeConfig.ready(), so the periodic tasks register in
every Care process, Beat included.

Every task goes to CELERY_QUEUE when it is set, so a worker of its own can
run Scribe; otherwise to Celery's default queue, which Care's worker reads.
"""

from celery import current_app, shared_task
from celery.schedules import crontab
from django.db import transaction

from scribe import retention
from scribe.processing import dispatch_outbox, process_run
from scribe.settings import plugin_settings
from scribe.streaming import dispatch_segments, process_segment


def queue_options():
    queue = plugin_settings.CELERY_QUEUE
    return {"queue": queue} if queue else {}


def publish_run(run_id):
    process_session_run.apply_async(args=[run_id], retry=False, **queue_options())


def publish_segment(segment_id):
    transcribe_segment.apply_async(args=[segment_id], retry=False, **queue_options())


def schedule_run(run_id):
    transaction.on_commit(
        lambda: dispatch_outbox(publish_run, run_id=run_id), robust=True
    )


def schedule_segment(segment_id):
    transaction.on_commit(
        lambda: dispatch_segments(publish_segment, segment_id=segment_id),
        robust=True,
    )


@shared_task(acks_late=True, reject_on_worker_lost=True, ignore_result=True)
def process_session_run(run_id):
    process_run(run_id)


@shared_task(ignore_result=True)
def relay_outbox():
    return dispatch_outbox(publish_run)


@shared_task(acks_late=True, reject_on_worker_lost=True, ignore_result=True)
def transcribe_segment(segment_id):
    process_segment(segment_id)


@shared_task(ignore_result=True)
def relay_segments():
    return dispatch_segments(publish_segment)


@shared_task(ignore_result=True)
def delete_expired_audio():
    return retention.delete_expired_audio()


@current_app.on_after_finalize.connect
def setup_periodic_tasks(sender, **kwargs):
    options = queue_options()
    sender.add_periodic_task(
        2.0, relay_segments.s(), name="scribe: relay segments", **options
    )
    sender.add_periodic_task(
        5.0, relay_outbox.s(), name="scribe: relay outbox", **options
    )
    # Midnight in Care's Celery timezone; does nothing while
    # AUDIO_RETENTION_DAYS is 0.
    sender.add_periodic_task(
        crontab(minute=0, hour=0),
        delete_expired_audio.s(),
        name="scribe: delete expired audio",
        **options,
    )
