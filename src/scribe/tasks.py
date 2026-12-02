"""Celery tasks, and the relays Celery Beat runs to pick up missed work.

Imported from CareScribeConfig.ready(), so the periodic tasks register in
every Care process, Beat included.
"""

from celery import current_app, shared_task
from django.db import transaction

from scribe.processing import dispatch_outbox, process_run
from scribe.streaming import dispatch_segments, process_segment


def schedule_run(run_id):
    transaction.on_commit(
        lambda: dispatch_outbox(
            lambda queued_id: process_session_run.apply_async(
                args=[queued_id], retry=False
            ),
            run_id=run_id,
        ),
        robust=True,
    )


def schedule_segment(segment_id):
    transaction.on_commit(
        lambda: dispatch_segments(
            lambda queued_id: transcribe_segment.apply_async(
                args=[queued_id], retry=False
            ),
            segment_id=segment_id,
        ),
        robust=True,
    )


@shared_task(acks_late=True, reject_on_worker_lost=True, ignore_result=True)
def process_session_run(run_id):
    process_run(run_id)


@shared_task(ignore_result=True)
def relay_outbox():
    return dispatch_outbox(
        lambda run_id: process_session_run.apply_async(args=[run_id], retry=False)
    )


@shared_task(acks_late=True, reject_on_worker_lost=True, ignore_result=True)
def transcribe_segment(segment_id):
    process_segment(segment_id)


@shared_task(ignore_result=True)
def relay_segments():
    return dispatch_segments(
        lambda segment_id: transcribe_segment.apply_async(
            args=[segment_id], retry=False
        )
    )


@current_app.on_after_finalize.connect
def setup_periodic_tasks(sender, **kwargs):
    sender.add_periodic_task(2.0, relay_segments.s(), name="scribe: relay segments")
    sender.add_periodic_task(5.0, relay_outbox.s(), name="scribe: relay outbox")
