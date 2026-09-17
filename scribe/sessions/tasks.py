from celery import shared_task

from scribe.sessions.processing import dispatch_outbox, process_run
from scribe.sessions.streaming import dispatch_segments, process_segment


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
