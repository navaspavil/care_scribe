import hashlib
import uuid

from django.conf import settings
from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management.base import BaseCommand, CommandError
from django.db import connection

from scribe.accounts.models import Account, ApiToken
from scribe.core.tasks import infrastructure_probe
from scribe.sessions.processing import dispatch_outbox
from scribe.sessions.services import commit_session, create_session, store_audio
from scribe.sessions.tasks import process_session_run


class Command(BaseCommand):
    help = "Verify database, broker, real worker, and shared private storage."

    def handle(self, *args, **options):
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            if cursor.fetchone()[0] != 1:
                raise CommandError("Database probe failed")
        payload = uuid.uuid4().bytes
        object_name = default_storage.save(
            f"healthchecks/{uuid.uuid4().hex}", ContentFile(payload)
        )
        try:
            result = infrastructure_probe.delay(object_name).get(timeout=30)
            expected = {
                "database_ok": True,
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            if result != expected:
                raise CommandError("Worker database/storage probe failed")
        finally:
            default_storage.delete(object_name)
        self.stdout.write(
            self.style.SUCCESS("Database, broker, worker, and shared storage: OK")
        )
        if (
            settings.SCRIBE_PIPELINE_BACKEND
            == "scribe.sessions.pipeline.UnconfiguredPipeline"
        ):
            self.check_session_pipeline()

    def check_session_pipeline(self):
        account = Account.objects.create(name="Synthetic infrastructure probe")
        session = None
        try:
            token, unused_secret = ApiToken.issue(account)
            session = create_session(
                token, {"mode": "consultation", "outputs": [{"type": "transcript"}]}
            )
            store_audio(
                session.pk,
                SimpleUploadedFile("probe.wav", b"synthetic-probe", "audio/wav"),
            )
            commit_session(session.pk)
            run = session.runs.get()
            results = []

            def publish(run_id):
                results.append(
                    process_session_run.apply_async(
                        args=[run_id], ignore_result=False, retry=False
                    )
                )

            dispatch_outbox(publish)
            for result in results:
                result.get(timeout=30)
            process_session_run.apply_async(
                args=[run.pk], ignore_result=False, retry=False
            ).get(timeout=30)
            run.refresh_from_db()
            session.refresh_from_db()
            if (
                run.status != "finished"
                or run.error_code != "pipeline_not_configured"
                or session.status != "failed"
            ):
                raise CommandError("Expected an explicit unconfigured-pipeline result")
            self.stdout.write(
                self.style.SUCCESS(
                    "Durable session processing through real worker: OK (provider intentionally unavailable)"
                )
            )
        finally:
            if session is not None:
                for attachment in session.audio_files.all():
                    attachment.data.delete(save=False)
                session.delete()
            account.delete()
