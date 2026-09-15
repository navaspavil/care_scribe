import hashlib
import uuid

from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.core.management.base import BaseCommand, CommandError
from django.db import connection

from scribe.core.tasks import infrastructure_probe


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
