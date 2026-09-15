import hashlib

from celery import shared_task
from django.core.files.storage import default_storage
from django.db import connection


@shared_task
def infrastructure_probe(object_name):
    if not object_name.startswith("healthchecks/"):
        raise ValueError("Only infrastructure probe objects are allowed")
    with connection.cursor() as cursor:
        cursor.execute("SELECT 1")
        database_ok = cursor.fetchone()[0] == 1
    with default_storage.open(object_name, "rb") as stored:
        digest = hashlib.sha256(stored.read()).hexdigest()
    return {"database_ok": database_ok, "sha256": digest}
