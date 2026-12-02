from tempfile import TemporaryDirectory

from django.conf import settings
from django.core.files.base import ContentFile
from django.test import SimpleTestCase, override_settings

from scribe.core.storage import PrivateFileSystemStorage


class FoundationTests(SimpleTestCase):
    def test_health(self):
        response = self.client.get("/up")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_health_rejects_post(self):
        self.assertEqual(self.client.post("/up").status_code, 405)

    @override_settings(CORS_ALLOWED_ORIGINS=["http://care.example"])
    def test_api_health_is_readable_cross_origin(self):
        response = self.client.get(
            "/api/v1/healthz", headers={"Origin": "http://care.example"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"ok": True})
        self.assertEqual(
            response.headers["Access-Control-Allow-Origin"], "http://care.example"
        )
        self.assertEqual(self.client.post("/api/v1/healthz").status_code, 405)

    def test_local_storage_preserves_bytes_without_public_urls(self):
        with TemporaryDirectory() as directory:
            storage = PrivateFileSystemStorage(location=directory)
            audio_bytes = b"foundation-storage-fixture"
            name = storage.save("audio/sample.wav", ContentFile(audio_bytes))
            with storage.open(name, "rb") as stored:
                self.assertEqual(stored.read(), audio_bytes)
            with self.assertRaises(NotImplementedError):
                storage.url(name)
            storage.delete(name)
            self.assertFalse(storage.exists(name))

    def test_audio_has_no_public_route(self):
        self.assertEqual(self.client.get("/media/audio/sample.wav").status_code, 404)

    def test_postgres_is_authoritative_database(self):
        self.assertEqual(
            settings.DATABASES["default"]["ENGINE"], "django.db.backends.postgresql"
        )
