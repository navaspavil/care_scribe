import os
from unittest.mock import patch

from care.users.api.viewsets.plug_config import PlugConfigViewset
from care.users.models import PlugConfig
from django.apps import apps
from django.core.cache import cache
from django.db.models.signals import post_migrate

from scribe.languages import configured_languages, sync_frontend_languages
from scribe.models import Session
from scribe.settings import plugin_settings
from scribe.tests.base import ROOT, ScribeAPITestCase, override_plugin

FILLY_META = {
    "url": "https://filly.example/assets/remoteEntry.js",
    "name": "care_filly_fe",
    "config": {"FILLY_LANGUAGES": "ml", "ENABLE_FILLY_MASCOT": "true"},
}


class LanguageSettingTests(ScribeAPITestCase):
    def create(self, *codes):
        return self.client.post(
            f"{ROOT}/",
            {
                "facility_id": str(self.facility.external_id),
                "fields": [{"key": "symptom", "type": "string"}],
                "language": list(codes),
            },
            format="json",
        )

    def test_codes_keep_their_order_without_blanks_or_duplicates(self):
        self.assertEqual(configured_languages(), [])
        with override_plugin(LANGUAGES=" ml, ta,,ml ,en "):
            self.assertEqual(configured_languages(), ["ml", "ta", "en"])
        with override_plugin(LANGUAGES=["hi", "en", "hi"]):
            self.assertEqual(configured_languages(), ["hi", "en"])

    def test_codes_are_read_from_the_environment(self):
        with patch.dict(os.environ, {"CARE_SCRIBE_LANGUAGES": "ml,en"}):
            plugin_settings.reload()
            self.assertEqual(configured_languages(), ["ml", "en"])
        plugin_settings.reload()

    def test_sessions_accept_only_enabled_languages_and_auto_detect(self):
        with override_plugin(LANGUAGES="ml,en"):
            refused = self.create("ta")
            self.assertEqual(refused.status_code, 400)
            self.assertIn("ta", refused.data["error"]["message"])
            self.assertFalse(Session.objects.exists())
            self.assertEqual(self.create("ml").status_code, 201)
            self.assertEqual(Session.objects.get().language, "ml")
            auto = self.create("auto")
            self.assertEqual(auto.status_code, 201)
            # Auto-detect is no language: the segments' detected one is used.
            self.assertIsNone(auto.data["language"])
            self.assertIsNone(Session.objects.get(external_id=auto.data["id"]).language)

    def test_without_a_list_any_language_is_accepted(self):
        self.assertEqual(self.create("ta").status_code, 201)


class FrontendSyncTests(ScribeAPITestCase):
    def setUp(self):
        super().setUp()
        cache.set(PlugConfigViewset.cache_key, [{"slug": "stale"}])
        self.addCleanup(cache.delete, PlugConfigViewset.cache_key)

    def filly(self, slug="care_filly_fe", meta=None):
        return PlugConfig.objects.create(slug=slug, meta=meta or FILLY_META)

    @override_plugin(LANGUAGES="ml,ta,hi,en")
    def test_languages_reach_fillys_plug_config(self):
        filly = self.filly()
        other = PlugConfig.objects.create(
            slug="care_other_fe",
            meta={"name": "other", "config": {"FILLY_LANGUAGES": "xx"}},
        )
        self.assertEqual(sync_frontend_languages(), 1)
        filly.refresh_from_db()
        self.assertEqual(
            filly.meta,
            {
                **FILLY_META,
                "config": {
                    "FILLY_LANGUAGES": "ml,ta,hi,en",
                    "ENABLE_FILLY_MASCOT": "true",
                },
            },
        )
        other.refresh_from_db()
        self.assertEqual(other.meta["config"]["FILLY_LANGUAGES"], "xx")
        # Care's cached list is cleared, so care_fe reads the new value.
        self.assertIsNone(cache.get(PlugConfigViewset.cache_key))
        configs = self.client.get("/api/v1/plug_config/").data["configs"]
        served = next(c for c in configs if c["slug"] == "care_filly_fe")
        self.assertEqual(served["meta"]["config"]["FILLY_LANGUAGES"], "ml,ta,hi,en")

    @override_plugin(LANGUAGES="ml,en")
    def test_filly_is_also_found_by_its_registered_name(self):
        filly = self.filly(slug="filly", meta={"name": "care-filly-fe", "url": "u"})
        self.assertEqual(sync_frontend_languages(), 1)
        filly.refresh_from_db()
        self.assertEqual(
            filly.meta,
            {
                "name": "care-filly-fe",
                "url": "u",
                "config": {"FILLY_LANGUAGES": "ml,en"},
            },
        )

    def test_without_a_list_fillys_own_setting_is_kept(self):
        filly = self.filly()
        self.assertEqual(sync_frontend_languages(), 0)
        filly.refresh_from_db()
        self.assertEqual(filly.meta, FILLY_META)
        self.assertIsNotNone(cache.get(PlugConfigViewset.cache_key))

    @override_plugin(LANGUAGES="ml")
    def test_an_unchanged_value_is_not_rewritten(self):
        self.filly()
        self.assertEqual(sync_frontend_languages(), 0)
        self.assertIsNotNone(cache.get(PlugConfigViewset.cache_key))

    @override_plugin(LANGUAGES="ml,en")
    def test_no_plug_config_is_created(self):
        self.assertEqual(sync_frontend_languages(), 0)
        self.assertFalse(PlugConfig.objects.exists())

    @override_plugin(LANGUAGES="ml,en")
    def test_migrate_runs_the_sync_for_this_app_only(self):
        filly = self.filly()
        signal = {
            "verbosity": 0,
            "interactive": False,
            "using": "default",
            "apps": apps,
            "plan": [],
        }
        users = apps.get_app_config("users")
        post_migrate.send(sender=users, app_config=users, **signal)
        filly.refresh_from_db()
        self.assertEqual(filly.meta["config"]["FILLY_LANGUAGES"], "ml")
        scribe = apps.get_app_config("scribe")
        post_migrate.send(sender=scribe, app_config=scribe, **signal)
        filly.refresh_from_db()
        self.assertEqual(filly.meta["config"]["FILLY_LANGUAGES"], "ml,en")
