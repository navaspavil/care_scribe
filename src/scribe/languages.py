"""The spoken languages users may pick, set by CARE_SCRIBE_LANGUAGES.

The Filly frontend builds its language picker from FILLY_LANGUAGES in its
plug config, which care_fe loads from Care's PlugConfig rows. After each
`migrate` (Care runs it whenever Celery or Beat starts), Scribe writes its
setting there, so the frontend needs no change and no rebuild. When the
setting is empty, Scribe leaves the row alone and Filly falls back to its own
configuration (the plug config's value, then its REACT_FILLY_LANGUAGES build
setting).
"""

import logging

from django.core.cache import cache

from scribe.settings import plugin_settings

logger = logging.getLogger(__name__)

# Always accepted: the frontend offers it in every configuration.
AUTO_DETECT = "auto"
# The slugs or names Filly reads its plug config from (care_filly_fe's
# PLUGIN_ALIASES in src/lib/plugin-config.ts).
FRONTEND_PLUGINS = ("care_filly_fe", "care-filly-fe")
FRONTEND_KEY = "FILLY_LANGUAGES"


def configured_languages():
    """The configured codes, in order and without duplicates; empty when unset."""
    value = plugin_settings.LANGUAGES
    if isinstance(value, str):
        value = value.split(",")
    codes = []
    for code in value or []:
        code = str(code).strip()
        if code and code not in codes:
            codes.append(code)
    return codes


def unsupported(codes):
    """The codes in `codes` that are not enabled; none when no list is set."""
    enabled = configured_languages()
    if not enabled:
        return []
    allowed = {*enabled, AUTO_DETECT}
    return [code for code in codes if code not in allowed]


def sync_frontend_languages(using="default"):
    """Writes the languages into Filly's plug config. Returns the rows changed."""
    codes = configured_languages()
    if not codes:
        return 0
    from care.users.api.viewsets.plug_config import PlugConfigViewset
    from care.users.models import PlugConfig

    value = ",".join(codes)
    found = changed = 0
    for plug in PlugConfig.objects.using(using).all():
        meta = plug.meta if isinstance(plug.meta, dict) else {}
        if (
            plug.slug not in FRONTEND_PLUGINS
            and meta.get("name") not in FRONTEND_PLUGINS
        ):
            continue
        found += 1
        config = meta.get("config") if isinstance(meta.get("config"), dict) else {}
        if config.get(FRONTEND_KEY) == value:
            continue
        plug.meta = {**meta, "config": {**config, FRONTEND_KEY: value}}
        plug.save(update_fields=["meta"])
        changed += 1
    if changed:
        # Care caches the plug config list without expiry and clears it only
        # on writes through its own API.
        cache.delete(PlugConfigViewset.cache_key)
        logger.info("Set the Filly frontend's %s to %s", FRONTEND_KEY, value)
    elif not found:
        logger.info(
            "No Filly plug config to set languages in; Filly uses its own setting"
        )
    return changed


def sync_after_migrate(sender, using="default", **kwargs):
    sync_frontend_languages(using=using)
