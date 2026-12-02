"""Startup checks for the plugin's settings (shown by `manage.py check` and runserver).

They stay at Warning level: an Error would stop `migrate` and `collectstatic`
on any machine without model credentials (CI, a deploy's release step).
"""

from django.core.checks import Warning, register

from scribe.settings import ENV_PREFIX, plugin_settings


def missing_models():
    return [
        name
        for name in ("STT_MODEL", "EXTRACTION_MODEL")
        if not getattr(plugin_settings, name).strip()
    ]


@register()
def check_models(app_configs, **kwargs):
    missing = missing_models()
    if not missing:
        return []
    return [
        Warning(
            f"scribe: {', '.join(missing)} not set, so recording is turned off.",
            hint=f"Set {', '.join(ENV_PREFIX + name for name in missing)} in the "
            "environment, or the same keys in the scribe plug's configs.",
            id="scribe.W001",
        )
    ]
