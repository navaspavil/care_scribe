from importlib import import_module

from django.apps import AppConfig
from django.db.models.signals import post_migrate
from django.utils.translation import gettext_lazy as _

PLUGIN_NAME = "scribe"


class ScribeConfig(AppConfig):
    name = PLUGIN_NAME
    verbose_name = _("Scribe")
    default_auto_field = "django.db.models.BigAutoField"

    def ready(self):
        from care.security.permissions.base import PermissionController

        import_module(f"{PLUGIN_NAME}.checks")  # registers the settings checks
        # Registers the authorization handler, and with it the permission, so
        # Care's sync_permissions_roles keeps can_use_filly.
        security = import_module(f"{PLUGIN_NAME}.security")
        PermissionController.register_permission_handler(security.ScribePermissions)
        # Registers the periodic relays with Celery Beat.
        import_module(f"{PLUGIN_NAME}.tasks")
        # Hands the language list to the Filly frontend after each migrate.
        languages = import_module(f"{PLUGIN_NAME}.languages")
        post_migrate.connect(
            languages.sync_after_migrate,
            sender=self,
            dispatch_uid="scribe.sync_frontend_languages",
        )
