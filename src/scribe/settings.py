from typing import Any

import environ
from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from django.core.signals import setting_changed
from django.dispatch import receiver
from rest_framework.settings import perform_import

from scribe.apps import PLUGIN_NAME

env = environ.Env()

# Environment variables are shared by Care and every plugin, so this plugin's
# carry the package's name (care_scribe, as its tables do), not just the app's:
# CARE_SCRIBE_STT_MODEL, CARE_SCRIBE_EXTRACTION_MODEL, … In the plug's
# configs={} (already the plugin's own), settings keep their plain names.
ENV_PREFIX = f"CARE_{PLUGIN_NAME.upper()}_"


class PluginSettings:  # pragma: no cover
    """
    A settings object that allows plugin settings to be accessed as
    properties. For example:

        from scribe.settings import plugin_settings
        print(plugin_settings.STT_MODEL)

    Values are resolved from (in order) the plug config in care's
    ``plug_config.py`` (``PLUGIN_CONFIGS``), environment variables named
    ENV_PREFIX + the setting (``CARE_SCRIBE_STT_MODEL``), and the defaults
    below.
    """

    def __init__(
        self,
        plugin_name: str = None,
        defaults: dict | None = None,
        import_strings: set | None = None,
        required_settings: set | None = None,
    ) -> None:
        if not plugin_name:
            raise ValueError("Plugin name must be provided")
        self.plugin_name = plugin_name
        self.defaults = defaults or {}
        self.import_strings = import_strings or set()
        self.required_settings = required_settings or set()
        self._cached_attrs = set()
        self.validate()

    def __getattr__(self, attr) -> Any:
        if attr not in self.defaults:
            raise AttributeError(f"Invalid setting: '{attr}'")

        val = self.defaults[attr]
        try:
            val = self.user_settings[attr]
        except KeyError:
            try:
                val = env(f"{ENV_PREFIX}{attr}", cast=type(val))
            except environ.ImproperlyConfigured:
                pass

        if attr in self.import_strings:
            val = perform_import(val, attr)

        self._cached_attrs.add(attr)
        setattr(self, attr, val)
        return val

    @property
    def user_settings(self) -> dict:
        if not hasattr(self, "_user_settings"):
            self._user_settings = getattr(settings, "PLUGIN_CONFIGS", {}).get(
                self.plugin_name, {}
            )
        return self._user_settings

    def validate(self) -> None:
        for setting in self.required_settings:
            if not getattr(self, setting):
                raise ImproperlyConfigured(
                    f'The "{setting}" setting is required. '
                    f'Please set "{ENV_PREFIX}{setting}" in the environment, or "{setting}" in the {PLUGIN_NAME} '
                    "plugin config."
                )

    def reload(self) -> None:
        for attr in self._cached_attrs:
            delattr(self, attr)
        self._cached_attrs.clear()
        if hasattr(self, "_user_settings"):
            delattr(self, "_user_settings")


# Nothing is required at boot: a deploy without models still starts, and
# checks.py warns (scribe.W001) until they are set.
REQUIRED_SETTINGS = set()

DEFAULTS = {
    # Speech-to-text for a whole recording (a retry with scope "transcription"),
    # and for live segments unless STT_SEGMENT_MODEL is set. The provider comes
    # from the model's prefix, as in LiteLLM: "groq/whisper-large-v3",
    # "openai/gpt-4o-transcribe", "azure/<deployment>", or "sarvam/saaras:v4"
    # for Sarvam, which turns Indian-language speech into English in one call.
    "STT_MODEL": "",
    "STT_API_KEY": "",
    # Only for an OpenAI-compatible server, Azure, or a Sarvam proxy.
    "STT_BASE_URL": "",
    # Azure only.
    "STT_API_VERSION": "",
    # "json" or "verbose_json" (LiteLLM models; Sarvam ignores it).
    "STT_RESPONSE_FORMAT": "json",
    "STT_TIMEOUT_SECONDS": 120,
    # Overrides the built-in price: LiteLLM's cost map, or Sarvam's
    # pay-as-you-go rate (scribe.sarvam.PRICE_PER_MINUTE). In the provider's
    # own currency: rupees for Sarvam, US dollars otherwise.
    "STT_PRICE_PER_MINUTE": 0.0,
    # Live segments (at most 25 seconds each). Empty settings fall back to STT_*.
    "STT_SEGMENT_MODEL": "",
    "STT_SEGMENT_API_KEY": "",
    "STT_SEGMENT_BASE_URL": "",
    "STT_SEGMENT_API_VERSION": "",
    "STT_SEGMENT_TIMEOUT_SECONDS": 0,
    "STT_SEGMENT_PRICE_PER_MINUTE": 0.0,
    # Chat model for form extraction, and for turning a transcript that is
    # not yet English into English.
    "EXTRACTION_MODEL": "",
    "EXTRACTION_API_KEY": "",
    "EXTRACTION_BASE_URL": "",
    "EXTRACTION_API_VERSION": "",
    "EXTRACTION_TIMEOUT_SECONDS": 120,
    # "json_schema" (strict structured output) or "json_object".
    "EXTRACTION_RESPONSE_FORMAT": "json_schema",
    "EXTRACTION_MAX_COMPLETION_TOKENS": 4096,
    # Used only when LiteLLM reports no cost for the call. In US dollars.
    "EXTRACTION_INPUT_PRICE_PER_MILLION": 0.0,
    "EXTRACTION_OUTPUT_PRICE_PER_MILLION": 0.0,
    # Bedrock models only. Passed with each call, so Care's own AWS
    # environment is never used for model calls.
    "AWS_REGION_NAME": "",
    "AWS_ACCESS_KEY_ID": "",
    "AWS_SECRET_ACCESS_KEY": "",
    # Spoken languages users may pick, e.g. "ml,ta,hi,en" (Auto-detect is
    # always offered). Written into the Filly frontend's plug config on
    # migrate, and enforced when a session is created. Empty: no limit, and
    # Filly uses its own setting.
    "LANGUAGES": "",
    # The Celery queue for every Scribe task, e.g. "scribe", so a worker of
    # its own (celery worker -Q scribe) runs Scribe and model calls do not wait
    # behind Care's tasks, or Care's behind them. Every Care process (backend,
    # worker, Beat) must have the same value. Empty: Celery's default queue,
    # which Care's worker reads.
    "CELERY_QUEUE": "",
    # Days to keep the audio files, counted from when the session was
    # created. Every day at midnight (Care's Celery timezone) the files of
    # older sessions are deleted from the bucket; the sessions, segment text,
    # transcripts, outputs, runs and usage are kept. 0: never delete.
    "AUDIO_RETENTION_DAYS": 0,
    # The pipeline class; tests swap in a fake.
    "PIPELINE_BACKEND": "scribe.llm.LiteLLMPipeline",
}

plugin_settings = PluginSettings(
    PLUGIN_NAME, defaults=DEFAULTS, required_settings=REQUIRED_SETTINGS
)


@receiver(setting_changed)
def reload_plugin_settings(*args, **kwargs) -> None:
    setting = kwargs["setting"]
    if setting == "PLUGIN_CONFIGS":
        plugin_settings.reload()
