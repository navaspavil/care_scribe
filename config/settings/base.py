from pathlib import Path

import environ
from django.core.exceptions import ImproperlyConfigured

BASE_DIR = Path(__file__).resolve().parent.parent.parent
env = environ.Env()
if env.bool("DJANGO_READ_DOT_ENV_FILE", default=False):
    env.read_env(BASE_DIR / ".env", overwrite=False)

DEBUG = False
ALLOWED_HOSTS = env.list("DJANGO_ALLOWED_HOSTS", default=["localhost", "127.0.0.1"])
INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "rest_framework",
    "corsheaders",
    "scribe.core",
    "scribe.accounts",
    "scribe.sessions",
]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "corsheaders.middleware.CorsMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"
TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ]
        },
    }
]
DATABASES = {
    "default": env.db(
        "DATABASE_URL", default="postgresql://scribe:scribe@localhost:5434/scribe"
    )
}
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"
    },
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]
LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True
STATIC_URL = "/static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
MEDIA_ROOT = Path(env("AUDIO_STORAGE_ROOT", default=str(BASE_DIR / "storage")))
STORAGE_SERVICE = env("STORAGE_SERVICE", default="local")
STORAGES = {
    "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"}
}
if STORAGE_SERVICE == "local":
    STORAGES["default"] = {"BACKEND": "scribe.core.storage.PrivateFileSystemStorage"}
elif STORAGE_SERVICE in {"amazon", "minio"}:
    STORAGES["default"] = {
        "BACKEND": "storages.backends.s3.S3Storage",
        "OPTIONS": {
            "bucket_name": env("S3_BUCKET"),
            "endpoint_url": env("S3_ENDPOINT_URL", default=None),
            "region_name": env("S3_REGION", default="us-east-1"),
            "default_acl": None,
            "querystring_auth": True,
            "file_overwrite": False,
            "addressing_style": "path" if STORAGE_SERVICE == "minio" else "auto",
        },
    }
else:
    raise ImproperlyConfigured("STORAGE_SERVICE must be local, amazon, or minio")

CELERY_BROKER_URL = env("CELERY_BROKER_URL", default="redis://localhost:6381/0")
CELERY_RESULT_BACKEND = env("CELERY_RESULT_BACKEND", default="redis://localhost:6381/1")
CELERY_ACCEPT_CONTENT = ["json"]
CELERY_TASK_SERIALIZER = "json"
CELERY_RESULT_SERIALIZER = "json"
CELERY_TIMEZONE = TIME_ZONE
CELERY_BROKER_CONNECTION_RETRY_ON_STARTUP = True
CELERY_RESULT_EXPIRES = 3600
CELERY_BROKER_CONNECTION_TIMEOUT = 3
CELERY_BROKER_TRANSPORT_OPTIONS = {"socket_connect_timeout": 3, "socket_timeout": 3}
CELERY_BEAT_SCHEDULE = {
    "relay-audio-segments": {
        "task": "scribe.sessions.tasks.relay_segments",
        "schedule": 2.0,
    },
    "relay-scribe-outbox": {
        "task": "scribe.sessions.tasks.relay_outbox",
        "schedule": 5.0,
    },
}
SCRIBE_PIPELINE_BACKEND = "scribe.sessions.pipeline.LiteLLMPipeline"
CARE_API_URL = env("CARE_API_URL", default="")
CARE_ACCOUNT_ID = env.int("CARE_ACCOUNT_ID", default=0)
CORS_ALLOWED_ORIGINS = env.list("CORS_ALLOWED_ORIGINS", default=[])
CORS_URLS_REGEX = r"^/api/"
CORS_ALLOW_HEADERS = ["authorization", "content-type", "accept", "idempotency-key"]
CORS_EXPOSE_HEADERS = ["Retry-After"]
CARE_REQUIRED_PERMISSION = env("CARE_REQUIRED_PERMISSION", default="can_use_filly")
SCRIBE_RUN_MAX_ATTEMPTS = 3
REST_FRAMEWORK = {
    "DEFAULT_PERMISSION_CLASSES": ["rest_framework.permissions.IsAuthenticated"],
    "DEFAULT_AUTHENTICATION_CLASSES": [],
    "DEFAULT_RENDERER_CLASSES": ["rest_framework.renderers.JSONRenderer"],
}

STT_PROVIDER = env("STT_PROVIDER", default="")
STT_BASE_URL = env("STT_BASE_URL", default="")
STT_TRANSLATION_BASE_URL = env("STT_TRANSLATION_BASE_URL", default="")
STT_MODEL = env("STT_MODEL", default="")
STT_API_KEY = env("STT_API_KEY", default="")
STT_API_VERSION = env("STT_API_VERSION", default="")
STT_RESPONSE_FORMAT = env("STT_RESPONSE_FORMAT", default="json")
STT_TASK = env("STT_TASK", default="transcribe")
STT_TIMEOUT_SECONDS = env.int("STT_TIMEOUT_SECONDS", default=120)
STT_TRANSLATION_PROVIDER = env("STT_TRANSLATION_PROVIDER", default="")
STT_TRANSLATION_MODEL = env("STT_TRANSLATION_MODEL", default="")
STT_TRANSLATION_API_KEY = env("STT_TRANSLATION_API_KEY", default="")
STT_TRANSLATION_API_VERSION = env("STT_TRANSLATION_API_VERSION", default="")
STT_TRANSLATION_RESPONSE_FORMAT = env("STT_TRANSLATION_RESPONSE_FORMAT", default="json")
STT_TRANSLATION_TIMEOUT_SECONDS = env.int(
    "STT_TRANSLATION_TIMEOUT_SECONDS", default=120
)
# Optional short-audio stage for streaming segments; blank model uses the stage above.
STT_SEGMENT_PROVIDER = env("STT_SEGMENT_PROVIDER", default="")
STT_SEGMENT_MODEL = env("STT_SEGMENT_MODEL", default="")
STT_SEGMENT_API_KEY = env("STT_SEGMENT_API_KEY", default="")
STT_SEGMENT_BASE_URL = env("STT_SEGMENT_BASE_URL", default="")
STT_SEGMENT_API_VERSION = env("STT_SEGMENT_API_VERSION", default="")
STT_SEGMENT_RESPONSE_FORMAT = env("STT_SEGMENT_RESPONSE_FORMAT", default="json")
STT_SEGMENT_TIMEOUT_SECONDS = env.int("STT_SEGMENT_TIMEOUT_SECONDS", default=120)
# Usage prices; 0 falls back to LiteLLM's model cost map, which omits some models.
STT_PRICE_PER_MINUTE = env.float("STT_PRICE_PER_MINUTE", default=0)
STT_TRANSLATION_PRICE_PER_MINUTE = env.float(
    "STT_TRANSLATION_PRICE_PER_MINUTE", default=0
)
STT_SEGMENT_PRICE_PER_MINUTE = env.float("STT_SEGMENT_PRICE_PER_MINUTE", default=0)
EXTRACTION_INPUT_PRICE_PER_MILLION = env.float(
    "EXTRACTION_INPUT_PRICE_PER_MILLION", default=0
)
EXTRACTION_OUTPUT_PRICE_PER_MILLION = env.float(
    "EXTRACTION_OUTPUT_PRICE_PER_MILLION", default=0
)
EXTRACTION_PROVIDER = env("EXTRACTION_PROVIDER", default="")
EXTRACTION_BASE_URL = env("EXTRACTION_BASE_URL", default="")
EXTRACTION_MODEL = env("EXTRACTION_MODEL", default="")
EXTRACTION_API_KEY = env("EXTRACTION_API_KEY", default="")
EXTRACTION_API_VERSION = env("EXTRACTION_API_VERSION", default="")
EXTRACTION_TIMEOUT_SECONDS = env.int("EXTRACTION_TIMEOUT_SECONDS", default=120)
EXTRACTION_RESPONSE_FORMAT = env("EXTRACTION_RESPONSE_FORMAT", default="json_schema")
EXTRACTION_MAX_COMPLETION_TOKENS = env.int(
    "EXTRACTION_MAX_COMPLETION_TOKENS", default=4096
)
SCRIBE_RUN_LEASE_SECONDS = (
    4
    * max(
        STT_TIMEOUT_SECONDS, STT_TRANSLATION_TIMEOUT_SECONDS, EXTRACTION_TIMEOUT_SECONDS
    )
    + 60
)
