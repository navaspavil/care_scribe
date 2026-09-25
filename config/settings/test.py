from config.settings.base import *  # noqa: F403

SECRET_KEY = "test-only-not-for-deployment"
PASSWORD_HASHERS = ["django.contrib.auth.hashers.MD5PasswordHasher"]
STT_API_KEY = ""
EXTRACTION_API_KEY = ""
STT_MODEL = ""
STT_TASK = "transcribe"
STT_TRANSLATION_MODEL = ""
STT_TRANSLATION_API_KEY = ""
STT_SEGMENT_MODEL = ""
STT_SEGMENT_API_KEY = ""
EXTRACTION_MODEL = ""
