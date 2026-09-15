from config.settings.base import *  # noqa: F403
from config.settings.base import env

DEBUG = True
SECRET_KEY = env(
    "DJANGO_SECRET_KEY", default="local-development-only-not-for-deployment"
)
