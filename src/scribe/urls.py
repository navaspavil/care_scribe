"""Care mounts this module at /api/scribe/; the prefix is not repeated here."""

from django.urls import path
from rest_framework.routers import SimpleRouter

from scribe.views import ConfigView, ScribeSessionViewSet

router = SimpleRouter()
router.register("sessions", ScribeSessionViewSet, basename="scribe-session")

urlpatterns = [
    *router.urls,
    path("config/", ConfigView.as_view(), name="scribe-config"),
]
