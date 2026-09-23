from django.contrib import admin
from django.urls import include, path

from scribe.core.views import health
from scribe.sessions.api.care_views import CareSessionCollection, CareSessionToken

urlpatterns = [
    path("up", health, name="health"),
    path("admin/", admin.site.urls),
    path("api/v1/", include("config.api_router")),
    path("api/v1/scribe/sessions", CareSessionCollection.as_view()),
    path(
        "api/v1/scribe/sessions/<uuid:session_id>/token",
        CareSessionToken.as_view(),
    ),
]
