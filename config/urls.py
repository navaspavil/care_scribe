from django.contrib import admin
from django.urls import include, path

from scribe.core.views import health

urlpatterns = [
    path("up", health, name="health"),
    path("admin/", admin.site.urls),
    path("api/v2/", include("config.api_router")),
]
