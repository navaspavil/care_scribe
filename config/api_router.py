from django.urls import path

from scribe.sessions.api.views import (
    AudioSegmentUpload,
    CommitSession,
    RetrySession,
    SessionDetail,
)

urlpatterns = [
    path("scribe_sessions/<int:session_id>", SessionDetail.as_view()),
    path(
        "scribe_sessions/<int:session_id>/audio/segments", AudioSegmentUpload.as_view()
    ),
    path("scribe_sessions/<int:session_id>/commit", CommitSession.as_view()),
    path("scribe_sessions/<int:session_id>/retry", RetrySession.as_view()),
]
