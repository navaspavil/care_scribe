from django.urls import path

from scribe.sessions.api.views import (
    AudioPartUpload,
    AudioSegmentUpload,
    AudioStatus,
    AudioUpload,
    CommitSession,
    RetrySession,
    SessionCollection,
    SessionDetail,
    SessionHistory,
    SessionTokens,
)

urlpatterns = [
    path("scribe_sessions", SessionCollection.as_view()),
    path("scribe_sessions/<int:session_id>", SessionDetail.as_view()),
    path("scribe_sessions/<int:session_id>/audio", AudioUpload.as_view()),
    path("scribe_sessions/<int:session_id>/audio/chunks", AudioPartUpload.as_view()),
    path(
        "scribe_sessions/<int:session_id>/audio/segments", AudioSegmentUpload.as_view()
    ),
    path("scribe_sessions/<int:session_id>/audio/status", AudioStatus.as_view()),
    path("scribe_sessions/<int:session_id>/commit", CommitSession.as_view()),
    path("scribe_sessions/<int:session_id>/retry", RetrySession.as_view()),
    path("scribe_sessions/<int:session_id>/history", SessionHistory.as_view()),
    path("scribe_sessions/<int:session_id>/tokens", SessionTokens.as_view()),
]
