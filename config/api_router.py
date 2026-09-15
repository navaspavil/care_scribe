from django.urls import path

from scribe.sessions.api.views import (
    AudioUpload,
    CommitSession,
    SessionCollection,
    SessionDetail,
    SessionTokens,
)

urlpatterns = [
    path("scribe_sessions", SessionCollection.as_view()),
    path("scribe_sessions/<int:session_id>", SessionDetail.as_view()),
    path("scribe_sessions/<int:session_id>/audio", AudioUpload.as_view()),
    path("scribe_sessions/<int:session_id>/commit", CommitSession.as_view()),
    path("scribe_sessions/<int:session_id>/tokens", SessionTokens.as_view()),
]
