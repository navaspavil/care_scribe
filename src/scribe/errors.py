from rest_framework.exceptions import APIException


class ScribeError(APIException):
    """A request Scribe cannot accept.

    Rendered as {"detail": message, "code": code}, the shape Care uses for its
    own token errors, so the frontend can act on the code
    (e.g. "audio_upload_failed").
    """

    status_code = 400
    default_code = "invalid"

    def __init__(self, message, code="validation_error", status=400):
        self.status_code = status
        super().__init__({"detail": message, "code": code})
