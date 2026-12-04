"""How the Scribe API reports a request it refuses or cannot complete.

Every error is {"error": {"code": ..., "message": ...}}: the envelope the
Filly frontend reads, as it did from care_filly and Medispeak. A validation
error adds "details", the messages per field. Care's own refusals inside
these views (a missing or invalid token, a missing permission, an unknown
session) are wrapped the same way, keeping Care's status and code.
"""

from django.core.exceptions import ValidationError as DjangoValidationError
from rest_framework.exceptions import APIException, ValidationError
from rest_framework.settings import api_settings


class ScribeError(APIException):
    """A request Scribe cannot accept; the frontend can act on its `code`
    (e.g. "audio_upload_failed")."""

    status_code = 400
    default_code = "validation_error"

    def __init__(self, message, code="validation_error", status=400):
        self.status_code = status
        super().__init__(message, code)


def first_message(detail):
    """The first message in DRF's errors, which nest per field and item."""
    if isinstance(detail, dict):
        detail = list(detail.values())
    if isinstance(detail, list):
        return next(filter(None, map(first_message, detail)), None)
    return str(detail) or None


def error_body(exc, data):
    if isinstance(exc, (ValidationError, DjangoValidationError)):
        body = {
            "code": "validation_error",
            "message": first_message(data) or "The request is not valid",
        }
        if isinstance(data, dict):
            body["details"] = data
        return body
    if isinstance(data, dict) and "detail" in data:
        # Care's token errors carry their own code beside the detail.
        code = data.get("code") or getattr(data["detail"], "code", None)
        return {"code": str(code or "error"), "message": str(data["detail"])}
    return {"code": "error", "message": first_message(data) or "Request failed"}


def exception_handler(exc, context):
    """Care's exception handler, with its answer put in the envelope."""
    response = api_settings.EXCEPTION_HANDLER(exc, context)
    if response is not None:
        response.data = {"error": error_body(exc, response.data)}
    return response


class EnvelopeErrors:
    """For Scribe's views: answer every error in the envelope."""

    def get_exception_handler(self):
        return exception_handler
