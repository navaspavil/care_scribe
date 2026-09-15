import logging
import uuid

from rest_framework.exceptions import APIException
from rest_framework.response import Response
from rest_framework.views import exception_handler

logger = logging.getLogger(__name__)


class SessionError(APIException):
    def __init__(self, message, code="validation_error", status=422):
        self.status_code = status
        self.error_code = code
        super().__init__(message)


def handle_exception(error, context):
    response = exception_handler(error, context)
    if response is not None and response.status_code == 401:
        return Response(status=401, headers={"WWW-Authenticate": "Bearer"})
    request_id = uuid.uuid4().hex
    if isinstance(error, SessionError):
        message, code, details = str(error.detail), error.error_code, {}
    elif response is not None:
        message, code, details = (
            "Request could not be accepted",
            "validation_error",
            response.data,
        )
        if response.status_code == 400:
            response.status_code = 422
    else:
        logger.error("Request %s failed: %s", request_id, type(error).__name__)
        response = Response(status=500)
        message, code, details = "Internal server error", "internal_error", {}
    response.data = {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id,
            "details": details if isinstance(details, dict) else {"errors": details},
        }
    }
    return response
