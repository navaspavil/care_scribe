import math
from decimal import Decimal

from rest_framework import serializers

from scribe.languages import unsupported
from scribe.models import Transcript


class InlineFieldSerializer(serializers.Serializer):
    key = serializers.CharField(max_length=255)
    type = serializers.ChoiceField(
        choices=["string", "number", "boolean", "single_select", "multi_select"]
    )
    label = serializers.CharField(required=False, allow_blank=True)
    description = serializers.CharField(required=False, allow_blank=True)
    minimum = serializers.FloatField(required=False)
    maximum = serializers.FloatField(required=False)
    enum = serializers.ListField(
        child=serializers.CharField(allow_blank=True), required=False
    )

    def validate(self, attrs):
        if attrs["type"] in {"single_select", "multi_select"} and not attrs.get("enum"):
            raise serializers.ValidationError(
                "Select fields require nonempty enum options"
            )
        for bound in ("minimum", "maximum"):
            if bound in attrs and not math.isfinite(attrs[bound]):
                raise serializers.ValidationError("Numeric bounds must be finite")
        if (
            "minimum" in attrs
            and "maximum" in attrs
            and attrs["minimum"] > attrs["maximum"]
        ):
            raise serializers.ValidationError("minimum cannot exceed maximum")
        return attrs


class OutputRequestSerializer(serializers.Serializer):
    type = serializers.ChoiceField(choices=["transcript", "form", "note"])
    fields = InlineFieldSerializer(many=True, required=False, allow_empty=False)
    page_id = serializers.IntegerField(min_value=1, required=False)
    context = serializers.DictField(required=False)
    template_ref = serializers.CharField(required=False, allow_blank=True)

    def validate(self, attrs):
        if attrs["type"] == "form" and ("fields" in attrs) == ("page_id" in attrs):
            raise serializers.ValidationError(
                "Forms require exactly one of fields or page_id"
            )
        if "page_id" in attrs:
            raise serializers.ValidationError(
                "Saved templates are not available in this phase; use inline fields"
            )
        keys = [field["key"] for field in attrs.get("fields", [])]
        if len(keys) != len(set(keys)):
            raise serializers.ValidationError("Field keys must be unique")
        return attrs


class CreateSessionSerializer(serializers.Serializer):
    """The outputs a session produces, built by the create view from its request."""

    outputs = OutputRequestSerializer(many=True, allow_empty=False)
    language_hint = serializers.CharField(required=False, max_length=64)
    mode = serializers.ChoiceField(
        choices=["consultation", "dictation"], default="consultation"
    )


# Filly shows the API's message as is, so it speaks to the clinician.
NO_FIELDS = "Open a form with questions Filly can fill before recording."


class CreateRequestSerializer(serializers.Serializer):
    facility_id = serializers.UUIDField()
    # The open form's fields. A session exists to fill them: without any, a
    # recording would cost a transcription and fill nothing.
    fields = InlineFieldSerializer(
        many=True, error_messages={"required": NO_FIELDS, "null": NO_FIELDS}
    )
    # The spoken languages the user picked; the first is the hint. The
    # transcript is English whatever they are.
    language = serializers.ListField(
        child=serializers.CharField(max_length=64), required=False, allow_null=True
    )
    mode = serializers.ChoiceField(
        choices=["consultation", "dictation"], default="consultation"
    )

    def validate_fields(self, value):
        # Checked here, not with allow_empty=False: that nests the message
        # under non_field_errors, and Filly reads only {"fields": [message]}.
        # Filly sends [] when the open form has nothing it can fill.
        if not value:
            raise serializers.ValidationError(NO_FIELDS, code="fields_required")
        return value

    def validate_language(self, value):
        if rejected := unsupported(value or []):
            raise serializers.ValidationError(
                f"Language not enabled in Scribe: {', '.join(rejected)}",
                code="unsupported_language",
            )
        return value


class SegmentSerializer(serializers.Serializer):
    seq = serializers.IntegerField(min_value=0, max_value=2147483647)


def interim_transcript(session, segments):
    """The text of the segments done so far, once they are all English."""
    done = [segment for segment in segments if segment.status == "done"]
    if session.transcription_source == "full_recording" or not all(
        segment.translated for segment in done
    ):
        return None
    # A segment with no words (a cough, noise) adds nothing.
    text = " ".join(text for segment in done if (text := segment.text.strip()))
    if not text:
        return None
    return {
        "text": text,
        "language": "en",
        "edited": False,
    }


def serialize_session(session):
    segments = list(session.audio_segments.all())
    try:
        stored = session.transcript
        transcript = {
            "text": stored.text,
            "language": stored.language,
            "edited": stored.edited,
        }
    except Transcript.DoesNotExist:
        transcript = interim_transcript(session, segments)
    return {
        "id": str(session.external_id),
        "status": session.status,
        "transcription_source": session.transcription_source,
        "mode": session.mode,
        "modality": session.modality,
        "language": session.language,
        "created_at": session.created_at.isoformat(),
        "expires_at": session.expires_at.isoformat(),
        "audio_deleted_at": session.audio_deleted_at
        and session.audio_deleted_at.isoformat(),
        "transcript": transcript,
        "segments": [
            {
                "seq": segment.seq,
                "status": segment.status,
                "error_code": segment.error_code or None,
            }
            for segment in segments
        ],
        "outputs": [
            {
                "type": output.output_type,
                "status": output.status,
                "attempt": output.attempt,
                "result": output.result,
                "errors": [
                    error.get("message", error.get("code", "Processing failed"))
                    if isinstance(error, dict)
                    else str(error)
                    for error in output.errors
                ],
            }
            for output in session.outputs.all()
        ],
        "usage": usage_totals(session),
    }


def usage_totals(session):
    """Tokens, audio and cost, in all and per function.

    Each provider's cost stays in the currency it bills in, so `cost` maps a
    currency code to an amount, e.g. {"INR": 2.89, "USD": 0.0123}; amounts in
    different currencies are never converted or added together.
    """

    def empty():
        return {"cost": {}, "total_tokens": 0, "audio_seconds": 0.0}

    session_totals, by_function = empty(), {}
    for event in session.usage_events.all():
        function_totals = by_function.setdefault(event.function, empty())
        for totals in (session_totals, function_totals):
            cost = totals["cost"]
            cost[event.currency] = cost.get(event.currency, Decimal(0)) + event.cost
            totals["total_tokens"] += event.input_tokens + event.output_tokens
            totals["audio_seconds"] += event.audio_seconds
    for totals in (session_totals, *by_function.values()):
        totals["cost"] = {
            currency: float(amount)
            for currency, amount in sorted(totals["cost"].items())
        }
        totals["audio_seconds"] = round(totals["audio_seconds"], 3)
    return {**session_totals, "by_function": by_function}
