import math

from rest_framework import serializers

from scribe.sessions.models import CareSession, Transcript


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
    outputs = OutputRequestSerializer(many=True, allow_empty=False)
    language_hint = serializers.CharField(required=False, max_length=64)
    mode = serializers.ChoiceField(
        choices=["consultation", "dictation"], default="consultation"
    )
    modality = serializers.ChoiceField(choices=["audio", "document"], required=False)
    callback_url = serializers.CharField(required=False, allow_blank=True)

    def validate(self, attrs):
        if attrs.get("modality") == "document":
            raise serializers.ValidationError(
                "Document processing is not available in this phase"
            )
        if attrs.get("callback_url"):
            raise serializers.ValidationError(
                "Webhook delivery is not available in this phase"
            )
        return attrs


def serialize_session(session):
    care_client = CareSession.objects.filter(session=session).exists()
    segments = list(session.audio_segments.all())
    try:
        stored = session.transcript
        transcript = {
            "text": stored.text,
            "language": stored.language,
            "edited": stored.edited,
        }
    except Transcript.DoesNotExist:
        transcript = None
        done = [segment for segment in segments if segment.status == "done"]
        if done and session.transcription_source != "full_recording":
            transcript = {
                "text": " ".join(segment.text.strip() for segment in done),
                "language": next(
                    (segment.language for segment in done if segment.language), None
                ),
                "edited": False,
            }
    return {
        "id": session.pk,
        "status": session.status,
        "transcription_source": session.transcription_source,
        "mode": session.mode,
        "modality": session.modality,
        "language": session.language,
        "created_at": session.created_at.isoformat(),
        "expires_at": session.expires_at.isoformat(),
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
                "id": output.pk,
                "type": output.output_type,
                "status": output.status,
                "attempt": output.attempt,
                "result": output.result,
                "errors": [
                    error.get("message", error.get("code", "Processing failed"))
                    if isinstance(error, dict)
                    else str(error)
                    for error in output.errors
                ]
                if care_client
                else output.errors,
            }
            for output in session.outputs.all()
        ],
        "usage": usage_totals(session),
    }


def usage_totals(session):
    events = list(session.usage_events.all())
    by_function = {}
    for event in events:
        totals = by_function.setdefault(
            event.function, {"cost": 0.0, "total_tokens": 0, "audio_seconds": 0.0}
        )
        totals["cost"] += float(event.cost)
        totals["total_tokens"] += event.input_tokens + event.output_tokens
        totals["audio_seconds"] += event.audio_seconds
    for totals in by_function.values():
        totals["cost"] = round(totals["cost"], 6)
        totals["audio_seconds"] = round(totals["audio_seconds"], 3)
    return {
        "cost": round(sum(totals["cost"] for totals in by_function.values()), 6),
        "total_tokens": sum(totals["total_tokens"] for totals in by_function.values()),
        "audio_seconds": round(
            sum(totals["audio_seconds"] for totals in by_function.values()), 3
        ),
        "pages": 0,
        "by_function": by_function,
    }
