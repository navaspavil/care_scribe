import logging
from decimal import Decimal

from scribe.models import UsageEvent

logger = logging.getLogger(__name__)


def record_usage(session_id, run, usage):
    """Best-effort metering: a spend we cannot record must not fail the session."""
    if not usage:
        return None
    try:
        return UsageEvent.objects.create(
            session_id=session_id,
            run=run,
            function=usage.get("function", ""),
            provider=usage.get("provider", ""),
            model=usage.get("model", ""),
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            audio_seconds=usage.get("audio_seconds", 0),
            cost=Decimal(str(round(float(usage.get("cost", 0)), 6))),
            currency=usage.get("currency") or "USD",
            latency_ms=usage.get("latency_ms"),
        )
    except Exception as error:
        logger.warning("Usage recording failed: %s", type(error).__name__)
        return None
