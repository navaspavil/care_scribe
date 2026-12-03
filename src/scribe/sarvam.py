"""Sarvam speech-to-text (https://docs.sarvam.ai), for Indian languages.

Saaras models turn Indian-language speech into English text in one call
(mode "translate"). The synchronous API takes at most 30 seconds of audio,
which every live segment (25 seconds at most) fits.
"""

from pathlib import Path

import httpx

DEFAULT_BASE_URL = "https://api.sarvam.ai"
# Speech to text on the pay-as-you-go plan, from https://www.sarvam.ai/api-pricing
# on 2 December 2026: ₹0.49 a minute, the same for every model and mode.
# LiteLLM has no Sarvam price. Sarvam bills in rupees, so its cost is kept in
# rupees and never converted. The Pro, Growth and Business plans are cheaper:
# set STT_SEGMENT_PRICE_PER_MINUTE or STT_PRICE_PER_MINUTE, in rupees.
CURRENCY = "INR"
PRICE_PER_MINUTE = 0.49
MAX_SECONDS = 30
CONTENT_TYPES = {
    ".wav": "audio/wav",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
}


class SarvamError(Exception):
    pass


def language_code(language):
    """Sarvam wants BCP-47 ("ml-IN"); "unknown" auto-detects, "auto" is rejected."""
    if not language or language.lower() in {"auto", "unknown"}:
        return "unknown"
    return language if "-" in language else f"{language.lower()}-IN"


def can_translate(model):
    """Saaras models have the translate mode; Saarika only transcribes."""
    return model.lower().startswith("saaras")


def transcribe(audio, *, model, api_key, base_url, timeout, language, translate):
    """Returns {"text", "language"}; with translate=True the text is English."""
    name = Path(audio.name).name
    data = {"model": model, "language_code": language_code(language)}
    if can_translate(model):
        data["mode"] = "translate" if translate else "transcribe"
    response = httpx.post(
        f"{(base_url or DEFAULT_BASE_URL).rstrip('/')}/speech-to-text",
        headers={"api-subscription-key": api_key},
        files={
            "file": (
                name,
                audio,
                CONTENT_TYPES.get(
                    Path(name).suffix.lower(), "application/octet-stream"
                ),
            )
        },
        data=data,
        timeout=timeout,
        follow_redirects=False,
    )
    response.raise_for_status()
    try:
        payload = response.json()
    except ValueError as error:
        raise SarvamError() from error
    if not isinstance(payload, dict):
        raise SarvamError()
    return {"text": payload.get("transcript"), "language": payload.get("language_code")}
