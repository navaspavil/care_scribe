"""Speak conversation.txt into one 16 kHz mono WAV with macOS `say`.

Each speaker gets a voice; turns are separated by a pause longer than Filly's
end-of-speech window (about 0.8 s), so each turn reaches Scribe as its own
segment, as it would from a microphone.

    python3 make_audio.py OUTPUT.wav
"""

import subprocess
import sys
import tempfile
import wave
from pathlib import Path

VOICES = {"DOCTOR": "Tara", "PATIENT": "Aman", "WIFE": "Samantha"}
RATE = 180  # words per minute
RATE_HZ = 16_000
PAUSE_SECONDS = 1.3
LEAD_SECONDS = 1.0


def turns(path):
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        speaker, text = line.split(":", 1)
        yield VOICES[speaker.strip()], text.strip()


def speak(voice, text, workdir, index):
    aiff = workdir / f"{index:03}.aiff"
    wav = workdir / f"{index:03}.wav"
    subprocess.run(
        ["say", "-v", voice, "-r", str(RATE), "-o", str(aiff), text], check=True
    )
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", f"LEI16@{RATE_HZ}", "-c", "1", str(aiff), str(wav)],
        check=True,
    )
    with wave.open(str(wav)) as clip:
        return clip.readframes(clip.getnframes())


def main(output):
    source = Path(__file__).with_name("conversation.txt")
    silence = lambda seconds: b"\0\0" * int(seconds * RATE_HZ)  # noqa: E731
    with tempfile.TemporaryDirectory() as tmp, wave.open(output, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE_HZ)
        out.writeframes(silence(LEAD_SECONDS))
        count = 0
        for count, (voice, text) in enumerate(turns(source), 1):
            out.writeframes(speak(voice, text, Path(tmp), count))
            out.writeframes(silence(PAUSE_SECONDS))
        seconds = out.getnframes() / RATE_HZ
    print(f"Wrote {output}: {count} turns, {seconds:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1])
