"""The segments stitched into one WAV, for a transcription retry with a LiteLLM
model.

The recording is built in a temporary file on the worker for the retry's one
call and never stored: the segments stay the only copy of the audio.
"""

import math
import struct
import wave
from contextlib import contextmanager
from tempfile import NamedTemporaryFile

import soundfile

MAX_RECORDING_BYTES = 25 * 1024 * 1024


class RecordingAssemblyError(Exception):
    pass


@contextmanager
def pcm_wav(source):
    try:
        audio = wave.open(source, "rb")
    except wave.Error:
        source.seek(0)
        header = source.read(12)
        source.seek(0, 2)
        if (
            len(header) != 12
            or header[:4] != b"RIFF"
            or header[8:] != b"WAVE"
            or struct.unpack("<I", header[4:8])[0] + 8 > source.tell()
        ):
            raise RecordingAssemblyError() from None
        source.seek(0)
        with (
            soundfile.SoundFile(source) as floating,
            NamedTemporaryFile(suffix=".wav") as converted,
        ):
            if (
                floating.format not in {"WAV", "WAVEX"}
                or floating.subtype != "FLOAT"
                or floating.channels not in {1, 2}
                or not 8000 <= floating.samplerate <= 96000
                or floating.frames <= 0
                or floating.frames * floating.channels * 2 + 44 > MAX_RECORDING_BYTES
            ):
                raise RecordingAssemblyError() from None
            with wave.open(converted, "wb") as output:
                output.setparams(
                    (
                        floating.channels,
                        2,
                        floating.samplerate,
                        0,
                        "NONE",
                        "not compressed",
                    )
                )
                while data := floating.buffer_read(65536, dtype="float32"):
                    samples = []
                    for (sample,) in struct.iter_unpack("=f", data):
                        if not math.isfinite(sample):
                            raise RecordingAssemblyError() from None
                        samples.append(max(-32768, min(32767, round(sample * 32768))))
                    output.writeframesraw(struct.pack(f"<{len(samples)}h", *samples))
            converted.seek(0)
            with wave.open(converted, "rb") as audio:
                yield audio
    else:
        with audio:
            yield audio


@contextmanager
def stitched_recording(segments):
    """Yields the segments joined into one PCM WAV, in a temporary file that is
    deleted on exit."""
    if [segment.seq for segment in segments] != list(range(len(segments))):
        raise RecordingAssemblyError()
    with NamedTemporaryFile(suffix=".wav") as combined:
        try:
            write_recording(segments, combined)
        except (wave.Error, EOFError, OSError, soundfile.SoundFileError) as error:
            # Only assembly errors: the caller's own errors (a provider call)
            # pass through the yield below unchanged.
            raise RecordingAssemblyError() from error
        combined.seek(0)
        yield combined


def write_recording(segments, combined):
    audio_format = None
    frames_written = 0
    with wave.open(combined, "wb") as output:
        for segment in segments:
            with segment.data.open("rb") as source, pcm_wav(source) as audio:
                current_format = (
                    audio.getnchannels(),
                    audio.getsampwidth(),
                    audio.getframerate(),
                )
                if (
                    audio.getcomptype() != "NONE"
                    or current_format[0] not in {1, 2}
                    or current_format[1] not in {1, 2, 3, 4}
                    or not 8000 <= current_format[2] <= 96000
                ):
                    raise RecordingAssemblyError()
                if audio_format is None:
                    audio_format = current_format
                    output.setnchannels(audio_format[0])
                    output.setsampwidth(audio_format[1])
                    output.setframerate(audio_format[2])
                if current_format != audio_format or audio.getnframes() <= 0:
                    raise RecordingAssemblyError()
                frame_bytes = audio_format[0] * audio_format[1]
                expected = audio.getnframes() * frame_bytes
                if frames_written + expected + 44 > MAX_RECORDING_BYTES:
                    raise RecordingAssemblyError()
                received = 0
                while received < expected:
                    data = audio.readframes(
                        min(65536, (expected - received) // frame_bytes)
                    )
                    if not data or len(data) % frame_bytes:
                        raise RecordingAssemblyError()
                    received += len(data)
                    output.writeframesraw(data)
                frames_written += received
