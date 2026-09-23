import hashlib
import json
import math
import struct
import wave
from contextlib import contextmanager
from tempfile import NamedTemporaryFile

import soundfile
from django.core.files import File
from django.db import transaction
from django.utils import timezone

from scribe.sessions.models import FullRecording, ProcessingRun, Session
from scribe.sessions.streaming import assembled_audio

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


def full_recording(session, run):
    segments = list(session.audio_segments.all())
    if not segments:
        return assembled_audio(session, run)
    if [segment.seq for segment in segments] != list(range(len(segments))):
        raise RecordingAssemblyError()
    digest = hashlib.sha256(
        json.dumps(
            [
                [segment.seq, segment.digest, segment.content_type]
                for segment in segments
            ]
        ).encode()
    ).hexdigest()
    existing = FullRecording.objects.filter(
        session=session, source_digest=digest
    ).first()
    if existing:
        return existing
    attachment = None
    try:
        with NamedTemporaryFile(suffix=".wav") as combined:
            audio_format = None
            frames_written = 0
            with wave.open(combined, "wb") as output:
                for segment in segments:
                    with (
                        segment.data.open("rb") as source,
                        pcm_wav(source) as audio,
                    ):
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
            combined.seek(0)
            with transaction.atomic():
                Session.objects.select_for_update().get(pk=session.pk)
                if not ProcessingRun.objects.filter(
                    pk=run.pk,
                    lease_token=run.lease_token,
                    status=ProcessingRun.Status.RUNNING,
                    lease_expires_at__gt=timezone.now(),
                ).exists():
                    return None
                existing = FullRecording.objects.filter(session=session).first()
                if existing:
                    if existing.source_digest != digest:
                        raise RecordingAssemblyError()
                    return existing
                attachment = FullRecording(
                    session=session, byte_size=frames_written + 44, source_digest=digest
                )
                attachment.data.save("full-recording.wav", File(combined), save=False)
                attachment.save()
            return attachment
    except Exception as error:
        if attachment is not None and attachment.data.name:
            attachment.data.delete(save=False)
        if isinstance(error, (wave.Error, EOFError, OSError, soundfile.SoundFileError)):
            raise RecordingAssemblyError() from error
        raise
