from dataclasses import dataclass, field


class PipelineNotConfigured(Exception):
    pass


@dataclass(frozen=True)
class TranscriptResult:
    text: str
    language: str | None = None


@dataclass(frozen=True)
class OutputResult:
    data: dict
    valid: bool = True
    errors: list = field(default_factory=list)


class UnconfiguredPipeline:
    def transcribe(self, audio, *, language):
        raise PipelineNotConfigured()

    def structure(self, transcript, declaration):
        raise PipelineNotConfigured()
