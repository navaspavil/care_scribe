# Technical overview

## Architecture

```mermaid
flowchart LR
    FE[care_fe + care_filly_fe] -->|Care token| API
    subgraph Care backend
      API[scribe views<br>/api/scribe/] --> PG[(Care's PostgreSQL)]
      API --> S3[(Care's patient bucket<br>care_scribe/)]
      API -->|on_commit| R[(Care's Redis)]
    end
    BEAT[Celery Beat] --> R
    R --> W[Care's Celery worker]
    W --> PG
    W --> S3
    W --> L[LiteLLM: Groq, OpenAI, Azure, Bedrock, …]
    W --> SV[Sarvam REST]
```

The plugin has no process of its own: its views run in Care's backend, its
tasks in Care's Celery worker, and its relays are registered with Care's
Celery Beat (`tasks.py`, `on_after_finalize`).

## Modules (`src/scribe/`)

| Module | Responsibility |
| --- | --- |
| `apps.py` | App config; `ready()` loads checks, the permission and the tasks |
| `settings.py` | Plugin settings: plug `configs`, then env `CARE_SCRIBE_*`, then defaults |
| `checks.py` | `scribe.W001` when a model is not set |
| `security.py` | The `can_use_filly` permission and its authorization handler |
| `urls.py`, `views.py`, `serializers.py`, `errors.py` | The API |
| `services.py` | Create, upload, commit and retry, in transactions |
| `streaming.py` | Per-segment transcription with leases |
| `processing.py` | A processing run: transcript, English, extraction |
| `full_recording.py` | Stitching segments into one WAV for a retry |
| `llm.py` | LiteLLM pipeline: speech, translation, extraction, usage |
| `sarvam.py` | Sarvam speech-to-text REST client |
| `schema.py` | JSON Schema for a form's fields |
| `storage.py` | Lazy S3 storage on Care's patient bucket |
| `languages.py` | `LANGUAGES`: session check, and the copy into Filly's plug config after `migrate` |
| `usage.py` | Usage events and costs |
| `tasks.py` | Celery tasks and periodic relays |

## Data model

Tables are named `care_scribe_<model>`, after the package (the app is `scribe`). None has a foreign key into Care:
users and facilities are kept by their `external_id`.

| Model | Description |
| --- | --- |
| `Session` | One recording: `external_id` (the API id), `user_external_id`, `facility_external_id`, status, mode, spoken `language`, transcription source, 24 h expiry. |
| `AudioSegment` | One uploaded segment, unique `(session, seq)`: file, digest, status, text, language, `translated`, attempts, lease, delivery count. |
| `FullRecording` | Stitched WAV for a LiteLLM transcription retry, with the digest of its sources. |
| `Transcript` | Final text (always English), `edited` when the clinician corrected it. |
| `Output` | Requested output (`transcript` or `form`): declaration, status, attempt, result, errors. |
| `ProcessingRun` | One attempt at processing: number, status, lease, error, previous result. One active run per session. |
| `OutboxEvent` | Durable dispatch record for a run. |
| `UsageEvent` | One paid model call (an extraction and its repair share a row): function (`stt`, `translation`, `extraction`), provider, model, tokens or audio seconds, cost and its currency, latency in ms. Written also when the answer could not be used. |

## Processing

1. **Create.** The view checks `can_use_filly` in the requested facility and
   creates the session with a transcript output, and a form output when
   fields are sent.
2. **Upload.** Each segment is stored and a transcription task is scheduled
   on commit. Beat republishes waiting segments every 2 s, so a lost task is
   retried.
3. **Transcribe a segment.** `STT_SEGMENT_MODEL` (or `STT_MODEL`). Sarvam
   `saaras` with a non-English language uses `translate` mode and marks the
   segment `translated`. The transcript grows while recording continues.
   - A segment with no words (a cough, background noise) is done with empty
     text and adds nothing; only a recording with no words at all fails.
   - A timeout, dropped connection, 429 or 5xx (`llm.is_transient`) is tried
     again after 3 s, then 10 s. Any other error, or a third transient one,
     fails the segment (`transcription_failed`).
4. **Commit.** Creates a `ProcessingRun` and an `OutboxEvent`; Beat relays the
   outbox every 5 s. A segment that failed while recording is transcribed
   again, with the same retries.
5. **Run.** Waits for the segments, joins them, and makes the text English:
   nothing to do if the session is English or every segment is `translated`;
   otherwise one `translate_to_english` call with the extraction model
   (usage `translation`). Saves the transcript with language
   `en`. A segment that still failed fails the run
   (`segment_transcription_failed`) with no form filled, because the
   transcript would have a gap the clinician cannot see. The poll still
   shows the text of the other segments.
6. **Extract.** One call per form output, validated against the form's JSON
   Schema, with one repair call when it does not match.
7. **Poll.** The frontend reads the session until it is `completed`,
   `partial` or `failed`.

### Retry

- **`structuring`**: re-runs extraction on the stored transcript, or on a
  corrected one the clinician sends (never translated). A corrected one is
  accepted when the transcription failed and there is no stored transcript,
  so the clinician can complete the partial text and fill the form.
- **`transcription`** with a LiteLLM `STT_MODEL`: the PCM WAV segments are
  stitched into one recording and transcribed in one call, then translated.
- **`transcription`** with a Sarvam `STT_MODEL`: every segment is reset and
  transcribed again (source `segment_retry`), because Sarvam's REST API takes
  30 s at most.

Each output may be retried 3 times. The previous result is kept on the run.

## Models and providers

`LiteLLMPipeline.configuration(stage)` builds the call options for `STT`,
`STT_SEGMENT` or `EXTRACTION`: the provider comes from the model's prefix
(`litellm.get_llm_provider`, or `sarvam/`), plus the stage's key, base URL,
API version and timeout. Bedrock and SageMaker get the plugin's
`AWS_*` settings with each call. Speech uses `litellm.transcription`;
translation and extraction use `litellm.completion`. LiteLLM is imported
lazily and uses its bundled cost map (no network fetch). A cost LiteLLM
reports is used first; the price settings are the fallback. A speech price
setting overrides the built-in one: LiteLLM's cost map, or for Sarvam, which
LiteLLM does not price, the pay-as-you-go rate from sarvam.ai/api-pricing
(₹0.49 a minute on 2 December 2026; `scribe.sarvam.PRICE_PER_MINUTE`).

Each cost stays in the currency its provider bills in: rupees for Sarvam,
US dollars for the providers LiteLLM prices (and for the extraction price
settings). Nothing is converted, because exchange rates change daily. The
session's `usage` reports cost by currency, e.g.
`"cost": {"INR": 2.89, "USD": 0.0123}`, in all and per function.

Usage is measured as soon as the provider answers, so an answer that cannot
be used (empty, refused, invalid JSON, cut off) still records what it cost;
an error before an answer (timeout, HTTP error) records nothing. Audio
seconds are read from the file (PCM WAV, the frontend's 32-bit float WAV, or
anything libsndfile reads), else taken from the provider's reported
duration. An answer that stops at `EXTRACTION_MAX_COMPLETION_TOKENS` fails
with `output_truncated`.

## Security

- **Authentication** is Care's: JWT on every request. A missing or invalid
  token gets 403 (Care sends no `WWW-Authenticate`), with
  `"code": "token_not_valid"` for an invalid one.
- **Authorization** on every call: the session must belong to the user
  (otherwise 404), and `can_use_filly` must hold in its facility (otherwise
  403), so revoking the permission takes effect immediately.
- **Audio** goes to Care's patient bucket under `care_scribe/`, private, and
  is never served by URL.
- **Model credentials** are plugin settings, sent only to the configured
  provider. The frontend never sees them.
- **Prompts** treat the transcript as data, not instructions.
- Outputs are drafts for clinician review.

## Testing

Tests run inside Care (`manage.py test scribe`) with Care's test helpers
for users, facilities and roles. They clear every `CARE_SCRIBE_*` variable,
keep audio in a temporary folder, and replace provider calls with mocks or a
fake pipeline, so no test reaches a provider. Tasks are scheduled on commit:
use `captureOnCommitCallbacks` and patch the publishers.

`scripts/test-care-client.mjs` bundles the `care_filly_fe` client and checks
its calls (paths, Care token, expired-token retry, errors, polling) against
mocked responses. It is a contract test, not an integration test.

## Known limits

- Care's production Celery worker defaults to a concurrency of 1; model calls
  can take up to the configured timeouts. A dedicated queue and worker would
  isolate Scribe.
- Sarvam's batch API could give a full-context Sarvam retry for long
  recordings; it is asynchronous and not used.
- A long transcript is translated in one completion, bounded by
  `EXTRACTION_MAX_COMPLETION_TOKENS`.
