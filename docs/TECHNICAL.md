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
tasks in Care's Celery worker (or a worker reading `CELERY_QUEUE`), and its
relays are registered with Care's Celery Beat (`tasks.py`,
`on_after_finalize`).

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
| `full_recording.py` | Stitching segments into one WAV for a retry, in a temporary file |
| `llm.py` | LiteLLM pipeline: speech, translation, extraction, usage |
| `sarvam.py` | Sarvam speech-to-text REST client |
| `schema.py` | JSON Schema for a form's fields |
| `storage.py` | Lazy S3 storage on Care's patient bucket |
| `languages.py` | `LANGUAGES`: session check, and the copy into Filly's plug config after `migrate` |
| `usage.py` | Usage events and costs |
| `retention.py` | `AUDIO_RETENTION_DAYS`: deleting old audio files |
| `tasks.py` | Celery tasks and periodic relays |

## Data model

Scribe keeps its state in seven tables in Care's database, named
`care_scribe_<model>` after the package (the app is `scribe`). None has a
foreign key into Care: the user and the facility are kept by their Care
`external_id`. Every other table belongs to a session.

```mermaid
erDiagram
    SESSION ||--o{ AUDIO_SEGMENT : "recorded as"
    SESSION ||--o| TRANSCRIPT : "ends with"
    SESSION ||--|{ OUTPUT : "asks for"
    SESSION ||--o{ PROCESSING_RUN : "processed by"
    PROCESSING_RUN ||--|| OUTBOX_EVENT : "sent by"
    SESSION ||--o{ USAGE_EVENT : "billed in"
    PROCESSING_RUN |o--o{ USAGE_EVENT : "made"
```

| Table | One row per | Purpose |
| --- | --- | --- |
| `session` | recording | Who recorded it, where, in which language, and how far processing got |
| `audio_segment` | uploaded segment (25 s at most) | The audio and its text, so the transcript grows while recording and one bad segment can be retried alone. The only stored copy of the audio |
| `transcript` | session, at most | The final English text the forms are filled from |
| `output` | result the session must produce | The transcript or the filled form that the frontend reads |
| `processing_run` | commit or retry | One attempt at producing the outputs, held by one worker at a time |
| `outbox_event` | run | Makes sure the run's Celery task is sent, even if Redis was down |
| `usage_event` | paid model call | What each call cost, for the session's `usage` and for reporting |

### `session`

One per recording, created when Filly starts recording. Only `external_id`
leaves the API.

- `user_external_id`, `facility_external_id`: who recorded it, and where.
  Every request checks both: the session must be the user's, and the user
  must hold `can_use_filly` in that facility.
- `status`: `created`, then `uploading` (first segment), then `processing`
  (commit or retry), then `completed` (every output succeeded), `partial`
  (some did) or `failed` (none did). A retry puts a finished session back in
  `processing`. `expired` is defined but never set.
- `mode`: `consultation` or `dictation`, as Filly sends it.
- `modality`: `pending` until audio arrives, then `audio`.
- `language`: the spoken language picked in Filly (e.g. `ml`), empty when
  unknown. The transcript is English whatever it is.
- `transcription_source`: where the text comes from. `automatic` is the
  segments as recorded, `segment_retry` a Sarvam transcription retry (every
  segment again), `full_recording` a LiteLLM transcription retry of the
  segments stitched into one WAV (see [Retry](#retry); the WAV is not kept).
- `expires_at`: 24 h after creation. After it, uploading and committing are
  refused (410 `session_expired`); reading and retrying still work.
- `audio_deleted_at`: when [retention](#retention) deleted the audio files.

### `audio_segment`

One per segment Filly uploads while recording, unique by `(session, seq)`.

- `data`: the file, in Care's patient bucket under `care_scribe/` with a
  random name, emptied when [retention](#retention) deletes it; `filename`,
  `content_type`, `byte_size`.
- `seq`: the segment's position, from 0. `digest` (SHA-256 of the file)
  makes a repeated upload of the same segment a no-op; a different file for
  the same `seq` replaces it.
- `status`: `pending`, then `transcribing`, then `done` or `failed`. `text`
  is its transcription, empty for a cough or noise. `translated` is true when
  speech-to-text already returned English (Sarvam's translate mode, or English
  speech), so the run does not translate it again. `error_code` says why it
  failed.
- `attempts`: transcription attempts, 3 at most.
- `lease_token`, `lease_expires_at`: the worker transcribing it. A lease that
  runs out (the worker died) lets the segment be handed out again.
- `available_at`: when the segment relay may next send it: 3 s or 10 s after
  a transient error, and 30 s after each send, so a lost task is sent again.
  `deliveries` counts the sends.

### `transcript`

At most one per session: the final English text (`language` is always `en`)
the forms are filled from. The run writes it after joining the segments and
translating them when needed. `edited` is true when the clinician sent a
corrected transcript with a structuring retry; that text is used as sent,
never translated. A transcription retry deletes it, and the run writes a new
one.

### `output`

One per result the session must produce: a `transcript` output and a `form`
output for Filly's fields. This is what the frontend reads.

- `declaration`: for a form, Filly's fields, from which the extraction's JSON
  Schema is built.
- `status`: `pending`, then `success`, `partial` (the answer still did not
  match the schema after the repair) or `failure`.
- `result`: for the transcript `{"text", "language"}`; for a form, the values
  Filly turns into answers. `errors`: what did not validate, or why it
  failed.
- `attempt`: how many retries it has had. A fourth is refused (429
  `retry_limit_exceeded`).

### `processing_run`

One per commit and per retry: one attempt at turning the segments into the
transcript and the outputs. A constraint allows only one `pending` or
`running` run per session, so two workers never process the same session.

- `number`: 1, 2, … within the session.
- `status`: `pending`, then `running` (a worker holds it), then `finished`. A
  run that finds segments still being transcribed goes back to `pending`, and
  is woken when they are done.
- `lease_token`, `lease_expires_at`: the worker holding it, renewed between
  outputs. A worker writes only while it holds the lease. A lease lasts twice
  the longest model timeout plus 60 s; when it runs out (the worker died),
  the outbox relay sends the run again.
- `attempts`: how many times a worker took it; waiting for segments does not
  count. A fourth take fails the run (`worker_retry_exhausted`).
- `error_code`: why it ended badly (e.g. `segment_transcription_failed`);
  `finished_at`.
- `previous_result`: for a retry, the session as the API showed it before, so
  the earlier answer is kept.

### `outbox_event`

One per run, written in the same transaction. The run's Celery task is sent
when that transaction commits; if Redis is down then, or the task is lost,
Beat's outbox relay (every 5 s) sends it again for any event whose run is
still `pending`, or `running` with an expired lease. `available_at` spaces
the sends (30 s after each, 5 s after a failed publish), `deliveries` counts
them, and `last_published_at` is the last one that succeeded.

### `usage_event`

One per paid model call, and only ever added to. A retry and an answer that
could not be used (empty, refused, invalid JSON, cut off) each get a row; an
extraction and its repair share one.

- `function`: `stt`, `translation` or `extraction`; `provider`, `model`.
- `input_tokens`, `output_tokens` for text models; `audio_seconds` for
  speech.
- `cost`, in `currency`: the provider's own, `INR` for Sarvam and `USD` for
  the others. Costs are never converted, so totals are kept per currency.
- `latency_ms`: how long the provider took to answer; empty on rows from
  before it was recorded.
- `run`: the run that made the call; empty for segment transcriptions, which
  belong to no run.

The session's `usage` in the API adds up its rows by currency, in all and per
function. Across sessions, query the table; for example, cost per facility:

```sql
SELECT s.facility_external_id, u.currency, sum(u.cost)
FROM care_scribe_usage_event u
JOIN care_scribe_session s ON s.id = u.session_id
GROUP BY 1, 2;
```

### Retention

The segments are the only audio stored. With `AUDIO_RETENTION_DAYS` set, a
Beat task deletes a session's segment files once the session is that many
days old (counted from `created_at`), every day at midnight in Care's Celery
timezone (`retention.py`):

- Only the files go. The session, its segments (status and text), transcript,
  outputs, runs and usage are kept; `audio_segment.data` is emptied and
  `session.audio_deleted_at` set.
- A session with a run in progress is skipped until a later day.
- A file is deleted before its reference is cleared, under the session's
  lock. If the bucket refuses, the session keeps its references and is tried
  again the next day.
- Afterwards a transcription retry is refused (410 `audio_deleted`); a
  structuring retry still works on the stored transcript.

With `0` (the default), nothing is deleted: rows and audio stay for good, and
expiry only stops further uploads and commits.

## Processing

1. **Create.** The request must carry the open form's fields, at least one
   (otherwise 400, and nothing is created): a session exists to fill a form.
   The view checks `can_use_filly` in the requested facility and creates the
   session with a transcript output and a form output.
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
   Schema, with one repair call when it does not match. Providers without
   native structured outputs (Bedrock, for most models) take the schema as a
   tool definition and do not hold the answer to its enums or bounds, so each
   field's description also spells out its allowed values and bounds, and the
   repair request names every failing field with what it allows. Neither
   repeats a value from the answer. A form field the repair answer leaves out
   keeps the first answer's value.
7. **Poll.** The frontend reads the session until it is `completed`,
   `partial` or `failed`.

### Retry

- **`structuring`**: re-runs extraction on the stored transcript, or on a
  corrected one the clinician sends (never translated). A corrected one is
  accepted when the transcription failed and there is no stored transcript,
  so the clinician can complete the partial text and fill the form.
- **`transcription`** with a LiteLLM `STT_MODEL`: the PCM WAV segments are
  stitched into one recording in a temporary file on the worker, transcribed
  in one call, then translated. The file is deleted after the call and never
  stored; each retry stitches again. The run, the transcript and the call's
  usage are kept as for any run.
- **`transcription`** with a Sarvam `STT_MODEL`: every segment is reset and
  transcribed again (source `segment_retry`), because Sarvam's REST API takes
  30 s at most.

Each output may be retried 3 times. The previous result is kept on the run.
Once [retention](#retention) has deleted the audio, only `structuring` is
possible.

### Queue

Postgres holds the work: a Celery message carries only a row id and wakes a
worker. There are two tasks, `transcribe_segment` and `process_session_run`,
both `acks_late`.

- Each is sent when the transaction that created its work commits. If that
  send fails or the message is lost, Beat's relays send it again: segments
  every 2 s, runs (from `outbox_event`) every 5 s, for any row that is due and
  pending, or in progress with an expired lease.
- A worker claims a row under a lock and writes only while its lease holds,
  so a message delivered twice does no harm.
- Every task, the relays included, goes to Celery's default queue, which
  Care's worker reads, or to `CELERY_QUEUE` when it is set, so a worker of its
  own runs Scribe (see SETUP's Production notes).
- Beat also runs the [retention](#retention) cleanup every day at midnight.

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

- **Authentication** is Care's alone. The views set no authentication
  classes, so Care's REST framework defaults apply (its JWT, and its other
  configured methods); Filly sends the user's Care token. A missing or
  invalid token gets 403 (Care sends no `WWW-Authenticate`), with
  `"code": "token_not_valid"` for an invalid one.
- **Authorization** is Scribe's, on every call: the session must belong to
  the user (otherwise 404), and `can_use_filly` must hold in its facility
  (otherwise 403), so revoking the permission takes effect immediately.
- **Audio** goes to Care's patient bucket under `care_scribe/`, private, and
  is never served by URL. Only the uploaded segments are stored, and
  `AUDIO_RETENTION_DAYS` deletes them after that many days.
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
its calls with `FILLY_BACKEND=scribe` (paths, Care token, error envelope,
polling), and that without it the client keeps calling care_filly and
Medispeak, against mocked responses. It is a contract test, not an integration test.

## Known limits

- Without `CELERY_QUEUE`, Scribe shares Care's Celery worker, which defaults
  to a concurrency of 1 in production: a model call, up to its timeout, holds
  up other sessions and Care's own tasks.
- Sarvam's batch API could give a full-context Sarvam retry for long
  recordings; it is asynchronous and not used.
- A long transcript is translated in one completion, bounded by
  `EXTRACTION_MAX_COMPLETION_TOKENS`.
