# Technical Overview

## Architecture

```mermaid
flowchart LR
    FE[CARE frontend] -->|CARE bearer| API
    FE -->|scoped mss_ token| API
    API[Django + DRF - WSGI] --> PG[(PostgreSQL 17)]
    API --> ST[(Private audio storage)]
    API -->|on_commit| RQ[(Redis broker)]
    BEAT[Celery Beat] --> RQ
    RQ --> W[Celery worker]
    W --> PG
    W --> ST
    W --> P[LiteLLM / Sarvam / OpenAI-compatible providers]
    API -->|verify identity + permission| CARE[CARE core API]
```

HTTP is WSGI only — Django `runserver` locally, Gunicorn in the image. There are no WebSockets or ASGI. Celery runs background work independently.

**Stack:** Python 3.13, Django 6.0, DRF 3.16, Celery 5.6, PostgreSQL 17, Redis 8, LiteLLM 1.102, django-storages, httpx, jsonschema, soundfile.

## Apps

| App | Responsibility |
| --- | --- |
| `scribe.core` | Private storage backend, `/up` liveness, infrastructure probe task |
| `scribe.sessions` | Sessions, audio, transcripts, outputs, processing runs, CARE binding and authentication, scoped session tokens |
| `scribe.accounts` | Retired. Holds only the migrations that drop the old account and API-token tables; remove once every database has applied them |

Scribe serves only CARE. There are no tenant accounts or account API keys: each session is owned by the CARE user, facility, and CARE instance recorded in its `CareSession`.

## Data model

| Name | Type | Description |
| --- | --- | --- |
| `Session` | Root entity | One recording workflow: `status`, `mode`, `modality`, `language`, transcription source, timestamps, 24h expiry. |
| `CareSession` | One-to-one → `Session` | CARE binding. UUID primary key is the public CARE session ID; stores CARE URL, user UUID, facility UUID. |
| `AudioPart` | Abstract base | Shared audio fields: bytes, filename, MIME type, size, digest, timestamp. |
| `AudioChunk` | FK → `Session`, extends `AudioPart` | Replaceable byte chunk, unique `(session, seq)`, plus `final`. |
| `AudioSegment` | FK → `Session`, extends `AudioPart` | Independently transcribed segment, unique `(session, seq)`, plus status, text/language, error code, attempts, lease fields, `available_at`, delivery count. |
| `FullRecording` | One-to-one → `Session` | Assembled WAV for whole-recording reprocessing, plus source digest. |
| `Transcript` | One-to-one → `Session` | Transcript text, language, `edited` flag. |
| `Output` | FK → `Session` | Requested artifact: type, declaration JSON, status, attempts, result, errors. |
| `ProcessingRun` | FK → `Session` | One processing attempt: run number, status, lease, attempts, error, optional `previous_result`. Constraints enforce unique run numbers and one active run per session. |
| `OutboxEvent` | One-to-one → `ProcessingRun` | Durable dispatch record: dispatch timing and delivery count. |
| `UsageEvent` | Optional FK → `ProcessingRun` | Provider usage: function, provider, model, token/audio counts, cost. |

## Processing flow

1. **Create** — CARE validates the caller's identity and facility permission; Scribe creates the session, a transcript output, an optional inline form output, and a short-lived scoped token.
2. **Upload** — each segment's original bytes are persisted and a transcription job is scheduled `on_commit`. Beat republishes eligible segments every 2s, so a lost job is retried.
3. **Transcribe** — workers transcribe segments independently and store ordered text, so the transcript grows while recording continues.
4. **Commit** — creates a `ProcessingRun` and a durable `OutboxEvent`. Beat relays the outbox every 5s.
5. **Run** — the worker waits for segments to settle, or transcribes an assembled audio source; it persists the transcript, then sends it to extraction once per form/note output.
6. **Validate** — structured output is validated against a generated JSON Schema; invalid output gets exactly one bounded repair call.
7. **Poll** — the client reads session detail for transcript, segment, output, and usage state.

Run leases protect concurrent writes and enable recovery after worker loss. Usage recording is best-effort. A full-recording retry archives the previous serialized result and assembles retained PCM WAV segments before reprocessing everything.

## API

All routes are WSGI HTTP; there are no WebSocket endpoints.

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| GET/HEAD | `/up` | none | Liveness |
| GET/HEAD | `/api/v1/healthz` | none | Availability check for the CARE plugin; returns `{"ok": true}` and, unlike `/up`, sends CORS headers |
| POST | `/api/v1/scribe/sessions` | CARE bearer | Create CARE-bound session + scoped token |
| POST | `/api/v1/scribe/sessions/{session_id}/token` | CARE bearer | Re-validate binding and mint a fresh scoped token |
| GET | `/api/v1/scribe_sessions/{session_id}` | scoped `mss_` | Session, transcript, segments, outputs, usage |
| POST | `/api/v1/scribe_sessions/{session_id}/audio/segments` | scoped `mss_` | Multipart upload (`segment`, `seq`, optional `final`) |
| POST | `/api/v1/scribe_sessions/{session_id}/commit` | scoped `mss_` | Start processing |
| POST | `/api/v1/scribe_sessions/{session_id}/retry` | scoped `mss_` | Retry transcription or structuring |

`{session_id}` is the `CareSession` UUID on `/scribe/sessions/…` routes and the numeric `Session` ID on `/scribe_sessions/…` routes. Create returns `session_id` (UUID binding), `medispeak_session_id` (numeric), `expires_at`, `token`, and `token_expires_at`.

DRF defaults to `IsAuthenticated` with no default authentication class; every view picks CARE or scoped-token authentication explicitly.

## Authentication

- **CARE bearer** — forwarded only to `CARE_API_URL`, calling `/api/v1/users/getcurrentuser/` for identity and `/api/v1/facility/{facility_id}/` for permissions. Redirects are not followed, the timeout is 10s, Scribe tokens are rejected on these routes, and CARE access tokens are never stored. Missing configuration or access fails closed.
- **Scoped `mss_` token** — signed, bound to one session, valid up to 15 minutes or session expiry, whichever is sooner. Used for upload, commit, poll, and retry, so recording never waits on a CARE round trip. It is minted only after CARE checks, and refreshed only for the same CARE user and instance after `can_use_filly` is checked again, so revoking that permission in CARE cuts access within 15 minutes.

## Background jobs

All tasks use the default Celery queue.

| Task | Trigger | Purpose |
| --- | --- | --- |
| `scribe.sessions.tasks.transcribe_segment` | on commit hook / relay | Transcribe one segment |
| `scribe.sessions.tasks.relay_segments` | Beat, every 2s | Republish eligible segment work |
| `scribe.sessions.tasks.process_session_run` | outbox relay | Execute a processing run |
| `scribe.sessions.tasks.relay_outbox` | Beat, every 5s | Dispatch pending or recoverable run events |
| `scribe.core.tasks.infrastructure_probe` | `check_infrastructure` | Verify DB and shared storage from a real worker |

Run tasks use late acknowledgement and reject-on-worker-lost, so interrupted work is redelivered.

## Storage and security

- Audio is private. `PrivateFileSystemStorage` refuses to generate URLs; S3/MinIO buckets must stay private and are accessed server-side only.
- Deployment settings enforce HTTPS redirect, secure cookies, HSTS (1 year), `nosniff`, and `X_FRAME_OPTIONS = DENY`.
- Outputs are drafts for clinician review, not clinical decisions. Do not run smoke tests or provider checks against patient data.

## Testing

`make test` runs the Django test runner under `config.settings.test`. Provider transport is mocked; there is no live-credential end-to-end test in CI. `scripts/test-care-client.mjs` bundles the sibling `care_filly_fe` API client and asserts the CARE create, 401-refresh, upload, commit, retry, and poll contracts against mocked responses — it is a client contract test, not a live integration test.

Notes for writing tests: segment and run jobs are dispatched via `transaction.on_commit`, so `TransactionTestCase` cases must mock the Celery publishers and `TestCase` cases should use `captureOnCommitCallbacks(execute=True)` with mocked publishers.
