# Scribe Backend

Python backend foundation for a Medispeak-compatible transcription and extraction service.
Uses CARE-style Django settings, Pipenv, Celery, PostgreSQL, Ruff, Docker Compose,
and Django's test runner. Python 3.13 is required; Docker supplies it independently
of the host Python version.

## Status

Phase 1 provides configuration, private storage, database, worker, health checks,
tests, and CI. Phase 2 adds account/session credentials, the batch session API,
whole-file audio attachments, idempotency, and durable processing with recovery.
Django admin now also manages accounts and can disable or expire API tokens.

Phase 3 adds OpenAI-compatible transcription and extraction adapters, inline
form/note schemas, local validation, and one bounded repair attempt. With provider
credentials configured, committed audio is sent to the STT endpoint and the shared
transcript is sent to extraction once per form/note (twice if repair is needed).
Missing or invalid stage configuration produces `pipeline_not_configured`; runtime
never substitutes simulated clinical results. Tests mock provider transport.

The HTTP application uses WSGI only: Django runserver locally and Gunicorn in
the production image. Celery executes background jobs independently of the HTTP
server interface. The planned upload/commit/poll workflow does not require ASGI.
Revisit ASGI if WebSockets or async streaming become explicit requirements.

The compatibility references remain in the parent directory:

- [Implementation guide](../medispeak-python-implementation-guide.md)
- [Public v2 contract](../medispeak-v2.openapi.json)

## Local Startup

Requires Docker with Compose v2.24 or newer and Make. Run from this directory:

```sh
make up
make smoke
```

No provider credentials or `.env` file are needed for foundation checks.
Health endpoint: http://localhost:8001/up. It reports application liveness, not
dependency readiness. `make smoke` checks PostgreSQL, Redis, a real Celery worker,
and shared storage by writing synthetic bytes and verifying their digest in the
worker. It deletes that probe object afterward.

The infrastructure smoke command does not call model APIs. Its legacy session-job
probe runs only when the explicitly unconfigured pipeline is selected, not with
the Phase 3 adapter. Provider processing is covered by mocked HTTP and PostgreSQL
worker tests; a credentialed end-to-end provider check is still required. Run
smoke in a local/test environment, not against patient data.

Services use a dedicated `scribe-be` Compose project. Default loopback ports are
8001 (API), 5434 (PostgreSQL), and 6381 (Redis), avoiding CARE's defaults. Override
`SCRIBE_PORT`, `POSTGRES_PORT`, or `REDIS_PORT` in `.env` or the shell if occupied.
The migration service runs before the API, worker, and scheduler start. One Celery
Beat scheduler periodically dispatches the outbox relay; it must stay running for
automatic processing and recovery. The scheduler has no readiness probe yet.

```sh
make test
make lint
make checkmigration
make test-coverage
make logs
make down
```

`make down` retains database, Redis, and audio volumes. Do not use `down -v` unless
you intend to permanently delete local data. `make format` applies Ruff fixes and
formatting. Run a test subset with `make test path=scribe.core`.

## Configuration

`.env.example` lists supported settings. An optional gitignored `.env` is loaded by
Compose. For native development, install Python 3.13 and Pipenv, run
`pipenv sync --dev`, and enable `DJANGO_READ_DOT_ENV_FILE=true` when running Django
commands. Native processes also need reachable PostgreSQL and Redis; container
hostnames `db` and `redis` are not host-machine addresses.

Initial model configuration:

| Stage      | Provider interface | Base URL                       | Model               |
| ---------- | ------------------ | ------------------------------ | ------------------- |
| STT        | OpenAI-compatible  | https://api.groq.com/openai/v1 | whisper-large-v3    |
| Extraction | OpenAI-compatible  | https://api.groq.com/openai/v1 | openai/gpt-oss-120b |

Use `GROQ_API_KEY` as a shared default. `STT_API_KEY` and `EXTRACTION_API_KEY`
override it independently when defined. Provider kind, base URL, model, and timeout
are independently configurable per stage. Never put credentials in browser code,
source control, task arguments, or logs. Only the `openai_compatible` protocol is
implemented; changing a model name does not establish endpoint compatibility.
Local disk storage does not mean local inference: configured providers receive
audio/transcripts. Use synthetic test recordings and review provider data policies.

Create a local `.env` from the example and enter `GROQ_API_KEY` privately, then
run `make up` to recreate API/worker/scheduler with the new environment. A plain
container restart does not reload changed Compose environment values. Never put
provider keys into the frontend. Use the sibling Scribe Workbench to create,
upload, commit, and inspect a synthetic recording. Without keys, startup and
infrastructure checks work but processing fails explicitly.

### Provider And Validation Contract

- STT posts original file bytes to `/audio/transcriptions` using `verbose_json`.
  `auto` omits the language parameter; explicit hints are forwarded. Nonempty
  transcription text is required. No conversion, diarization, or duration probe
  is introduced; unsupported/corrupt media can fail at the provider.
- Extraction posts to `/chat/completions` with non-streaming JSON Schema strict
  output by default. Set `EXTRACTION_RESPONSE_FORMAT=json_object` for endpoints
  supporting JSON mode but not strict schemas. The schema is also in the prompt;
  local validation remains authoritative. `EXTRACTION_MAX_COMPLETION_TOKENS`
  defaults to 4096 and must accommodate reasoning plus output on reasoning models.
- Form fields support nullable strings, numbers, booleans, single-select and
  multi-select values. Model schemas require every field with null for unknown;
  local schemas accept omitted fields, matching Medispeak's core contract.
  Numeric bounds are model description hints and actual local constraints.
  Extra keys, wrong types/enums/bounds, and malformed embedded JSON are invalid.
- Notes return `{ "note": string-or-null }`; `template_ref` is account-supplied
  note-format prompt text, not a saved-template lookup. Context is attached by
  matching field key. Prompts instruct factual extraction and distinguish unknown
  from false; they do not guarantee clinical correctness or prevent all injection.
- A parsed object failing validation gets exactly one repair call. A second
  invalid object is retained as a partial output with value-free validation errors.
  Refusals, truncation, malformed/non-object JSON, duplicate keys and nonfinite
  numbers fail the output. Both initial and repair completions must finish normally.
- HTTP errors/timeouts are not automatically retried, and redirects are rejected.
  There is no provider fallback. User recommit and worker crash recovery can make
  new calls. HTTPX timeouts bound individual network operations, not the absolute
  wall-clock duration of a slow-drip response; lease ownership still guards writes.
  Use an upstream wall-clock deadline before production deployment.
- Provider response bodies and transcript content are not logged by the adapter.
  The worker records generic stage errors and exception class names. Usage fields
  remain zero placeholders, not actual token counts, durations, or charges.

Groq model availability, account limits, codec acceptance, and extraction behavior
still require a live credentialed check. No live provider request was used in the
automated verification for this phase.

## Audio Storage

`STORAGE_SERVICE=local` is the default, matching Medispeak's default storage
selection. The API, migration service, and worker share the persistent
`scribe-be_audio-data` volume at `/app/storage`. Native development defaults to
this project's `storage/` directory instead; it is not the Docker volume.
Stored bytes are unchanged. Local storage does not generate public URLs, and no
media-serving route is installed. There is no automatic audio purge job.

`STORAGE_SERVICE=amazon` or `minio` selects private S3-compatible storage via
django-storages. Set `S3_BUCKET`, optionally `S3_REGION` and `S3_ENDPOINT_URL`.
Use standard AWS SDK credentials or a workload role; MinIO uses path-style
addressing. S3 configuration is available but has not been tested against a live
bucket. Signed URL generation must only be invoked after authorization when a
download endpoint is implemented.

Whole-file uploads now persist original bytes, filename, normalized content type,
and byte size in private storage with opaque keys. The combined whole-file limit
is 25 MiB. Multiple attachments remain stored; processing reads the first one,
matching Medispeak. It does not concatenate independent files or transcode them.
Workers use a temporary file with the original extension (or a MIME-derived
extension), then remove that temporary copy. Original attachments remain stored.
Ordinary database errors during upload trigger removal of the new blob. A process
crash during storage/DB coordination can still leave an orphan; a general orphan
sweeper and audited purge lifecycle are not implemented.

The 24-hour upload/commit expiry does not delete audio or prevent account-side
reads. MIME allowlisting checks the declared type; media decoding and duration
validation require the provider/media phase. Byte chunks, standalone segments,
assembled chunk recordings, playback/download, and full retention/deletion
compatibility remain later work. Do not treat this as complete storage parity yet.

## Phase 2 API

All paths below are relative to `/api/v2`, without a trailing slash.

| Method | Path                           | Behavior                                      |
| ------ | ------------------------------ | --------------------------------------------- |
| POST   | `/scribe_sessions`             | Create a session and output declarations; 201 |
| GET    | `/scribe_sessions`             | Account-only list, newest first, limit/offset |
| GET    | `/scribe_sessions/{id}`        | Read progress and outputs; 200/202/206        |
| POST   | `/scribe_sessions/{id}/audio`  | Multipart field `audio`; store only; 200      |
| POST   | `/scribe_sessions/{id}/commit` | Atomically create a run and outbox event; 202 |
| POST   | `/scribe_sessions/{id}/tokens` | Mint a short-lived browser credential; 201    |

Create accepts transcript outputs, inline form fields, and note prompt text. Field
keys must be unique; select fields need enum options. Saved page references,
document modality, and nonempty callbacks currently receive explicit 422 errors
because those features are not available. Invalid enum values are rejected rather
than reproducing Rails' permissive coercions.

Account tokens start with `msk_live_`, are generated randomly, and are stored only
as SHA-256 digests. Disabled/expired tokens and disabled accounts are refused.
Provision a local account and capture the reveal-once credential in your own
terminal without printing it:

```sh
export MSK_TOKEN="$(docker compose exec -T backend python manage.py issue_api_token --new-account 'Local Clinic')"
```

Use `--account-id ID` instead to issue a token for an existing active account.
Treat shell environment access and terminal history as sensitive. No account or
token is auto-provisioned at startup. Send `Authorization: Bearer <token>`.

Browser tokens start with `mss_`, are restricted to one session, and last at most
15 minutes, capped at session expiry. They can read, upload, and commit that
session but cannot create/list sessions or mint tokens. Django signing is used,
not Rails MessageVerifier encoding; old Rails browser tokens are not accepted.
Account token revocation does not revoke already-minted browser tokens; they
expire independently, while disabling the account blocks both credential classes.
Missing/invalid credentials produce an empty 401 body; foreign sessions return 404.

Example session declaration:

```json
{
    "modality": "audio",
    "outputs": [
        { "type": "transcript" },
        {
            "type": "form",
            "fields": [
                {
                    "key": "complaint",
                    "type": "string",
                    "description": "Explicit presenting complaint"
                }
            ]
        }
    ]
}
```

`Idempotency-Key` applies to account-token create and commit calls. Create hashes
the exact request bytes: whitespace changes cause a conflict with a reused key.
The replay response is persisted in the same transaction as its application
writes. Concurrent in-progress requests return 409. Session-token requests ignore
the header, matching Medispeak. Keys expire after 24 hours; expired sessions cannot
replay a commit. Recommit of failed/partial sessions creates a new internal run
and reuses successful outputs and any existing transcript. It is distinct from
the explicit `/retry` endpoint, which is not implemented yet.

## Durable Processing

Commit locks the session, checks state/source/expiry, and atomically persists
`processing`, a uniquely numbered run, and its outbox event in PostgreSQL. No
broker or model call runs inside the commit request. Two racing commits cannot
create two active runs. Upload size checks and attachment writes hold the same
session lock to serialize against commit and other uploads.

The scheduler requests outbox delivery every five seconds. Dispatch reservations
last 30 seconds; failed publication becomes eligible after five seconds. Unclaimed
deliveries remain eligible for redelivery, and expired worker leases can be
reclaimed. Workers renew ownership between stages; the lease is derived from
four times the larger configured model timeout plus 60 seconds (540 seconds with
the defaults). Each output makes at most two extraction requests; HTTP timeouts
are per network operation rather than a hard total deadline.
Three processing attempts per run are allowed; a subsequent recovery claim
finishes unfinished outputs with `worker_retry_exhausted` instead of calling a
provider again. This is separate from future user-requested retry limits.

No database lock is held during provider execution. Writes require current lease
ownership, so a stale worker cannot replace a newer result. Completed duplicate
jobs are no-ops. A persisted transcript is shared; transcript echoes precede
sequential form/note processing. Output failures are isolated, and status rolls up
to completed, partial, or failed. Successful outputs survive recommit.

The worker and real adapter path are verified using test-only synthetic responses.
Unconfigured stages report `pipeline_not_configured` without making requests.
Per-session usage fields are zero-valued placeholders, not measured usage or
prices. No rate limits, quotas, credit admission, accounting, model fallback,
or clinical accuracy claims are implemented.
Internal run recovery is tested; it is not exactly-once external model execution.

## Verification

The suite includes 42 Django tests on PostgreSQL covering authentication, token
scope/expiry, idempotency, upload bytes/limits/rollback, session status codes,
duplicate tasks, outbox publication failure, stale leases, transcript reuse,
output isolation, and atomic finalization. Threaded transaction tests exercise
concurrent commits, uploads, and idempotency claims using separate DB connections.
Provider tests additionally cover endpoint/credential separation, multipart bytes,
schemas, repair limits, refusal/truncation, HTTP errors, sanitized persistence,
and transcript reuse. Test settings clear real provider keys; transport fixtures
use only synthetic credentials and responses.
`make smoke` uses real Redis/Celery processes; unit tests do not contact providers.
Run `make test-coverage`, `make lint`, and `make checkmigration` for the CI gates.

## Deployment Boundary

The provided Compose stack is local development only: it uses development
credentials, source mounts, Django runserver, and `config.settings.local`.
Do not expose it to the public internet.

At setup, the editor's image scanner reported 5 critical and 13 high findings
for `python:3.13-slim`. Docker Scout required authentication, so the report could
not be independently inspected or resolved. Review and remediate the image
findings before deployment; passing application tests does not clear them.

The Dockerfile has a `production` target with Gunicorn and production settings:

```sh
docker build --target production -f docker/Dockerfile -t scribe-be:production .
```

Deployment requires `DJANGO_SECRET_KEY`, `DJANGO_ALLOWED_HOSTS`, database/broker
URLs, storage configuration, migrations, separately launched Celery worker and scheduler,
and HTTPS termination. SSL redirect and secure cookies are enabled. Configure
trusted proxy handling for the actual deployment; forwarded headers are not
trusted by default. Admin static assets need collection and reverse-proxy serving.
API and worker instances must access the same durable storage. Multiple hosts
require shared storage or S3, not unrelated local disks.

Live provider acceptance, production observability/load testing, and full Medispeak API
compatibility remain later phases. The database outbox enables eventual recovery
when the broker returns; Redis AOF alone does not guarantee that boundary or
exactly-once execution. This is not a production-ready Medispeak replacement yet.
