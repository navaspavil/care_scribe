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

Phase 4 adds replaceable byte chunks, independently transcribed segments, growing
transcript polling, and source settlement at commit. The sibling frontend now
supports whole-file, byte-chunk and live-segment recording workflows.
An explicit full-recording retry now assembles retained PCM WAV segments on demand,
archives prior results, and regenerates the transcript and every output.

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

### CARE Integration Without care_filly

The CARE frontend plugin can now use Scribe for both session creation/token
refresh and audio processing. The `care_filly` Python plugin is not required for
new Scribe sessions. CARE core remains required for login, facility permissions,
preferences, patient/encounter data, and saving the reviewed form.

The request flow is:

1. The browser sends its existing CARE access token to Scribe's
   `POST /api/v1/scribe/sessions` route.
2. Scribe validates that token using CARE core's `users/getcurrentuser/` endpoint
   and reads the selected facility's permissions. The default required native
   permission is `can_create_encounter`; configure a different permission if
   your deployment's policy requires it. This replaces the plugin-only
   `can_use_filly` gate, not all CARE authorization.
3. Scribe creates its own session and stores a UUID binding to the CARE instance,
   user, and facility. The browser receives the existing `session_id`,
   `scribe_session_id`, `token`, and expiry response fields.
4. Segment uploads, commit, and polling go directly to Scribe using its scoped
   token. All APIs use `/api/v1`; no v2 or legacy service-name aliases are exposed. CARE-created
   sessions serialize output errors as strings for the existing client.
5. Token refresh at `POST /api/v1/scribe/sessions/{session_id}/token`
   revalidates the CARE user, ownership, facility permission, account, and expiry.
   CARE access tokens are forwarded only to the configured CARE origin and are
   not persisted. No Medispeak/Scribe account key belongs in frontend config.

Backend setup:

- Create a dedicated Account using Django admin or the Django shell and set
  `CARE_ACCOUNT_ID` to its numeric ID. No account API token is needed.
- Set `CARE_API_URL` to the trusted CARE core origin. In local macOS Docker,
  use `http://host.docker.internal:9000` when CARE listens on host port 9000.
  Use HTTPS for deployed CARE services.
- Set `CORS_ALLOWED_ORIGINS` to exact frontend origins, comma-separated. There
  is no wildcard or cookie credential allowance. Add any alternate dev port
  explicitly; ports and `localhost` versus `127.0.0.1` are distinct origins.
- Compose also reads optional gitignored `.env.care`, after `.env`. Use
  `docker compose up -d --build --wait` after configuring it. Native processes
  must receive these variables separately; `.env.care` is Compose-specific.
- Missing configuration, inactive accounts, unavailable CARE, invalid identity,
  or missing permissions fail closed. A deployment is scoped to one CARE
  instance/account; never let request data choose the trusted CARE URL.

Frontend setup (no changes to CARE host application logic):

- In `care_filly_fe/.env.local`, set `REACT_SCRIBE_API_URL=http://localhost:8001`.
  This is the origin, not an API path. Rebuild the plugin and run its preview
  server. Alternatively set runtime plugin config `SCRIBE_API_URL`; runtime
  config takes precedence and is resolved at call time.
- If overriding the backend permission, also set the same value using runtime
  `SCRIBE_REQUIRED_PERMISSION` or `REACT_SCRIBE_REQUIRED_PERMISSION` at build
  time. This only controls UI visibility; Scribe always enforces its own check.
- In `care_fe/.env.local`, keep `REACT_CARE_API_URL` pointing to CARE core and
  set `REACT_ENABLED_APPS="ohcnetwork/care_filly_fe@localhost:10122/assets/remoteEntry.js"`
  for the local plugin. Preserve other entries if other apps are enabled.
  Deployed plugin registration likewise needs the full remote-entry URL.
- Set `SCRIBE_API_URL` or `REACT_SCRIBE_API_URL` explicitly. The plugin no longer
  falls back to legacy services or `MEDISPEAK_API_URL` configuration.

Required client routes (no trailing slash):

| Method | Path                                                         | Credential          |
| ------ | ------------------------------------------------------------ | ------------------- |
| POST   | `/api/v1/scribe/sessions`                                    | CARE access token   |
| POST   | `/api/v1/scribe/sessions/{session_id}/token`                 | CARE access token   |
| POST   | `/api/v1/scribe_sessions/{scribe_session_id}/audio/segments` | Scribe scoped token |
| POST   | `/api/v1/scribe_sessions/{scribe_session_id}/commit`         | Scribe scoped token |
| GET    | `/api/v1/scribe_sessions/{scribe_session_id}`                | Scribe scoped token |
| POST   | `/api/v1/scribe_sessions/{scribe_session_id}/retry`          | Scribe scoped token |

`session_id` is the UUID ownership binding used for CARE token refresh;
`scribe_session_id` is the numeric processing session ID. Account-token creation,
listing, whole-file/chunk upload, audio status, and history remain available under
the v1 processing API described below.

Original audio storage remains unchanged. CARE's 32-bit IEEE-float WAV segments
are decoded with SoundFile and converted to 16-bit PCM only for the derived
full-recording retry file; uploaded segments are retained byte-for-byte. Invalid
or non-finite samples fail assembly rather than reaching the provider. For CARE
sessions only, the legacy `{"scope":"transcription"}` retry body is accepted
and invokes full-recording processing. The legacy edited-transcript/structuring
retry action is explicitly rejected with 422; clinical edits are never silently
discarded. The frontend's existing retry UI is otherwise unchanged.

This is a cutover for new sessions, not a migration of Medispeak audio, tokens,
history, or `care_filly` database rows. Keep the old service available if old
sessions must remain accessible. Removing `care_filly` from CARE's plugin
installation is a deployment operation; this change does not delete its data or
edit the CARE backend installation.

Verification commands, using synthetic data only:

```sh
docker compose exec -e EXTRACTION_MAX_COMPLETION_TOKENS=4096 backend python manage.py test --settings=config.settings.test
node --test scripts/test-care-client.mjs
```

The client contract test uses the sibling `care_filly_fe` source and its installed
esbuild dependency. Backend tests mock CARE HTTP responses and model providers;
a real logged-in workflow requires CARE core and configured provider credentials.

### Provider And Validation Contract

- STT posts original file bytes to `/audio/transcriptions` using `verbose_json`.
  `auto` omits the language parameter; explicit hints are forwarded. Nonempty
  transcription text is required. No conversion, diarization, or duration probe
  is introduced; unsupported/corrupt media can fail at the provider.
- Extraction posts to `/chat/completions` with non-streaming JSON Schema strict
  output by default. Set `EXTRACTION_RESPONSE_FORMAT=json_object` for endpoints
  supporting JSON mode but not strict schemas. In strict mode the schema is sent
  only through `response_format.json_schema`, not duplicated in the user message.
  JSON-object compatibility mode still embeds the schema in the prompt because
  that mode cannot carry it in response_format. Local validation remains
  authoritative. `EXTRACTION_MAX_COMPLETION_TOKENS`
  defaults to 4096 and must accommodate reasoning plus output on reasoning models.
- Form fields support nullable strings, numbers, booleans, single-select and
  multi-select values. Model schemas require every field with null for unknown;
  local schemas accept omitted fields, matching Medispeak's core contract.
  Descriptions follow Medispeak's builder: nonblank description, otherwise label
  (falling back to key), followed by `Minimum: ...`, `Maximum: ...` and nonblank
  `Context: ...`, joined with `; `. Numeric hints appear in both model and local
  descriptions; actual bounds are enforced locally. Single-select enum values
  are deduplicated in order before including null. Original declarations remain
  stored unchanged. Text context is appended verbatim; structured context values
  retain JSON rendering rather than Ruby's Hash/Array inspection syntax.
  Extra keys, wrong types/enums/bounds, and malformed embedded JSON are invalid.
- Notes return `{ "note": string-or-null }`; `template_ref` is account-supplied
  note-format prompt text, not a saved-template lookup. The synthetic note field
  uses `Clinical note` as its description. Strict-mode notes send a nonblank
  template_ref directly as the system prompt. Strict inline forms have no added
  system prompt, matching Medispeak: the user message is the transcript itself,
  and field descriptions supply extraction guidance through the schema. Place
  clinical extraction rules in those descriptions. JSON-object compatibility
  mode retains its general extraction policy. Descriptions are model guidance,
  not enforceable clinical rules; they do not override declared field types.
- A parsed object failing validation gets exactly one repair call. A second
  invalid object is retained as a partial output with value-free validation errors.
  Refusals, truncation, malformed/non-object JSON, duplicate keys and nonfinite
  numbers fail the output. Both initial and repair completions must finish normally.
- HTTP errors/timeouts are not automatically retried, and redirects are rejected.
  There is no provider fallback. User retry and worker crash recovery can make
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
validation remain future media hardening. Byte chunks and standalone segments are
stored separately; assembled chunk recordings persist as ordinary audio attachments.
Playback/download endpoints and full retention/deletion compatibility remain later
work. Do not treat this as complete storage parity yet.

## Session API

All paths below are relative to `/api/v1`, without a trailing slash.

| Method | Path                                   | Behavior                                              |
| ------ | -------------------------------------- | ----------------------------------------------------- |
| POST   | `/scribe_sessions`                     | Create a session and output declarations; 201         |
| GET    | `/scribe_sessions`                     | Account-only list, newest first, limit/offset         |
| GET    | `/scribe_sessions/{id}`                | Read progress and outputs; 200/202/206                |
| POST   | `/scribe_sessions/{id}/audio`          | Multipart field `audio`; store only; 200              |
| POST   | `/scribe_sessions/{id}/audio/chunks`   | Multipart `seq`, `chunk`, optional `final`; 200       |
| GET    | `/scribe_sessions/{id}/audio/status`   | Chunk sequence/byte/final inventory; 200              |
| POST   | `/scribe_sessions/{id}/audio/segments` | Multipart `seq`, standalone `segment`; 200            |
| POST   | `/scribe_sessions/{id}/commit`         | Atomically create a run and outbox event; 202         |
| POST   | `/scribe_sessions/{id}/retry`          | Explicit full-recording transcription retry; 202      |
| GET    | `/scribe_sessions/{id}/history`        | Prior results archived by full-recording retries; 200 |
| POST   | `/scribe_sessions/{id}/tokens`         | Mint a short-lived browser credential; 201            |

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
replay a commit. `/commit` is for initial processing only (created/uploading).
Finished sessions must use `/retry`, which always runs full-audio STT and
regenerates every output. Replaying an already accepted commit key still returns
its original response without creating another run.

## Full-Recording Retry

Live transcription remains segment-based. There is one retry operation:

```http
POST /api/v1/scribe_sessions/{id}/retry
```

No request body is required (an empty JSON object is also accepted). Source/scope
options are rejected: retry always transcribes the complete stored audio, never
the individual segments. The frontend exposes one Retry button on terminal sessions.

This extension accepts completed, partial, or failed sessions, account or valid
scoped session tokens, and does not enforce upload expiry because it uploads no
new audio. It allows at most three admitted full retries per session, including
failed ones; this is distinct from worker crash attempts.
Other retry scopes, transcript corrections and general Medispeak `/retry` parity
are not implemented. Account requests support `Idempotency-Key`; reuse the same
key after an uncertain response, and use a new key for an intentional new retry.
Scoped requests follow the existing convention of ignoring that header.

Admission locks the session, stores the previous serialized transcript/results on
the new ProcessingRun, clears the active transcript and outputs, increments every
output attempt, and creates the durable outbox record in one transaction. Racing
retries cannot create two active runs. GET `/history` returns these snapshots as
`{history: [{retry_run, created_at, previous_result}]}` with session authorization.
History persists if assembly or STT fails. It is a bounded retry archive, not a
complete audit log of every worker attempt; there is no automatic restore action.

The session reports `transcription_source: "full_recording"` after admission
(`"automatic"` otherwise). While awaiting the new STT response, transcript is null:
old live text is not presented as the new answer. Segment dispatch is disabled for
this source. Active segment claims block retry; expired claims are invalidated.
All outputs, including previously successful forms and transcript echoes, are
regenerated from the new transcript. Every subsequent user retry starts another
full-audio STT pass. Automatic recovery of the same run can reuse its persisted
transcript without charging for a redundant STT call.

Source handling:

- With segments, the first full retry reads them in sequence order and joins PCM
  frames under one WAV header. Original segment files are retained. A private
  FullRecording record stores the derived WAV plus a source digest; subsequent
  retries reuse that file. Assembly happens in the worker, not the HTTP request,
  and result publication is guarded by the run lease. It does not concatenate
  independent WAV headers or use an unrelated whole-file attachment as a fallback.
- Supported segments are uncompressed PCM WAV with matching channel count,
  sample width and sample rate (one/two channels, 8/16/24/32-bit PCM, 8-96 kHz).
  This includes the frontend's 16 kHz mono 16-bit WAV. No resampling or lossy
  transcoding is performed on stored segment samples. Mixed formats, compressed
  segments, invalid/truncated WAV data and output over 25 MiB fail explicitly;
  non-WAV declared formats are rejected before admission. No FFmpeg is required.
- This explicit segment-to-recording operation requires sequences starting at
  zero without gaps. Ordinary live commit/chunk behavior is unchanged. This check
  cannot detect a missing final segment: clients must still flush and acknowledge
  their intended recording. There is no mandatory upload manifest.
- Without segments, retry uses the first stored whole-file attachment or the
  existing durable byte-chunk assembly path. Those formats go to the provider
  unchanged, subject to the existing upload and provider constraints.

Retranscription incurs another provider call plus new extraction calls and may
change clinical details; it is not guaranteed to improve accuracy. Use synthetic
recordings and compare outputs before clinical use. No automatic full-recording
pass is added at normal commit. Retaining a derived WAV increases storage; existing
private storage, retention and orphan-cleanup limitations still apply.

## Live Audio And Chunks

Both part-upload endpoints accept account or scoped session credentials, enforce
expiry/modality, and return `{"received": 0}` for sequence 0. Parts must be nonempty,
audio MIME-allowlisted, at most 8 MiB, with a nonnegative integer sequence. Each
stream has a separate 25 MiB aggregate limit, accounting for replacement rather
than charging the same sequence twice. Original bytes are not transcoded by the
backend. Upload/replace is allowed only in created/uploading states and locks the
session against concurrent commit and aggregate-limit races.

### Byte Chunks

Chunks are consecutive byte slices of one encoded recording. Reposting a sequence
replaces it, and can update its `final` flag. Inventory returns
`{"received_seqs": [0, 1], "final_seen": true, "bytes": 1234}`. It reports chunks
only, not whole files or transcription segments.

At commit, the worker uses the first whole-file attachment if one exists. Otherwise
it concatenates stored chunks in sequence order into a durable audio attachment
and transcribes that attachment. It preserves the source chunks and reuses the
assembled attachment on recovery/retry. Independently encoded WAV/WebM files
must not be uploaded as byte chunks of one container.

As in the inspected Medispeak contract, a final marker and gap-free sequence are
not required. The server cannot know which parts the client intended to send.
Integrators must wait for acknowledgements before committing; this phase does not
silently add a mandatory manifest or reject otherwise accepted gaps.

### Transcription Segments

Each segment is a complete independently decodable audio file. Its pending row is
also the durable dispatch record: Celery Beat scans eligible rows every two seconds,
reserves publication for 30 seconds, and retries failed broker publication after
five seconds. No provider call runs in an upload request. The existing worker pool
executes the segment tasks; there is no unbounded thread per upload.

Segment states are pending/transcribing/done/failed. Atomic claims carry UUID
leases lasting `2 * STT_TIMEOUT_SECONDS + 60` seconds. Duplicate completed jobs
are no-ops, expired claims can be recovered up to three attempts, and superseded
workers cannot write results. Provider failures are sanitized. A failed segment
is not automatically billed through repeated HTTP retries; initial commit settles
failed segments while retaining successful/in-flight segments. User retry after
that run finishes uses full audio only and never requeues the segment jobs.

Identical bytes and MIME at an existing sequence are acknowledged without resetting
work. Different bytes or MIME replace the attachment, clear prior text, invalidate
the old lease, and queue fresh transcription. This deliberately avoids the upstream
bug where replacement audio could retain an old completed transcript. It does not
introduce immutable uploads. Old replaced blobs are removed only after DB commit;
normal rollback removes the new blob. Crash-orphan cleanup remains future work.

Before commit, GET session joins completed segment texts in sequence order for the
growing `transcript`; this is provisional and may contain gaps. An additive
`segments` array lists `{seq, status, error_code}` so clients can see pending/failed
parts. The final Transcript database row is created only after all stored segments
are done. In automatic mode, segment text is authoritative even if whole files or
chunks also exist. Explicit full-recording retry selects the separate source above.

Commit can return 202 while segments are in flight. The run yields back to its
durable outbox for five seconds instead of sleeping or occupying a worker slot;
settlement waits do not consume the run's crash-recovery attempt budget. A failed
segment set fails the run, never silently falling back to whole-file transcription.
Once settled, ordered text is persisted once and drives the normal isolated outputs.
Both the scheduler and worker must be running for settlement to progress.

### Frontend Test Workflow

Choose **Live segments**, create a session, then record. A continuous AudioWorklet
captures mono PCM; `wavefile` encodes each ten-second segment and the final tail as
16 kHz, 16-bit WAV. These are fixed-duration segments, not VAD utterance detection.
Silence is not filtered, so provider minimum charges and silence hallucinations are
still relevant. The server accepts other decodable formats via the segment API.

The frontend uploads sequentially, retains pending parts in memory, polls live text
every two seconds, and blocks commit until stop flushes the final tail and every
part is acknowledged. Failed uploads pause recording and allow explicit retry of
the same sequence/bytes. An interrupted capture is flagged incomplete. Refreshing
or closing the page loses queued audio; there is no persistent resume manifest.
After recording stops, polling is bounded to five minutes and manual refresh can
resume it. Completed output generation still starts only after commit.

**Byte chunks** mode splits a selected/recorded complete file into 4 MiB chunks
and marks the last one final. It tests resumable sequence uploads/inventory, not
live transcription; choose Live segments for transcription during recording.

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
to completed, partial, or failed. Successful outputs survive recovery of the same
run; user retry archives and regenerates all outputs.

The worker and real adapter path are verified using test-only synthetic responses.
Unconfigured stages report `pipeline_not_configured` without making requests.
Per-session usage fields are zero-valued placeholders, not measured usage or
prices. No rate limits, quotas, credit admission, accounting, model fallback,
or clinical accuracy claims are implemented.
Internal run recovery is tested; it is not exactly-once external model execution.

## Verification

The suite includes 74 Django tests on PostgreSQL covering authentication, token
scope/expiry, idempotency, upload bytes/limits/rollback, session status codes,
duplicate tasks, outbox publication failure, stale leases, transcript reuse,
output isolation, and atomic finalization. Threaded transaction tests exercise
concurrent commits, uploads, and idempotency claims using separate DB connections.
Provider tests additionally cover endpoint/credential separation, multipart bytes,
schemas, repair limits, refusal/truncation, HTTP errors, sanitized persistence,
and transcript reuse. Test settings clear real provider keys; transport fixtures
use only synthetic credentials and responses.
Streaming tests cover exact assembly, source precedence, provisional transcript
ordering, replacement cleanup/rollback, stale leases, segment recovery, broker
failure, commit settlement, scoped auth, expiry and concurrent uploads/commit.
Full-retry tests cover exact PCM assembly, derived-file reuse, archive persistence,
full output regeneration, malformed/mismatched/truncated media, size limits,
concurrent admission, rollback, expired claims, scopes and idempotency.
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
