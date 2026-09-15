# Scribe Backend

Python backend foundation for a Medispeak-compatible transcription and extraction service.
Uses CARE-style Django settings, Pipenv, Celery, PostgreSQL, Ruff, Docker Compose,
and Django's test runner. Python 3.13 is required; Docker supplies it independently
of the host Python version.

## Status

Phase 1 is implemented: configuration, private storage, database, worker, health
endpoint, tests, and CI. The `/api/v2/` namespace is reserved but has no endpoints
yet. Session authentication, uploads, attachment metadata, transcription,
extraction, retries, accounting, and webhooks are not implemented. Django admin
currently contains only Django's built-in authentication models.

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

Services use a dedicated `scribe-be` Compose project. Default loopback ports are
8001 (API), 5434 (PostgreSQL), and 6381 (Redis), avoiding CARE's defaults. Override
`SCRIBE_PORT`, `POSTGRES_PORT`, or `REDIS_PORT` in `.env` or the shell if occupied.
The migration service runs before the API and worker start.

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
source control, task arguments, or logs. Adapters will be implemented later;
configuration alone does not establish support for arbitrary provider protocols.
Groq model availability and structured-output support still need integration tests.
Local disk storage does not mean local inference: Groq will receive audio and
transcripts once the pipeline is implemented. Use synthetic test recordings.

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

The upcoming attachment layer must preserve Medispeak's whole-file, byte-chunk,
and standalone-segment storage behavior, source precedence, limits, and retention
semantics. This foundation does not claim that compatibility is implemented yet.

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
URLs, storage configuration, migrations, a separately launched Celery worker,
and HTTPS termination. SSL redirect and secure cookies are enabled. Configure
trusted proxy handling for the actual deployment; forwarded headers are not
trusted by default. Admin static assets need collection and reverse-proxy serving.
API and worker instances must access the same durable storage. Multiple hosts
require shared storage or S3, not unrelated local disks.

Job ownership, a transactional outbox, recovery, provider calls, production
observability, and Medispeak API compatibility are later phases. Redis AOF alone
does not guarantee database-to-queue atomicity or exactly-once execution.
