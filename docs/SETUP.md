# Setup

## Requirements

- Docker with Compose v2.24+ and Make (recommended path)
- Python 3.13 and Pipenv (only for running natively)
- A CARE instance, if you want the CARE-authenticated flow

## Quick start (Docker)

```sh
cp .env.example .env
make up      # build + start db, redis, migrate, backend, worker, scheduler
make smoke   # verify PostgreSQL, Redis, a real Celery worker, and shared storage
```

- Health check: <http://localhost:8000/up> (liveness only, not dependency readiness)
- Compose project name is `scribe-be`. Default host ports: API `8001`, PostgreSQL `5434`, Redis `6381`. `.env.example` overrides the API port to `8000` via `SCRIBE_PORT`.
- Override `SCRIBE_PORT`, `POSTGRES_PORT`, `REDIS_PORT` if those ports are taken.
- `make down` keeps the `postgres-data`, `redis-data`, and `audio-data` volumes. Avoid `down -v` unless you want to delete local data.

Recreate `backend`, `worker`, and `scheduler` after editing `.env`; Django autoreload does not reload Celery.

## Environment variables

Compose loads `.env` and then `.env.care` (the latter wins). Running natively, set `DJANGO_READ_DOT_ENV_FILE=true` to load `.env`.

### Core

| Variable | Default | Purpose |
| --- | --- | --- |
| `DJANGO_SECRET_KEY` | insecure local fallback | Required in deployment |
| `DJANGO_ALLOWED_HOSTS` | `localhost,127.0.0.1` | Required in deployment |
| `DJANGO_CSRF_TRUSTED_ORIGINS` | empty | CSRF origins |
| `DATABASE_URL` | `postgresql://scribe:scribe@localhost:5434/scribe` | Compose points it at `db:5432` |
| `CELERY_BROKER_URL` | `redis://localhost:6381/0` | Job broker |
| `CELERY_RESULT_BACKEND` | `redis://localhost:6381/1` | Results, expire after 1h |
| `STORAGE_SERVICE` | `local` | `local`, `amazon`, or `minio` |
| `AUDIO_STORAGE_ROOT` | `./storage` | Private local audio root |
| `S3_BUCKET` / `S3_ENDPOINT_URL` / `S3_REGION` | – / – / `us-east-1` | Required when not `local` |

### Providers

Speech runs through one of three stages. `STT_TASK` (`transcribe` or `translate`) selects the mode; `translate` returns English.

| Group | Variables |
| --- | --- |
| Transcription | `STT_PROVIDER`, `STT_MODEL`, `STT_API_KEY`, `STT_BASE_URL`, `STT_API_VERSION`, `STT_RESPONSE_FORMAT` (`json`), `STT_TIMEOUT_SECONDS` (`120`) |
| Translation | Same names prefixed `STT_TRANSLATION_` |
| Segment override (optional) | Same names prefixed `STT_SEGMENT_`; blank `STT_SEGMENT_MODEL` keeps segments on the stages above |
| Extraction | `EXTRACTION_PROVIDER`, `EXTRACTION_MODEL`, `EXTRACTION_API_KEY`, `EXTRACTION_BASE_URL`, `EXTRACTION_API_VERSION`, `EXTRACTION_RESPONSE_FORMAT` (`json_schema`), `EXTRACTION_TIMEOUT_SECONDS` (`120`), `EXTRACTION_MAX_COMPLETION_TOKENS` (`4096`) |

Missing or invalid stage configuration fails the run with `pipeline_not_configured`. Nothing is ever simulated.

Bedrock extraction uses the AWS SDK: `AWS_REGION_NAME`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`. Prefer an IAM role in production.

Optional cost reporting (all rates must share one currency): `STT_PRICE_PER_MINUTE`, `STT_TRANSLATION_PRICE_PER_MINUTE`, `STT_SEGMENT_PRICE_PER_MINUTE`, `EXTRACTION_INPUT_PRICE_PER_MILLION`, `EXTRACTION_OUTPUT_PRICE_PER_MILLION`. Unset values fall back to LiteLLM's cost map.

### CARE

| Variable | Default | Purpose |
| --- | --- | --- |
| `CARE_API_URL` | empty | CARE core origin, e.g. `http://localhost:9000` |
| `CARE_ACCOUNT_ID` | `0` | Active Scribe account that owns CARE sessions |
| `CARE_REQUIRED_PERMISSION` | `can_use_filly` | Facility permission required to start a session |
| `CORS_ALLOWED_ORIGINS` | empty | Frontend origins, e.g. `http://localhost:4000` |

CORS applies under `/api/` only.

## CARE integration setup

1. Create a Scribe account and note its ID:
   ```sh
   docker compose exec backend python manage.py issue_api_token --new-account 'Local Clinic'
   ```
   The secret (`msk_live_…`) is printed once. Set `CARE_ACCOUNT_ID` to the account ID.
2. Set `CARE_API_URL` and `CORS_ALLOWED_ORIGINS` in `.env.care`.
3. Ensure the `can_use_filly` permission exists in CARE and is granted to the clinician's role. CARE's permission sync deletes unregistered permissions; restore it with:
   ```sh
   ./scripts/restore-care-permission.sh
   ```
   Configurable via `CARE_BACKEND_CONTAINER` (default `care-backend-1`), `CARE_REQUIRED_PERMISSION`, `CARE_SCRIBE_ROLE_MATCH` (default `Scribe`).

## Running natively

```sh
pipenv sync --dev
export DJANGO_READ_DOT_ENV_FILE=true
python manage.py migrate
python manage.py runserver
celery -A config.celery_app worker -l info
celery -A config.celery_app beat -l info
```

The default settings module is `config.settings.local`. PostgreSQL and Redis must be reachable, and Beat must stay running for segment relay and outbox dispatch.

## Common commands

| Command | Purpose |
| --- | --- |
| `make up` / `make down` / `make logs` | Lifecycle |
| `make migrate` / `make checkmigration` | Migrations |
| `make test` (`path=scribe.core` for a subset) | Django test runner |
| `make test-coverage` | Coverage run + XML (used by CI) |
| `make lint` / `make format` | Ruff |
| `make smoke` | `check_infrastructure` probe |

Provider contract tests expect a 4096 token cap:

```sh
docker compose exec -e EXTRACTION_MAX_COMPLETION_TOKENS=4096 backend \
  python manage.py test --settings=config.settings.test
```

## Troubleshooting

- **Port already in use** — override `SCRIBE_PORT`, `POSTGRES_PORT`, or `REDIS_PORT`.
- **Nothing processes after commit** — the `scheduler` (Celery Beat) container is not running; it dispatches the segment and outbox relays.
- **`pipeline_not_configured`** — the selected STT or extraction stage has no model/credentials.
- **CARE 403 on session create** — the user lacks `can_use_filly` on the facility, or `CARE_ACCOUNT_ID` points at an inactive account.
- **Worker runs stale code** — restart the `worker` container; Celery does not autoreload.
