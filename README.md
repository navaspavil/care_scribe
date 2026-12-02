# Scribe Backend

Clinical audio transcription and structured extraction service for CARE.

Clinicians record a consultation from the CARE frontend; Scribe stores the audio
privately, transcribes it (whole recording or live segments), and extracts a
structured form or note from the transcript. Every output is a draft for
clinician review.

## Features

- Live segment upload with a transcript that grows while recording continues
- Whole-recording transcription, plus retry that reassembles retained segments
- Structured form/note extraction validated against a generated JSON Schema, with one bounded repair attempt
- CARE-authenticated session creation and short-lived, session-scoped tokens
- Durable processing runs with leases, an outbox relay, and worker-loss recovery
- Private audio storage on local disk, S3, or MinIO
- Per-session usage and cost reporting

## Stack

Python 3.13 · Django 6 · DRF · Celery · PostgreSQL 17 · Redis 8 · LiteLLM · Docker Compose · Ruff

## Quick start

```sh
cp .env.example .env
make up
make smoke
```

Health check: <http://localhost:8000/up>

Provider credentials are not needed for the infrastructure checks. See
[docs/SETUP.md](docs/SETUP.md) for configuration, CARE integration, and native setup.

## Common commands

```sh
make test              # make test path=scribe.core for a subset
make lint              # make format to apply fixes
make checkmigration
make logs
make down              # keeps db, redis, and audio volumes
```

## API

| Method | Path | Auth |
| --- | --- | --- |
| GET | `/up` | none |
| GET | `/api/v1/healthz` | none |
| POST | `/api/v1/scribe/sessions` | CARE bearer |
| POST | `/api/v1/scribe/sessions/{uuid}/token` | CARE bearer |
| GET | `/api/v1/scribe_sessions/{id}` | scoped `mss_` token |
| POST | `/api/v1/scribe_sessions/{id}/audio/segments` | scoped `mss_` token |
| POST | `/api/v1/scribe_sessions/{id}/commit` | scoped `mss_` token |
| POST | `/api/v1/scribe_sessions/{id}/retry` | scoped `mss_` token |

## Documentation

- [Setup guide](docs/SETUP.md) — install, environment variables, CARE setup, troubleshooting
- [Technical overview](docs/TECHNICAL.md) — architecture, data model, processing flow, jobs, security
