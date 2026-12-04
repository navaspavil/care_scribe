# Setup

How to run the Scribe plugin (app `scribe`, package `care_scribe`) in Care's local Docker stack, with the Filly frontend.

## Requirements

- A Care checkout running with Docker Compose (`docker-compose.yaml` and
  `docker-compose.local.yaml`), image `care_local`
- care_fe, with the `care_filly_fe` frontend plugin
- API keys for the models you choose (see the README's Settings)

## 1. Start Care with the plugin

[`dev/compose.care.yaml`](../dev/compose.care.yaml) adds the plugin to Care's
`backend` and `celery` containers without changing any file in Care. For both
containers it:

- mounts this checkout at `/plugins/scribe`
- loads this checkout's `.env` (the `CARE_SCRIBE_*` settings) after Care's
  `docker/.local.env`
- sets `ADDITIONAL_PLUGS` at runtime to register the plug, and empties the
  build argument (the image build cannot see the mount)
- runs `pip install --editable /plugins/scribe`, then Care's usual start
  script

From the Care checkout:

```bash
export SCRIBE_PLUGIN_DIR=/absolute/path/to/scribe_be
```

```bash
docker compose -f docker-compose.yaml -f docker-compose.local.yaml -f "$SCRIBE_PLUGIN_DIR/dev/compose.care.yaml" up -d
```

```bash
docker compose exec backend python manage.py migrate
```

Use the same three `-f` files for every later `docker compose` command
(`restart`, `logs`, `down`), or set them once:

```bash
export COMPOSE_FILE=docker-compose.yaml:docker-compose.local.yaml:$SCRIBE_PLUGIN_DIR/dev/compose.care.yaml
```

The backend reloads plugin code by itself. **Celery does not** (its watcher
only watches `/app`): restart it after changing the plugin or `.env`.

```bash
docker compose restart backend celery
```

## 2. Configure models

```bash
cp .env.example .env
```

Fill in the API keys, then restart `backend` and `celery`. Check it:

```bash
docker compose exec backend python manage.py check
```

Without both models, it warns `scribe.W001` and `GET
/api/scribe/healthz/` returns `{"ok": false}`, so the frontend
offers no recording.

`CARE_SCRIBE_LANGUAGES` sets the languages in Filly's picker. It reaches Filly
when Celery restarts (its start runs `migrate`). Check it with
`GET /api/v1/plug_config/care_filly_fe/`, whose `meta.config.FILLY_LANGUAGES` should
match. See the README's Languages section.

## 3. Grant the permission

Give each clinician a role with **`can_use_filly`** in the facility's
organization. The plugin adds it to the Doctor, Nurse, Staff, Admin,
Facility Admin and Administrator roles when Care syncs roles at start-up.

## 4. Frontend

Install `care_filly_fe` in care_fe as its README describes, and point it at
Scribe: Filly talks to care_filly and Medispeak unless its `FILLY_BACKEND` is
`scribe`. Set it in Filly's plug config (no rebuild):

```json
{ "name": "care_filly_fe", "config": { "FILLY_BACKEND": "scribe" } }
```

or, for a local build, `REACT_FILLY_BACKEND=scribe` in care_filly_fe's `.env`
(rebuild after). Filly then needs no Scribe URL: it calls `/api/scribe/` on
Care's API origin with the user's Care token. Each user enables Filly in
their user menu's **Filly** page.

## Checks

| What | How |
| --- | --- |
| Plugin is loaded | `GET /api/scribe/healthz/` with a Care token returns `{"ok": …}` (403 without a token, 404 if not installed) |
| Tables exist | `care_scribe_*` tables after `migrate` |
| Workers run | `docker compose logs celery` shows `scribe: relay segments` (every 2 s) and `scribe: relay outbox` (every 5 s) |
| Tests | `docker compose exec backend python manage.py test scribe --settings=config.settings.test --keepdb` |

## Troubleshooting

- **Filly says the service is not available.** `healthz/` returned 404
  (plugin not loaded: check the compose files and `ADDITIONAL_PLUGS`) or
  `{"ok": false}` (a model is not set). If the message names care_filly, or
  the browser calls `/api/care_filly/`, Filly's `FILLY_BACKEND` is not
  `scribe`.
- **403 when creating a session.** The user lacks `can_use_filly` in that
  facility, or the Care token expired: its error's code is `token_not_valid`.
  care_fe refreshes the token every 5 minutes and Filly reads it on each
  call, so an expired one usually means the user's Care login ended.
- **"Open a form with questions Filly can fill before recording."** Creating
  a session returned 400 because Filly sent no fields: the open form has no
  question Filly can fill, or Filly could not read the form.
- **Nothing happens after commit.** Celery is not running, or runs old code:
  restart it. The relays in its log must fire every few seconds. If
  `CARE_SCRIBE_CELERY_QUEUE` is set, a worker must read that queue.
- **`pipeline_not_configured`.** The model for that stage, or its key, is
  missing or invalid. Nothing is ever simulated.
- **`translation_failed`.** The extraction model could not translate the
  transcript; check its key.
- **`output_truncated`.** A translation or extraction stopped at
  `EXTRACTION_MAX_COMPLETION_TOKENS`; raise it. The cut-off call is still
  counted in the session's usage.
- **`segment_transcription_failed`.** A segment still failed after its
  retries (the session's `segments` show its `error_code`), so no form was
  filled. Retry the transcription, or send a corrected transcript with a
  structuring retry. Segments with only a cough or noise do not cause this.
- **`audio_deleted` on a transcription retry.** `AUDIO_RETENTION_DAYS`
  deleted the session's audio. A structuring retry still works.
- **A Sarvam call fails with audio over 30 s.** Sarvam's REST limit; segments
  from the frontend are 25 s at most, so this means a client sent longer
  ones.
- **`pip` conflicts at start-up.** The plugin pins `litellm==1.102.1` and
  `jsonschema>=4.25,<5`; check `docker compose logs backend`.

## Production notes

- Care's production Celery worker runs with a concurrency of 1 by default,
  and model calls can take up to the configured timeouts (120 s). While one
  waits, so do other clinicians' segments and Care's own tasks. Give Scribe a
  worker of its own:
  1. Set `CARE_SCRIBE_CELERY_QUEUE=scribe` for the backend, Care's Celery
     worker and Beat: each of them sends Scribe tasks.
  2. Run a worker that reads only that queue, with room for several model
     calls at once (the concurrency is an example):

     ```bash
     celery --app=config.celery_app worker -Q scribe --concurrency=4 --loglevel=info
     ```

  Care's worker keeps reading the default queue, unchanged. Without a worker
  on the Scribe queue, nothing is transcribed and sessions stay
  `processing`. The simpler alternative is more concurrency for Care's worker
  (`CELERY_WORKER_CONCURRENCY`), shared with Care's tasks.
- Audio is stored in Care's patient bucket under `care_scribe/` and never
  served by URL. Use only test recordings, not patient data, to try models.
- Only the uploaded segments are stored, and they are kept until deleted. Set
  `CARE_SCRIBE_AUDIO_RETENTION_DAYS` (e.g. `30`) to delete each session's
  audio that many days after it was recorded; the cleanup runs in Beat every
  day at midnight. A transcription retry is impossible after that; the
  transcript, form result and usage stay.
