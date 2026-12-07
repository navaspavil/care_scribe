# care_scribe

A [Care](https://github.com/ohcnetwork/care) plugin that turns a recorded
consultation into an **English transcript** and **filled form fields**, for
the clinician to review. It is the backend of the Filly frontend plugin
(`care_filly_fe`) in deployments that set Filly's `FILLY_BACKEND` to
`scribe`; without it, Filly uses care_filly and Medispeak.

The plugin runs inside Care's backend and Celery worker, uses Care's database
and patient bucket, and is served at `/api/scribe/`. Every request
carries the user's Care token, and the user must hold `can_use_filly` in the
session's facility. There is no separate service, URL, CORS setting or API key
in the browser.

## Features

- **Live transcript.** The frontend uploads each spoken segment (25 s at
  most) while recording; segments are transcribed as they arrive.
- **Always English.** Whatever is spoken (Malayalam, Hindi, English, …), the
  transcript is English. Sarvam's `saaras` models translate in the same call;
  for other models one translation call runs on the joined transcript.
- **One integration for most models.** Speech and chat models go through
  [LiteLLM](https://docs.litellm.ai/docs/providers) (Groq, OpenAI, Azure,
  Bedrock, …). Sarvam, which handles Indian languages better, has its own
  client. The provider comes from the model's prefix.
- **Form extraction** against a JSON Schema built from the form's fields,
  with one repair attempt when the answer does not match.
- **Retry** of the transcription or of the extraction, including with a
  transcript the clinician corrected.
- **Durable processing.** Runs survive a worker restart (leases, an outbox
  and periodic relays).
- **Usage and cost** per session and function (speech, translation,
  extraction), with each call's latency. A call whose answer could not be
  used is still counted. Costs stay in the currency each provider bills in.

Outputs are drafts for clinician review, not clinical decisions.

## Installation

The repository is `scribe_be` and the Python package is `care_scribe`. The
Django app inside is `scribe`: the plug's `name`, its URL prefix
(`/api/scribe/`) and its `configs` key. Tables (`care_scribe_*`), the bucket
prefix (`care_scribe/`) and environment variables (`CARE_SCRIBE_*`) are named
after the package.

### Production

Add the plug to Care's [`plug_config.py`](https://github.com/ohcnetwork/care/blob/develop/plug_config.py),
rebuild the image and run migrations. Set the models (see [Settings](#settings)),
then grant `can_use_filly` (see [Permission](#permission)).

```python
scribe_plug = Plug(
    name="scribe",
    package_name="git+https://github.com/<org>/scribe_be.git",
    version="@main",
    configs={},  # see Settings
)
plugs = [scribe_plug]
```

> [!IMPORTANT]
> Don't install the `care_filly` backend plugin together with this one. Both
> register the `can_use_filly` permission.

### Local development (Care in Docker)

[`dev/compose.care.yaml`](dev/compose.care.yaml) runs this checkout inside
Care's local stack without changing any file in Care. From the Care checkout:

```bash
export SCRIBE_PLUGIN_DIR=/absolute/path/to/scribe_be
docker compose -f docker-compose.yaml -f docker-compose.local.yaml -f "$SCRIBE_PLUGIN_DIR/dev/compose.care.yaml" up -d
```

Then `make migrate`. See [docs/SETUP.md](docs/SETUP.md) for details.

## Settings

Each setting is read from the plug's `configs`, then from the environment
variable `CARE_SCRIBE_<NAME>`, then the default. Nothing is required at boot;
`manage.py check` warns (`scribe.W001`) until both models are set, and
the frontend offers recording only once they are.

| Setting | Default | Meaning |
| --- | --- | --- |
| `STT_SEGMENT_MODEL` | `""` | Model for live segments, e.g. `sarvam/saaras:v4`. Empty uses `STT_MODEL`. |
| `STT_SEGMENT_API_KEY`, `_BASE_URL`, `_API_VERSION`, `_TIMEOUT_SECONDS` | empty / `0` | Its credentials and options; empty or `0` falls back to the `STT_*` value. |
| `STT_SEGMENT_PRICE_PER_MINUTE` | `0.0` | As `STT_PRICE_PER_MINUTE`, for the segment model. |
| `STT_MODEL` | `""` | Speech model for the whole recording and for segments without a segment model, e.g. `groq/whisper-large-v3`, `openai/gpt-4o-transcribe`, `azure/<deployment>`, `sarvam/saaras:v4`. |
| `STT_API_KEY` | `""` | Its API key. |
| `STT_BASE_URL` | `""` | Only for an OpenAI-compatible server, Azure or a Sarvam proxy. |
| `STT_API_VERSION` | `""` | Azure only. |
| `STT_RESPONSE_FORMAT` | `"json"` | `json` or `verbose_json` (LiteLLM models). |
| `STT_TIMEOUT_SECONDS` | `120` | Per call. |
| `STT_PRICE_PER_MINUTE` | `0.0` | Overrides the built-in price (LiteLLM's cost map, or Sarvam's pay-as-you-go ₹0.49 a minute), in the provider's currency: rupees for Sarvam, US dollars otherwise. Set it for a Sarvam Pro, Growth or Business plan. |
| `EXTRACTION_MODEL` | `""` | Chat model for form extraction and translation, e.g. `openai/gpt-4o-mini`, `bedrock/converse/<model>`. |
| `EXTRACTION_API_KEY`, `_BASE_URL`, `_API_VERSION` | `""` | As for `STT_*`. Bedrock uses the AWS settings instead of a key. |
| `EXTRACTION_TIMEOUT_SECONDS` | `120` | Per call. |
| `EXTRACTION_RESPONSE_FORMAT` | `"json_schema"` | `json_schema` (strict) or `json_object`. |
| `EXTRACTION_MAX_COMPLETION_TOKENS` | `4096` | Also caps a translation, so keep it large enough for long transcripts. |
| `EXTRACTION_INPUT_PRICE_PER_MILLION`, `EXTRACTION_OUTPUT_PRICE_PER_MILLION` | `0.0` | US dollars per million tokens, used when LiteLLM reports no cost. |
| `LANGUAGES` | `""` | Spoken languages users may pick, e.g. `ml,ta,hi,en`. See [Languages](#languages). |
| `AUDIO_RETENTION_DAYS` | `0` | Days to keep audio files, counted from the session's creation. Every day at midnight (Care's Celery timezone) older sessions' files are deleted; sessions, segment text, transcripts, outputs, runs and usage are kept, and only a structuring retry stays possible. `0`: never delete. |
| `CELERY_QUEUE` | `""` | Celery queue for every Scribe task, e.g. `scribe`, read by a worker of its own. Set the same value for the backend, the worker and Beat. Empty: Celery's default queue, which Care's worker reads. See [Production notes](docs/SETUP.md#production-notes). |
| `AWS_REGION_NAME`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | `""` | Bedrock models only (env `CARE_SCRIBE_AWS_*`). Sent with each call; Care's own AWS settings are never used for models. |

Each cost stays in the currency its provider bills in (rupees for Sarvam, US
dollars otherwise) and is never converted, so a session's `usage` reports
cost per currency, e.g. `"cost": {"INR": 2.89, "USD": 0.0123}`.
[`.env.example`](.env.example) shows a working combination.

### Example combinations

| Goal | Settings |
| --- | --- |
| Indian languages live, full-context retry | `STT_SEGMENT_MODEL=sarvam/saaras:v4`, `STT_MODEL=groq/whisper-large-v3` |
| Sarvam only | `STT_MODEL=sarvam/saaras:v4` (a retry re-runs each segment) |
| One OpenAI key | `STT_MODEL=openai/gpt-4o-transcribe`, `EXTRACTION_MODEL=openai/gpt-4o-mini` |

## How English output works

| Speech model | Spoken language | What happens |
| --- | --- | --- |
| `sarvam/saaras:*` | not English, or not chosen | Sarvam's `translate` mode returns English; no extra call. |
| `sarvam/saaras:*` | English | `transcribe` mode. |
| any other model | not English | Transcribed, then one call to `EXTRACTION_MODEL` translates the joined transcript. |
| any model | English | No translation. |

A transcript the clinician edited is never translated again. The spoken
language is kept on the session; the transcript's language is always `en`.
Which languages users can pick is set by `LANGUAGES` (see below).

## Languages

`CARE_SCRIBE_LANGUAGES=ml,ta,hi,en` (or `"LANGUAGES": "ml,ta,hi,en"` in the
plug's `configs`) sets the languages in Filly's picker. Auto-detect is always
offered as well.

- **Filly needs no change.** Filly builds its picker from `FILLY_LANGUAGES` in
  its plug config, which care_fe loads from Care's plug config API. After every
  `migrate`, Scribe writes the list into that row (slug or name `care_filly_fe`)
  and clears Care's cached copy. Care runs `migrate` whenever Celery (dev) or
  Beat (prod) starts, so restarting them applies a change.
- **Scribe enforces it.** Creating a session with a language that is not in
  the list (or `auto`) is refused with 400. With `auto` the session's
  language stays empty and the language the segments detect is used.
- **Filly's own setting is the backup.** With `LANGUAGES` empty, Scribe
  neither writes nor checks anything, and Filly uses its plug config's
  `FILLY_LANGUAGES` as an admin left it, then its `REACT_FILLY_LANGUAGES`
  build setting, then Auto-detect alone. Scribe never creates Filly's plug
  config row; without one, Filly uses its build setting.
- Use codes your speech models accept: two-letter codes (`ml`, `hi`, …), which
  Scribe turns into `ml-IN` for Sarvam. While `LANGUAGES` is set, an admin's
  edit to `FILLY_LANGUAGES` is replaced on the next `migrate`.

### Sarvam's 30-second limit

Sarvam's REST API takes 30 s of audio at most, and its batch API is
asynchronous (minutes per job), so it is not used. Live segments are 25 s at
most, so they always fit. A **transcription retry** with a Sarvam `STT_MODEL`
therefore sends each stored segment through Sarvam again and joins the
results; with any other `STT_MODEL` the segments are stitched into one WAV
and transcribed in one call, with the whole recording as context. The WAV is
built in a temporary file for that call and never stored: the segments are
the only audio kept.

## Permission

Users need the facility permission **`can_use_filly`**, through a role they
hold in the facility's organization. The plugin registers it for the Doctor,
Nurse, Staff, Admin, Facility Admin and Administrator roles, and checks it on
every request, so removing it stops access at once. Each user also enables
Filly in their user menu's **Filly** page.

## API

All routes are under `/api/scribe/`. Care authenticates each request with
its own REST framework defaults (the user's Care token); Scribe adds no
authentication of its own and only checks permissions. A user sees only their
own sessions (another user's session is 404).

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `healthz/` | `{"ok": true}` when both models are set, `{"ok": false}` otherwise. Filly offers recording only on `true`. |
| POST | `sessions/` | Create: `{facility_id, fields, language?, mode?}` → 201. `fields` is the open form's fields, at least one; without them it is 400 and nothing is created. |
| GET | `sessions/{id}/` | Poll: 202 while working, 206 partial, 200 done or failed. |
| POST | `sessions/{id}/audio/segments/` | Multipart `seq`, `segment`. |
| POST | `sessions/{id}/commit/` | Start processing → 202. |
| POST | `sessions/{id}/retry/` | `{"scope": "transcription"}` or `{"scope": "structuring", "transcript"?}` → 202. |

Errors are `{"error": {"code": …, "message": …}}`, the envelope Filly reads
(as it did from care_filly and Medispeak); a validation error adds `details`,
the messages per field, and its code is `validation_error`. Care's own
refusals keep their status and code (e.g. 403 `token_not_valid`). Codes the
frontend acts on include `audio_upload_failed`, `session_expired`,
`retry_limit_exceeded` and `audio_deleted`. Sessions expire after 24 hours. With `AUDIO_RETENTION_DAYS`
set, a session's audio files are deleted that many days after it was created;
its transcript, outputs and usage are kept.

## Development

```bash
docker compose exec backend python manage.py test scribe --settings=config.settings.test --keepdb
```

```bash
uvx ruff check src && uvx ruff format --check src
```

```bash
node --test scripts/test-care-client.mjs
```

The last one checks the `care_filly_fe` client against mocked responses, with
`FILLY_BACKEND=scribe` and without it (care_filly and Medispeak), and needs
that repository checked out next to this one.

- [docs/SETUP.md](docs/SETUP.md): local setup and troubleshooting
- [docs/TECHNICAL.md](docs/TECHNICAL.md): design, data model, processing
