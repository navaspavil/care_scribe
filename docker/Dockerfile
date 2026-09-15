FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIPENV_NOSPIN=1
WORKDIR /app
RUN pip install --no-cache-dir pipenv==2026.0.3
COPY Pipfile Pipfile.lock ./
RUN pipenv verify && pipenv sync --system
RUN useradd --create-home --uid 10001 scribe && mkdir -p /app/storage && chown scribe:scribe /app/storage

FROM base AS development
RUN pipenv sync --system --dev
COPY --chown=scribe:scribe . .
USER scribe
CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]

FROM base AS production
COPY --chown=scribe:scribe . .
USER scribe
ENV DJANGO_SETTINGS_MODULE=config.settings.deployment
CMD ["gunicorn", "config.wsgi:application", "--bind", "0.0.0.0:8000", "--access-logfile", "-", "--error-logfile", "-"]