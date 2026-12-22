FROM python:3.12-slim AS poetry

RUN --mount=type=cache,target=/root/.cache/pip pip install poetry==2.5.1
WORKDIR /service
ENV POETRY_VIRTUALENVS_IN_PROJECT=true POETRY_NO_INTERACTION=1

FROM poetry AS dependencies
COPY pyproject.toml poetry.lock ./
RUN --mount=type=cache,target=/root/.cache/pypoetry poetry install --only main --no-root

FROM dependencies AS development
RUN --mount=type=cache,target=/root/.cache/pypoetry poetry install --no-root
ENV PATH="/service/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1

FROM python:3.12-slim AS runtime

WORKDIR /service
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODELS_DIR=/models

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=dependencies /service/.venv .venv
ENV PATH="/service/.venv/bin:$PATH"

ARG APP_UID=1000
RUN useradd --uid "$APP_UID" --create-home api \
    && mkdir /masks /models && chown api /masks /models

COPY app app
COPY migrations migrations
COPY models.json alembic.ini ./
USER api
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
