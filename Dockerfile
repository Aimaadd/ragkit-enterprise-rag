# syntax=docker/dockerfile:1.7
# Multi-stage build: dependencies and the project are installed in a builder image with uv,
# the runtime image only receives the virtualenv (no uv, no compilers, no build cache).
#
#   docker build -t ragkit .
#   docker build --build-arg EXTRAS="postgres,parsing,redis,s3,kafka,observability" -t ragkit:kafka .
ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /build

# Optional extras of pyproject.toml, comma separated (e.g. "postgres,kafka,ml").
ARG EXTRAS="postgres,parsing,redis,s3,observability"

# 1) dependencies only: this layer is cached until pyproject.toml / uv.lock change
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    flags=""; for e in $(echo "$EXTRAS" | tr ',' ' '); do flags="$flags --extra $e"; done; \
    uv sync --frozen --no-dev --no-install-project $flags

# 2) the project itself (non editable, so only /opt/venv is needed at runtime)
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    flags=""; for e in $(echo "$EXTRAS" | tr ',' ' '); do flags="$flags --extra $e"; done; \
    uv sync --frozen --no-dev --no-editable $flags


FROM python:${PYTHON_VERSION}-slim AS runtime
ARG VERSION=dev
ARG VCS_REF=unknown
LABEL org.opencontainers.image.title="ragkit" \
      org.opencontainers.image.description="Adaptable enterprise RAG platform" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}"

# Pick up Debian security fixes released after the base image was built.
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 ragkit \
    && useradd --system --uid 10001 --gid ragkit --home-dir /app --shell /usr/sbin/nologin ragkit

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RAGKIT_CONFIG=/app/config/ragkit.local.yaml \
    RAGKIT__API__HOST=0.0.0.0 \
    RAGKIT__API__PORT=8000

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=ragkit:ragkit config ./config
COPY --chown=ragkit:ragkit evaluation/datasets ./evaluation/datasets
# Writable locations only: everything else can be mounted read-only (readOnlyRootFilesystem).
RUN mkdir -p /app/data /tmp/ragkit && chown -R ragkit:ragkit /app/data /tmp/ragkit

USER 10001:10001
EXPOSE 8000
VOLUME ["/app/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('RAGKIT__API__PORT', '8000'), timeout=3)"]

# Other roles use the same image with another command: `ragkit worker`, `ragkit schedule`...
CMD ["ragkit", "serve"]
