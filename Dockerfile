# syntax=docker/dockerfile:1.7
# GuardedCascade router/API image (CPU only; model servers run separately, e.g. vLLM).
#   docker build -t guardedcascade:local .
#   docker run --rm -p 127.0.0.1:8000:8000 guardedcascade:local

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project --extra gpu
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --extra gpu

FROM python:3.12-slim AS runtime
LABEL org.opencontainers.image.title="GuardedCascade" \
      org.opencontainers.image.description="LLM cascade serving with conformal risk control" \
      org.opencontainers.image.licenses="Apache-2.0"
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin gc
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY configs ./configs
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    GC_HOST=0.0.0.0 \
    GC_PORT=8000 \
    GC_CASCADE_CONFIG=/app/configs/cascade.mock.yaml \
    GC_CALIBRATION_DIR=/calibration
USER gc
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1
ENTRYPOINT ["guardedcascade"]
CMD ["serve"]
