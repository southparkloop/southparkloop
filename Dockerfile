# ─────────────────────────────────────────────────────────────
# lisaloop — Docker image for training & deployment
# Multi-stage build for minimal production image
# ─────────────────────────────────────────────────────────────

FROM python:3.11-slim as base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# ── Dependencies stage ──
FROM base as deps

COPY pyproject.toml .
RUN pip install --no-cache-dir -e .

# ── Production stage ──
FROM base as production

COPY --from=deps /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=deps /usr/local/bin /usr/local/bin
COPY . .

RUN mkdir -p data/checkpoints data/replay_buffer data/arena_results logs

ENV LISA_DEVICE=cpu \
    LISA_MON__LOG_LEVEL=INFO \
    LISA_MON__PROMETHEUS_PORT=9090 \
    LISA_MON__DASHBOARD_PORT=8080

EXPOSE 8080 9090

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python3 -c "from lisaloop.api_credits.manager import CreditManager; print('ok')"

ENTRYPOINT ["python3", "-m", "lisaloop.cli"]
CMD ["train"]
