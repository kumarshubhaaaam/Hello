FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_PATH=/app/models/open_nsfw.onnx \
    DB_PATH=/data/stats.db \
    TEMP_DIR=/tmp/modbot \
    HEARTBEAT_PATH=/tmp/modbot-heartbeat

WORKDIR /app

RUN groupadd --system --gid 10001 bot \
 && useradd --system --uid 10001 --gid bot --home-dir /app --shell /usr/sbin/nologin bot

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY bot ./bot
COPY scripts ./scripts

# Automatic AI model setup (build time). The download is pinned by SHA-256 and the
# model is validated with ONNX Runtime; the build fails if either check fails.
RUN python scripts/setup_model.py --out /app/models/open_nsfw.onnx \
 && mkdir -p /data \
 && chown -R bot:bot /data /app/models

USER bot

HEALTHCHECK --interval=60s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-m", "bot.healthcheck"]

CMD ["python", "-m", "bot"]
