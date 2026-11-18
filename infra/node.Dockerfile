FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir torch==2.2.2 \
    --index-url https://download.pytorch.org/whl/cpu

COPY shared/ shared/
COPY pipelines/ pipelines/
COPY node/ node/

HEALTHCHECK --interval=5s --timeout=3s --retries=5 \
    CMD test -f /tmp/node_ready || exit 1

CMD ["python", "-m", "node.main"]