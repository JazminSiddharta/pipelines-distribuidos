FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY shared/ shared/
COPY coordinator/ coordinator/

EXPOSE 50051

HEALTHCHECK --interval=5s --timeout=3s --retries=5 \
    CMD python -c "import os, socket; s = socket.create_connection(('127.0.0.1', int(os.getenv('COORDINATOR_PORT', '50051'))), timeout=2); s.close()"

CMD ["python", "-m", "coordinator.main"]