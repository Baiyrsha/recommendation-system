# Базовый образ. Платформа (linux/arm64) закрепляется в docker-compose.yml (platform:),
# поэтому здесь её не хардкодим — так образ собирается и под amd64 для локальной отладки,
# и под arm64 для аудита на Apple Silicon.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY serving/ ./serving/
COPY models/ ./models/
COPY monitoring/ ./monitoring/
COPY samples/ ./samples/
COPY metrics/ ./metrics/
COPY README.md ./README.md
COPY REPORT.md ./REPORT.md

EXPOSE 8000

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
