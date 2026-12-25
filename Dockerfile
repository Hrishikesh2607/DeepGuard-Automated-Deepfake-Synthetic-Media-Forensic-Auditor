FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

ARG TORCH_INDEX=""
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt ${TORCH_INDEX:+--extra-index-url "$TORCH_INDEX"}

RUN useradd --create-home app && mkdir -p /app/storage /app/models && chown -R app:app /app
COPY --chown=app:app src ./src
USER app
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]