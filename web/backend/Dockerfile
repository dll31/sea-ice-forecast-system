FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV SIC_WEB_DATA=/app/web/data
ENV SIC_LEGACY_SITE_DATA=/app/site/data
ENV SIC_LOG_DIR=/app/logs

WORKDIR /app

RUN apt-get update \
  && apt-get install -y --no-install-recommends libexpat1 libglib2.0-0 \
  && rm -rf /var/lib/apt/lists/*

COPY web/backend/requirements.txt /app/web/backend/requirements.txt
COPY web/backend/requirements-torch-cpu.txt /app/web/backend/requirements-torch-cpu.txt
RUN pip install --no-cache-dir -r /app/web/backend/requirements-torch-cpu.txt
RUN pip install --no-cache-dir -r /app/web/backend/requirements.txt

COPY web /app/web
COPY scripts /app/scripts
COPY site/scripts /app/site/scripts

RUN mkdir -p /app/web/data /app/site/data /app/data /app/logs/jobs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3).read()"

CMD ["uvicorn", "web.backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
