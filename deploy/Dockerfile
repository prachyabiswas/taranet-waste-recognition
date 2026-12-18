# Self-hosted deployment of the TaraNet app (any VM, Render, Railway, Azure Container Apps, ...).
# Build from the repository root after exporting artifacts:
#   python scripts/export_artifacts.py --run-dir runs/taranet --data-dir work/data
#   docker build -f deploy/Dockerfile -t taranet-app .
#   docker run -p 7860:7860 taranet-app
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_SERVER_NAME=0.0.0.0 PORT=7860
WORKDIR /srv

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY app/requirements.txt /tmp/app-requirements.txt
RUN pip install --no-cache-dir -r /tmp/app-requirements.txt "gradio>=4.44"

COPY src/taranet ./taranet
COPY app/app.py ./app.py
COPY app/artifacts ./artifacts
COPY app/examples ./examples

RUN useradd --create-home appuser
USER appuser
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/')" || exit 1
CMD ["python", "app.py"]
