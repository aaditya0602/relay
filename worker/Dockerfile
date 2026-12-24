# Build context is this directory: docker build -t relay-worker worker/
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/opt/hf
WORKDIR /app
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 \
    && pip install -r requirements.txt
# Bake the pinned models in so containers start offline.
COPY models.py .
RUN python models.py && chmod -R a+rX "$HF_HOME"
ENV HF_HUB_OFFLINE=1
COPY worker.py runtime.py telemetry.py ./
RUN useradd --system --uid 10001 relay
USER 10001
EXPOSE 9100
ENTRYPOINT ["python", "worker.py"]
