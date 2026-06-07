FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04 AS builder

ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-distutils python3-pip git curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Runtime stage
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC \
    PYTHONUNBUFFERED=1 \
    MLFLOW_ALLOW_FILE_STORE=true \
    YOLO_HOME=/models/checkpoints

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -ms /bin/bash appuser && \
    mkdir -p /workspace /models /mlruns && \
    chown -R appuser:appuser /workspace /models /mlruns

COPY --from=builder /install /usr/local
COPY pyproject.toml .
RUN pip install --no-cache-dir . && \
    rm -rf /root/.cache/pip
COPY --chown=appuser:appuser . /workspace/

WORKDIR /workspace
USER appuser

EXPOSE 5000 8888
HEALTHCHECK CMD curl -f http://localhost:5000/health || exit 1
CMD ["python", "-m", "amr_perception.cli"]
