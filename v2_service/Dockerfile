# AquaVision v2: ONNX model on CPU, no PyTorch or TensorFlow.
# Build from the repository root (it needs v2/aquavision):
#   docker build -t aquavision-v2 -f v2_service/Dockerfile .
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

COPY v2_service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY v2/aquavision/ aquavision/
COPY v2_service/v2_service.py .

# Models are mounted at /models (see docker-compose.yml)
ENV V2_CODE_DIR=/app \
    V2_MODEL_DIR=/models/v2

EXPOSE 5003

CMD ["python", "v2_service.py"]
