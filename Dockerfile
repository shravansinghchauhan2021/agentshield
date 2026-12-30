FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src MODEL_DIR=/app/model
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# the 273 MB detector (tokenizer, int8 ONNX file, threshold) is downloaded from Hugging Face while the image is built
ARG MODEL_REPO=Shravan84/agentshield-detector
RUN python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ['MODEL_REPO'], local_dir='/app/model', allow_patterns=['*.json', 'model_int8.onnx'])"
COPY src ./src
COPY web ./web
CMD ["sh", "-c", "uvicorn agentfw.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
