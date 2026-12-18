FROM python:3.14.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_ENV=production \
    LOG_LEVEL=INFO

WORKDIR /app

RUN groupadd --system --gid 10001 freshguard \
    && useradd --system --uid 10001 --gid freshguard --create-home freshguard

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY models/model_metadata.json ./models/model_metadata.json
COPY models/anomaly/final_anomaly_detector.joblib ./models/anomaly/final_anomaly_detector.joblib
COPY models/anomaly/final_anomaly_detector_metadata.json ./models/anomaly/final_anomaly_detector_metadata.json
COPY models/classification/best_spoilage_classifier.joblib ./models/classification/best_spoilage_classifier.joblib
COPY models/preprocessing/*_fitted.joblib ./models/preprocessing/
COPY models/regression/best_shelf_life_model.joblib ./models/regression/best_shelf_life_model.joblib

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request; [urllib.request.urlopen('http://127.0.0.1:8000/health/' + endpoint, timeout=3).close() for endpoint in ('live', 'ready')]"]

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
