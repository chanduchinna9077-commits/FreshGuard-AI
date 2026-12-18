"""
FreshGuard AI FastAPI prediction service.

Responsibilities:
- Configure the application and middleware.
- Manage prediction service lifecycle.
- Validate API request shapes.
- Delegate prediction work to the service layer.
- Report application health and resource readiness.
"""

from contextlib import asynccontextmanager
import logging
import time

from fastapi import Depends, FastAPI, Response
from pydantic import BaseModel, Field

from src.api.config import configure_logging, get_settings
from src.api.error_handlers import register_exception_handlers
from src.api.middleware import RequestLoggingMiddleware
from src.api.monitoring import get_request_id, monitoring_metrics
from src.api.rate_limit import RateLimitMiddleware
from src.api.security import verify_api_key
from src.services.inventory_service import inventory_service
from src.services.model_service import model_service
from src.services.prediction_service import prediction_service


settings = get_settings()
configure_logging(settings)
logger = logging.getLogger("freshguard.api")

MAX_BATCH_SIZE = 1000


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage ML resources during application lifecycle."""

    logger.info("FreshGuard AI startup initiated.")

    model_load_started = time.perf_counter()
    try:
        model_service.load_resources()

        if not model_service.is_ready():
            raise RuntimeError(
                "FreshGuard AI model resources are unavailable."
            )

    except Exception as exc:
        model_load_duration = time.perf_counter() - model_load_started
        monitoring_metrics.record_model_load(
            model_load_duration,
            success=False,
        )
        logger.error(
            "model_load_failed error_type=%s",
            type(exc).__name__,
            extra={
                "event": "model_load_failed",
                "error_type": type(exc).__name__,
                "duration_seconds": model_load_duration,
                "success": False,
            },
        )
        raise

    model_load_duration = time.perf_counter() - model_load_started
    monitoring_metrics.record_model_load(
        model_load_duration,
        success=True,
    )
    logger.info(
        "model_load_completed duration_seconds=%.6f",
        model_load_duration,
        extra={
            "event": "model_load_completed",
            "duration_seconds": model_load_duration,
            "success": True,
        },
    )

    try:
        logger.info("FreshGuard AI startup completed successfully.")
        yield

    finally:
        model_service.clear_resources()
        logger.info(
            "FreshGuard AI shutdown completed. "
            "Model resources released."
        )


app = FastAPI(
    title=settings.app_name,
    description=(
        "ML-powered perishable food freshness, spoilage risk "
        "and environmental anomaly intelligence."
    ),
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    RateLimitMiddleware,
    max_requests=settings.rate_limit_max_requests,
    window_seconds=settings.rate_limit_window_seconds,
)
app.add_middleware(RequestLoggingMiddleware)
register_exception_handlers(app)

logger.info(
    "FreshGuard AI application initialized "
    "environment=%s version=%s",
    settings.environment,
    settings.app_version,
)


class PredictionRequest(BaseModel):
    """Request body for one engineered food-storage record."""

    record: dict = Field(
        ...,
        description=(
            "One engineered food-storage record containing "
            "the required preprocessing features."
        ),
    )


class BatchPredictionRequest(BaseModel):
    """Request body for multiple engineered records."""

    records: list[dict] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description="List of engineered food-storage records.",
    )


def resources_ready() -> bool:
    """Check whether all ML resources are ready."""

    return model_service.is_ready()


def run_prediction(records, operation=None):
    """Execute unified ML prediction and inventory decision services."""

    batch_size = len(records) if isinstance(records, list) else 0
    operation = operation or (
        "batch" if batch_size > 1 else "single"
    )
    prediction_started = time.perf_counter()

    try:
        if not model_service.is_ready():
            raise RuntimeError(
                "Prediction models are currently unavailable."
            )

        predictions = prediction_service.predict(records)
        results = inventory_service.enrich_predictions(predictions)
    except Exception as exc:
        duration = time.perf_counter() - prediction_started
        monitoring_metrics.record_prediction(
            operation,
            batch_size,
            duration,
            success=False,
        )
        logger.warning(
            "prediction_failed operation=%s batch_size=%s "
            "duration_seconds=%.6f error_type=%s",
            operation,
            batch_size,
            duration,
            type(exc).__name__,
            extra={
                "event": "prediction_failed",
                "request_id": get_request_id(),
                "operation": operation,
                "batch_size": batch_size,
                "duration_seconds": duration,
                "success": False,
                "error_type": type(exc).__name__,
            },
        )
        raise

    duration = time.perf_counter() - prediction_started
    monitoring_metrics.record_prediction(
        operation,
        batch_size,
        duration,
        success=True,
    )
    logger.info(
        "prediction_completed operation=%s batch_size=%s "
        "duration_seconds=%.6f",
        operation,
        batch_size,
        duration,
        extra={
            "event": "prediction_completed",
            "request_id": get_request_id(),
            "operation": operation,
            "batch_size": batch_size,
            "duration_seconds": duration,
            "success": True,
        },
    )
    return results


@app.get("/")
def root():
    """Return API service information."""

    return {
        "success": True,
        "message": "FreshGuard AI API is running.",
        "data": {
            "application": settings.app_name,
            "service": "Unified ML Prediction API",
            "version": settings.app_version,
            "environment": settings.environment,
            "documentation": "/docs",
            "health_endpoint": "/health",
        },
    }


@app.get("/health/live")
def liveness():
    """Check whether the API process is alive."""

    return {
        "success": True,
        "message": "FreshGuard AI API is alive.",
        "data": {"status": "alive"},
    }


@app.get("/health/ready")
def readiness(response: Response):
    """Check whether the API can serve prediction requests."""

    ready = resources_ready()
    status = model_service.get_status()

    if not ready:
        response.status_code = 503

    return {
        "success": ready,
        "message": (
            "FreshGuard AI is ready to serve requests."
            if ready
            else "FreshGuard AI is not ready."
        ),
        "data": {
            "status": "ready" if ready else "not_ready",
            **status,
        },
    }


@app.get("/health")
def health():
    """Return detailed application health information."""

    healthy = resources_ready()
    status = model_service.get_status()

    return {
        "success": healthy,
        "message": (
            "API and models are healthy."
            if healthy
            else "API model resources are unavailable."
        ),
        "data": {
            "status": "healthy" if healthy else "unavailable",
            "environment": settings.environment,
            **status,
        },
    }


@app.get("/metrics")
def metrics():
    """Return bounded process-level operational metrics."""

    snapshot = monitoring_metrics.snapshot()
    snapshot["model_readiness"] = {
        "ready": model_service.is_ready(),
        **model_service.get_status(),
    }

    return {
        "success": True,
        "data": snapshot,
    }


@app.post("/predict")
def predict(
    request: PredictionRequest,
    authenticated: bool = Depends(verify_api_key),
):
    """Generate predictions for a single food batch."""

    results = run_prediction(
        [request.record],
        operation="single",
    )

    return {
        "success": True,
        "message": "Prediction completed successfully",
        "data": {"prediction": results[0]},
    }


@app.post("/predict/batch")
def predict_batch(
    request: BatchPredictionRequest,
    authenticated: bool = Depends(verify_api_key),
):
    """Generate predictions for multiple food batches."""

    results = run_prediction(
        request.records,
        operation="batch",
    )

    priority_counts = {}
    for result in results:
        priority = result["inventory_priority"]
        priority_counts[priority] = (
            priority_counts.get(priority, 0) + 1
        )

    return {
        "success": True,
        "message": "Batch predictions completed successfully",
        "data": {
            "total_records": len(results),
            "priority_distribution": priority_counts,
            "predictions": results,
        },
    }
