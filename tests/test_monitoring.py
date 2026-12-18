import logging
from pathlib import Path

import joblib
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.api.config import JsonLogFormatter, get_settings
from src.api.monitoring import MonitoringMetrics, monitoring_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
def get_valid_record():
    required_features = set()

    for pipeline_name in (
        "regression",
        "classification",
        "anomaly",
    ):
        pipeline = joblib.load(
            PROJECT_ROOT
            / "models"
            / "preprocessing"
            / f"{pipeline_name}_pipeline_fitted.joblib"
        )
        required_features.update(pipeline.feature_names_in_)

    return {
        feature: (
            "strawberry"
            if feature == "product_type"
            else 1.0
        )
        for feature in sorted(required_features)
    }


def test_monitoring_metrics_tracks_requests_predictions_and_models():
    metrics = MonitoringMetrics()

    metrics.record_request("GET", "/health", 200, 0.02)
    metrics.record_request("POST", "/predict", 401, 0.03)
    metrics.record_request("GET", "/users/unbounded-id", 200, 0.04)
    metrics.record_prediction("batch", 3, 0.25, success=True)
    metrics.record_prediction("single", 1, 0.5, success=False)
    metrics.record_model_inference("regression", 0.1, success=True)
    metrics.record_model_inference("classification", 0.2, success=False)
    metrics.record_model_load(1.2, success=True)

    snapshot = metrics.snapshot()

    assert snapshot["requests"]["total"] == 3
    assert snapshot["requests"]["errors_total"] == 1
    assert "POST /predict 401" in (
        snapshot["requests"]["by_method_route_status"]
    )
    assert "other" in " ".join(
        snapshot["requests"]["by_method_route_status"]
    )
    assert snapshot["predictions"]["requests_total"] == 2
    assert snapshot["predictions"]["records_by_operation"]["batch"] == 3
    assert snapshot["predictions"]["latency_seconds"]["batch"]["count"] == 1
    assert snapshot["model_inference"]["calls_by_model"]["regression"] == 1
    assert snapshot["model_inference"]["failures_by_model"][
        "classification"
    ] == 1
    assert snapshot["model_loading"]["attempts"] == 1


def test_metrics_endpoint_reports_readiness_and_model_load():
    monitoring_metrics.reset()

    with TestClient(api_main.app) as client:
        response = client.get("/metrics")

    assert response.status_code == 200
    result = response.json()
    assert result["success"] is True
    assert result["data"]["model_readiness"]["ready"] is True
    assert all(
        result["data"]["model_readiness"]["models_loaded"].values()
    )
    assert result["data"]["model_loading"]["attempts"] == 1
    assert result["data"]["model_loading"]["last_duration_seconds"] > 0


def test_prediction_metrics_track_batch_and_inference_without_records():
    monitoring_metrics.reset()
    record = get_valid_record()
    headers = {"X-API-Key": get_settings().api_key}

    with TestClient(api_main.app) as client:
        prediction_response = client.post(
            "/predict/batch",
            json={"records": [record, record]},
            headers=headers,
        )
        metrics_response = client.get("/metrics")

    assert prediction_response.status_code == 200
    assert metrics_response.status_code == 200
    metrics = metrics_response.json()["data"]
    assert metrics["predictions"]["requests_by_operation_outcome"][
        "batch_success"
    ] == 1
    assert metrics["predictions"]["records_by_operation"]["batch"] == 2
    assert metrics["predictions"]["latency_seconds"]["batch"]["count"] == 1
    assert metrics["model_inference"]["calls_by_model"] == {
        "regression": 1,
        "classification": 1,
        "anomaly": 1,
    }


def test_api_error_metrics_count_unauthorized_prediction():
    monitoring_metrics.reset()

    with TestClient(api_main.app) as client:
        unauthorized = client.post(
            "/predict",
            json={"record": {}},
        )
        metrics_response = client.get("/metrics")

    assert unauthorized.status_code == 401
    metrics = metrics_response.json()["data"]
    assert metrics["requests"]["errors_by_status"]["401"] == 1
    assert metrics["requests"]["by_method_route_status"][
        "POST /predict 401"
    ] == 1


def test_prediction_log_correlates_to_request_id(caplog):
    monitoring_metrics.reset()
    record = get_valid_record()
    headers = {
        "X-API-Key": get_settings().api_key,
        "X-Request-ID": "observability-test-123",
    }

    with caplog.at_level(logging.INFO):
        with TestClient(api_main.app) as client:
            response = client.post(
                "/predict",
                json={"record": record},
                headers=headers,
            )

    assert response.status_code == 200
    prediction_logs = [
        item
        for item in caplog.records
        if getattr(item, "event", None) == "prediction_completed"
    ]
    assert len(prediction_logs) == 1
    assert prediction_logs[0].request_id == "observability-test-123"


def test_structured_formatter_includes_request_id_but_no_unapproved_fields():
    record = logging.LogRecord(
        name="freshguard.api",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="prediction_completed",
        args=(),
        exc_info=None,
    )
    record.event = "prediction_completed"
    record.request_id = "request-123"
    record.batch_size = 2
    record.api_key = "must-not-appear"

    formatted = JsonLogFormatter().format(record)

    assert '"request_id":"request-123"' in formatted
    assert '"batch_size":2' in formatted
    assert "must-not-appear" not in formatted
