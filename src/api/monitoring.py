"""Low-overhead process-local API and inference metrics."""

from collections import Counter
from contextvars import ContextVar
import threading


_request_id_context = ContextVar("freshguard_request_id", default=None)
_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
_MODEL_NAMES = ("regression", "classification", "anomaly")
_OPERATIONS = ("single", "batch")
_ROUTES = {
    "/",
    "/health",
    "/health/live",
    "/health/ready",
    "/metrics",
    "/predict",
    "/predict/batch",
}


def get_request_id():
    """Return the request ID for the current async execution context."""

    return _request_id_context.get()


def bind_request_id(request_id):
    """Set the current request ID and return its reset token."""

    return _request_id_context.set(request_id)


def reset_request_id(token):
    """Restore the request ID context after a request finishes."""

    _request_id_context.reset(token)


def _new_latency():
    return {
        "count": 0,
        "sum_seconds": 0.0,
        "max_seconds": 0.0,
        "bucket_counts": [0 for _ in _LATENCY_BUCKETS],
        "over_10_seconds": 0,
    }


def _record_latency(latency, duration_seconds):
    duration_seconds = max(0.0, float(duration_seconds))
    latency["count"] += 1
    latency["sum_seconds"] += duration_seconds
    latency["max_seconds"] = max(
        latency["max_seconds"],
        duration_seconds,
    )

    for index, boundary in enumerate(_LATENCY_BUCKETS):
        if duration_seconds <= boundary:
            latency["bucket_counts"][index] += 1

    if duration_seconds > _LATENCY_BUCKETS[-1]:
        latency["over_10_seconds"] += 1


def _latency_snapshot(latency):
    return {
        "count": latency["count"],
        "sum_seconds": round(latency["sum_seconds"], 6),
        "max_seconds": round(latency["max_seconds"], 6),
        "buckets": {
            str(boundary): latency["bucket_counts"][index]
            for index, boundary in enumerate(_LATENCY_BUCKETS)
        },
        "over_10_seconds": latency["over_10_seconds"],
    }


class MonitoringMetrics:
    """Thread-safe counters and fixed-bucket latency aggregates."""

    def __init__(self):
        self._lock = threading.Lock()
        self._requests = Counter()
        self._request_errors = Counter()
        self._request_latency = _new_latency()
        self._prediction_requests = Counter()
        self._prediction_records = Counter()
        self._prediction_latency = {
            operation: _new_latency()
            for operation in _OPERATIONS
        }
        self._model_inference_calls = Counter()
        self._model_inference_failures = Counter()
        self._model_inference_latency = {
            model_name: _new_latency()
            for model_name in _MODEL_NAMES
        }
        self._model_load_attempts = 0
        self._model_load_failures = 0
        self._last_model_load_seconds = None

    @staticmethod
    def normalize_route(route):
        """Bound route labels to known endpoint templates."""

        return route if route in _ROUTES else "other"

    def record_request(
        self,
        method,
        route,
        status_code,
        duration_seconds,
    ):
        route = self.normalize_route(route)
        method = method if method in {
            "GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"
        } else "OTHER"

        with self._lock:
            self._requests[(method, route, int(status_code))] += 1
            if status_code >= 400:
                self._request_errors[int(status_code)] += 1
            _record_latency(self._request_latency, duration_seconds)

    def record_prediction(
        self,
        operation,
        batch_size,
        duration_seconds,
        success,
    ):
        operation = operation if operation in _OPERATIONS else "single"

        with self._lock:
            self._prediction_requests[(operation, bool(success))] += 1
            self._prediction_records[operation] += max(
                0,
                int(batch_size),
            )
            _record_latency(
                self._prediction_latency[operation],
                duration_seconds,
            )

    def record_model_inference(
        self,
        model_name,
        duration_seconds,
        success,
    ):
        if model_name not in _MODEL_NAMES:
            model_name = "unknown"

        with self._lock:
            self._model_inference_calls[model_name] += 1
            if not success:
                self._model_inference_failures[model_name] += 1
            if model_name in self._model_inference_latency:
                _record_latency(
                    self._model_inference_latency[model_name],
                    duration_seconds,
                )

    def record_model_load(self, duration_seconds, success):
        with self._lock:
            self._model_load_attempts += 1
            if not success:
                self._model_load_failures += 1
            self._last_model_load_seconds = max(
                0.0,
                float(duration_seconds),
            )

    def snapshot(self):
        """Return a JSON-serializable snapshot without exposing request data."""

        with self._lock:
            request_labels = {
                f"{method} {route} {status}": count
                for (method, route, status), count in sorted(
                    self._requests.items()
                )
            }
            prediction_status = {
                f"{operation}_{'success' if success else 'failure'}": count
                for (operation, success), count in sorted(
                    self._prediction_requests.items()
                )
            }
            model_calls = {
                name: self._model_inference_calls[name]
                for name in _MODEL_NAMES
            }
            model_failures = {
                name: self._model_inference_failures[name]
                for name in _MODEL_NAMES
            }

            return {
                "scope": "process",
                "requests": {
                    "total": sum(self._requests.values()),
                    "errors_total": sum(self._request_errors.values()),
                    "errors_by_status": {
                        str(status): count
                        for status, count in sorted(
                            self._request_errors.items()
                        )
                    },
                    "by_method_route_status": request_labels,
                    "latency_seconds": _latency_snapshot(
                        self._request_latency
                    ),
                },
                "predictions": {
                    "requests_total": sum(
                        self._prediction_requests.values()
                    ),
                    "requests_by_operation_outcome": prediction_status,
                    "records_by_operation": {
                        operation: self._prediction_records[operation]
                        for operation in _OPERATIONS
                    },
                    "latency_seconds": {
                        operation: _latency_snapshot(
                            self._prediction_latency[operation]
                        )
                        for operation in _OPERATIONS
                    },
                },
                "model_inference": {
                    "calls_by_model": model_calls,
                    "failures_by_model": model_failures,
                    "latency_seconds": {
                        name: _latency_snapshot(
                            self._model_inference_latency[name]
                        )
                        for name in _MODEL_NAMES
                    },
                },
                "model_loading": {
                    "attempts": self._model_load_attempts,
                    "failures": self._model_load_failures,
                    "last_duration_seconds": (
                        None
                        if self._last_model_load_seconds is None
                        else round(self._last_model_load_seconds, 6)
                    ),
                },
            }

    def reset(self):
        """Clear aggregates; intended for isolated tests and process control."""

        with self._lock:
            self._requests.clear()
            self._request_errors.clear()
            self._request_latency = _new_latency()
            self._prediction_requests.clear()
            self._prediction_records.clear()
            self._prediction_latency = {
                operation: _new_latency()
                for operation in _OPERATIONS
            }
            self._model_inference_calls.clear()
            self._model_inference_failures.clear()
            self._model_inference_latency = {
                model_name: _new_latency()
                for model_name in _MODEL_NAMES
            }
            self._model_load_attempts = 0
            self._model_load_failures = 0
            self._last_model_load_seconds = None


monitoring_metrics = MonitoringMetrics()
