
"""
FreshGuard AI
Phase 5 - Model Service

Responsibilities:
- Load trained ML models.
- Load fitted preprocessing pipelines.
- Load anomaly detection threshold.
- Validate loaded resources.
- Provide model and pipeline access.
- Release resources during shutdown.
"""

import json
import logging
from pathlib import Path
from copy import deepcopy

import joblib

from src.services.model_metadata import model_metadata_service


logger = logging.getLogger("freshguard.model_service")


class ModelService:
    """Manage trained models and preprocessing pipelines."""

    def __init__(self):
        self.project_root = Path(__file__).resolve().parents[2]

        self.model_dir = self.project_root / "models"
        self.preprocessing_dir = self.model_dir / "preprocessing"

        self.models = {}
        self.pipelines = {}
        self.anomaly_threshold = None
        self.load_error = None
        self.model_metadata = None

    def load_resources(self):
        """Load and validate all required ML resources."""

        model_paths = {
            "regression": (
                self.model_dir
                / "regression"
                / "best_shelf_life_model.joblib"
            ),
            "classification": (
                self.model_dir
                / "classification"
                / "best_spoilage_classifier.joblib"
            ),
            "anomaly": (
                self.model_dir
                / "anomaly"
                / "final_anomaly_detector.joblib"
            ),
        }

        pipeline_paths = {
            "regression": (
                self.preprocessing_dir
                / "regression_pipeline_fitted.joblib"
            ),
            "classification": (
                self.preprocessing_dir
                / "classification_pipeline_fitted.joblib"
            ),
            "anomaly": (
                self.preprocessing_dir
                / "anomaly_pipeline_fitted.joblib"
            ),
        }

        metadata_path = (
            self.model_dir
            / "anomaly"
            / "final_anomaly_detector_metadata.json"
        )

        loaded_models = {}
        loaded_pipelines = {}

        try:
            # Load models
            for name, path in model_paths.items():

                if not path.exists():
                    raise FileNotFoundError(
                        f"{name} model not found: {path}"
                    )

                loaded_models[name] = joblib.load(path)

            # Load preprocessing pipelines
            for name, path in pipeline_paths.items():

                if not path.exists():
                    raise FileNotFoundError(
                        f"{name} pipeline not found: {path}"
                    )

                loaded_pipelines[name] = joblib.load(path)

            # Load anomaly threshold
            if not metadata_path.exists():
                raise FileNotFoundError(
                    "Anomaly metadata file not found."
                )

            with open(
                metadata_path,
                "r",
                encoding="utf-8",
            ) as file:
                metadata = json.load(file)

            threshold = float(metadata["threshold"])

            if not 0 <= threshold <= 1:
                raise ValueError(
                    "Invalid anomaly threshold."
                )

            # Validate model capabilities
            for name in ["classification", "anomaly"]:

                if not hasattr(
                    loaded_models[name],
                    "predict_proba",
                ):
                    raise ValueError(
                        f"{name} model must support predict_proba."
                    )

            if 1 not in loaded_models["anomaly"].classes_:
                raise ValueError(
                    "Anomaly class 1 not found in model."
                )

            # Validate pipeline schemas
            for name, pipeline in loaded_pipelines.items():

                if not hasattr(
                    pipeline,
                    "feature_names_in_",
                ):
                    raise ValueError(
                        f"{name} pipeline has no feature schema."
                    )

            metadata = model_metadata_service.load_metadata()
            model_metadata_service.validate_resources(
                metadata,
                loaded_models,
                loaded_pipelines,
            )

            # Assign resources only after successful loading
            self.models = loaded_models
            self.pipelines = loaded_pipelines
            self.anomaly_threshold = threshold
            self.model_metadata = metadata["models"]
            self.load_error = None

            logger.info(
                "All FreshGuard AI models and pipelines loaded."
            )

        except Exception as exc:

            self.clear_resources()

            self.load_error = str(exc)

            logger.exception(
                "Failed to load FreshGuard AI resources."
            )

            raise

    def clear_resources(self):
        """Release loaded model resources."""

        self.models.clear()
        self.pipelines.clear()
        self.anomaly_threshold = None
        self.model_metadata = None

        logger.info(
            "Model resources released."
        )

    def is_ready(self):
        """Check whether all required resources are available."""

        return (
            self.load_error is None
            and len(self.models) == 3
            and len(self.pipelines) == 3
            and self.anomaly_threshold is not None
        )

    def get_model(self, name):
        """Return a trained model by name."""

        if name not in self.models:
            raise RuntimeError(
                f"Model '{name}' is unavailable."
            )

        return self.models[name]

    def get_pipeline(self, name):
        """Return a fitted preprocessing pipeline by name."""

        if name not in self.pipelines:
            raise RuntimeError(
                f"Pipeline '{name}' is unavailable."
            )

        return self.pipelines[name]

    def get_anomaly_threshold(self):
        """Return the configured anomaly threshold."""

        if self.anomaly_threshold is None:
            raise RuntimeError(
                "Anomaly threshold is unavailable."
            )

        return self.anomaly_threshold

    def get_status(self):
        """Return a readiness snapshot for operational health endpoints."""

        names = ("regression", "classification", "anomaly")

        return {
            "models_loaded": {
                name: name in self.models
                for name in names
            },
            "pipelines_loaded": {
                name: name in self.pipelines
                for name in names
            },
            "anomaly_threshold": self.anomaly_threshold,
        }

    def get_model_metadata(self, name=None):
        """Return registered metadata for one model or all loaded models."""

        if not self.is_ready() or self.model_metadata is None:
            raise RuntimeError(
                "Model metadata is unavailable until resources are ready."
            )

        if name is None:
            return deepcopy(self.model_metadata)

        if name not in self.model_metadata:
            raise KeyError(
                f"Metadata for model '{name}' is unavailable."
            )

        return deepcopy(self.model_metadata[name])


# Shared model service instance
model_service = ModelService()
