
"""
FreshGuard AI
Phase 5 - Prediction Service

Responsibilities:
- Validate prediction input.
- Prepare engineered features.
- Apply fitted preprocessing pipelines.
- Run all three ML models.
- Return unified prediction results.
"""

import logging
import time

import numpy as np
import pandas as pd

from src.api.validation import validate_batch
from src.api.monitoring import (
    get_request_id,
    monitoring_metrics,
)
from src.services.model_service import model_service


logger = logging.getLogger("freshguard.prediction_service")

MAX_BATCH_SIZE = 1000


class PredictionService:
    """Coordinate inference across all three ML models."""

    def get_expected_features(self):
        """Return the union of required input features."""

        if not model_service.is_ready():
            raise RuntimeError(
                "Prediction models are not ready."
            )

        expected_features = set()

        for name in ["regression", "classification", "anomaly"]:
            pipeline = model_service.get_pipeline(name)

            expected_features.update(
                pipeline.feature_names_in_
            )

        return sorted(expected_features)

    def prepare_features(self, records, pipeline, model_name):
        """Align input records with the pipeline feature schema."""

        expected_features = list(
            pipeline.feature_names_in_
        )

        input_df = pd.DataFrame(records)

        missing_features = [
            feature
            for feature in expected_features
            if feature not in input_df.columns
        ]

        if missing_features:
            raise ValueError(
                f"{model_name} is missing required features: "
                + ", ".join(missing_features)
            )

        X = input_df[expected_features].copy()

        if X.isnull().any().any():
            raise ValueError(
                f"{model_name} input contains missing values."
            )

        return X

    def transform_features(self, records, pipeline, model_name):
        """Transform input using the fitted preprocessing pipeline."""

        X = self.prepare_features(
            records,
            pipeline,
            model_name,
        )

        transformed = pipeline.transform(X)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        transformed = np.asarray(transformed)

        if not np.isfinite(transformed).all():
            raise ValueError(
                f"{model_name} produced invalid transformed features."
            )

        try:
            feature_names = list(
                pipeline.get_feature_names_out(
                    list(pipeline.feature_names_in_)
                )
            )
        except (AttributeError, TypeError, ValueError):
            feature_names = [
                f"{model_name}_feature_{index}"
                for index in range(transformed.shape[1])
            ]

        if transformed.shape[1] != len(feature_names):
            raise ValueError(
                f"{model_name} transformed feature count does not "
                "match the pipeline feature schema."
            )

        return pd.DataFrame(
            transformed,
            columns=feature_names,
        )

    @staticmethod
    def run_model_inference(model_name, inference):
        """Measure one model's combined inference work."""

        started = time.perf_counter()
        try:
            result = inference()
        except Exception:
            monitoring_metrics.record_model_inference(
                model_name,
                time.perf_counter() - started,
                success=False,
            )
            raise

        monitoring_metrics.record_model_inference(
            model_name,
            time.perf_counter() - started,
            success=True,
        )
        return result

    def predict(self, records):
        """Run shelf-life, spoilage and anomaly predictions."""

        if not model_service.is_ready():
            raise RuntimeError(
                "Prediction models are currently unavailable."
            )

        if not isinstance(records, list) or not records:
            raise ValueError(
                "At least one record is required."
            )

        if len(records) > MAX_BATCH_SIZE:
            raise ValueError(
                f"Maximum batch size is {MAX_BATCH_SIZE}."
            )

        expected_features = self.get_expected_features()

        validate_batch(
            records,
            expected_features,
            max_batch_size=MAX_BATCH_SIZE,
        )

        logger.info(
            "Starting unified prediction for %d records.",
            len(records),
            extra={
                "event": "prediction_inference_started",
                "request_id": get_request_id(),
                "batch_size": len(records),
            },
        )

        # 1. Shelf-life prediction
        regression_pipeline = model_service.get_pipeline(
            "regression"
        )

        regression_X = self.transform_features(
            records,
            regression_pipeline,
            "regression",
        )

        regression_model = model_service.get_model("regression")
        shelf_life_values = self.run_model_inference(
            "regression",
            lambda: regression_model.predict(regression_X),
        )

        shelf_life_values = np.maximum(
            shelf_life_values,
            0,
        )

        # 2. Spoilage risk prediction
        classification_pipeline = model_service.get_pipeline(
            "classification"
        )

        classification_X = self.transform_features(
            records,
            classification_pipeline,
            "classification",
        )

        classification_model = model_service.get_model(
            "classification"
        )

        def classify_batch():
            return (
                classification_model.predict(classification_X),
                classification_model.predict_proba(classification_X),
            )

        spoilage_predictions, spoilage_probabilities = (
            self.run_model_inference(
                "classification",
                classify_batch,
            )
        )

        # 3. Environmental anomaly prediction
        anomaly_pipeline = model_service.get_pipeline(
            "anomaly"
        )

        anomaly_X = self.transform_features(
            records,
            anomaly_pipeline,
            "anomaly",
        )

        anomaly_model = model_service.get_model(
            "anomaly"
        )

        anomaly_class_index = list(
            anomaly_model.classes_
        ).index(1)

        anomaly_probabilities = self.run_model_inference(
            "anomaly",
            lambda: anomaly_model.predict_proba(
                anomaly_X
            )[:, anomaly_class_index],
        )

        anomaly_threshold = (
            model_service.get_anomaly_threshold()
        )

        anomaly_predictions = (
            anomaly_probabilities >= anomaly_threshold
        ).astype(int)

        # 4. Combine prediction results
        results = []

        for index in range(len(records)):

            results.append({
                "predicted_remaining_shelf_life_days": round(
                    float(shelf_life_values[index]),
                    4,
                ),

                "predicted_spoilage_risk": str(
                    spoilage_predictions[index]
                ),

                "spoilage_prediction_confidence": round(
                    float(
                        np.max(
                            spoilage_probabilities[index]
                        )
                    ),
                    4,
                ),

                "predicted_environmental_anomaly": int(
                    anomaly_predictions[index]
                ),

                "environmental_anomaly_probability": round(
                    float(anomaly_probabilities[index]),
                    4,
                ),

                "anomaly_threshold": anomaly_threshold,
            })

        logger.info(
            "Unified prediction completed for %d records.",
            len(results),
            extra={
                "event": "prediction_inference_completed",
                "request_id": get_request_id(),
                "batch_size": len(results),
            },
        )

        return results


# Shared prediction service instance
prediction_service = PredictionService()
