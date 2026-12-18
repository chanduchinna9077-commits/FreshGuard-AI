import pandas as pd

from src.services.model_service import model_service
from src.services.prediction_service import PredictionService


def test_transform_features_preserves_pipeline_feature_names():
    model_service.load_resources()

    try:
        pipeline = model_service.get_pipeline("regression")
        service = PredictionService()

        record = {
            feature: (
                "strawberry"
                if feature == "product_type"
                else 1.0
            )
            for feature in pipeline.feature_names_in_
        }

        transformed = service.transform_features(
            [record],
            pipeline,
            "regression",
        )

        model = model_service.get_model("regression")

        assert isinstance(transformed, pd.DataFrame)
        assert list(transformed.columns) == list(
            model.feature_names_in_
        )
    finally:
        model_service.clear_resources()
