import json

import pytest

from src.services.model_metadata import ModelMetadataService
from src.services.model_service import model_service


class DummyPipeline:
    feature_names_in_ = ["raw_feature"]

    def get_feature_names_out(self, input_features):
        assert input_features == self.feature_names_in_
        return ["scaled__raw_feature"]


class DummyModel:
    feature_names_in_ = ["scaled__raw_feature"]


def build_metadata(tmp_path):
    root = tmp_path
    dataset = root / "data" / "train.csv"
    dataset.parent.mkdir(parents=True)
    dataset.write_bytes(b"training-data")
    service = ModelMetadataService(
        metadata_path=root / "models" / "model_metadata.json",
        project_root=root,
    )
    model = DummyModel()
    pipeline = DummyPipeline()

    models = {}
    pipelines = {}
    for model_name in ("regression", "classification", "anomaly"):
        artifact = root / "models" / f"{model_name}.joblib"
        pipeline_artifact = (
            root / "models" / f"{model_name}_pipeline.joblib"
        )
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(f"{model_name}-model".encode())
        pipeline_artifact.write_bytes(
            f"{model_name}-pipeline".encode()
        )
        service.record_model(
            model_name=model_name,
            display_name="Test Estimator",
            model=model,
            artifact_path=artifact,
            dataset_path=dataset,
            pipeline=pipeline,
            pipeline_path=pipeline_artifact,
            training_configuration={"random_state": 42},
            metrics={"metric": 0.1},
            evaluation_report_path=root / "reports" / "metrics.csv",
            training_timestamp_utc="2026-01-01T00:00:00+00:00",
        )
        models[model_name] = model
        pipelines[model_name] = pipeline

    return service, model, pipeline, models, pipelines


def test_record_model_persists_fingerprints_and_feature_schema(tmp_path):
    service, _, _, _, _ = build_metadata(tmp_path)

    loaded = service.get_model_metadata("regression")

    assert loaded["version"].startswith("sha256:")
    assert loaded["training"]["dataset"]["version"].startswith(
        "sha256:"
    )
    assert len(loaded["training"]["dataset"]["sha256"]) == 64
    assert loaded["training"]["timestamp_utc"] == (
        "2026-01-01T00:00:00+00:00"
    )
    assert loaded["preprocessing"]["input_features"] == ["raw_feature"]
    assert loaded["preprocessing"]["transformed_features"] == [
        "scaled__raw_feature"
    ]
    assert loaded["evaluation"]["metrics"] == {"metric": 0.1}


def test_runtime_validation_detects_artifact_drift(tmp_path):
    service, _, _, models, pipelines = build_metadata(tmp_path)
    manifest = service.load_metadata()
    service.validate_resources(
        manifest,
        models,
        pipelines,
    )

    artifact = tmp_path / "models" / "regression.joblib"
    artifact.write_bytes(b"changed-model")

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        service.validate_resources(
            manifest,
            models,
            pipelines,
        )


def test_manifest_rejects_unsupported_schema_version(tmp_path):
    path = tmp_path / "model_metadata.json"
    path.write_text(
        json.dumps({"schema_version": 99, "models": {}}),
        encoding="utf-8",
    )
    service = ModelMetadataService(
        metadata_path=path,
        project_root=tmp_path,
    )

    with pytest.raises(ValueError, match="schema version"):
        service.load_metadata()


def test_model_service_exposes_registered_model_metadata():
    model_service.load_resources()
    try:
        metadata = model_service.get_model_metadata("anomaly")

        assert metadata["model_name"] == "Extra Trees"
        assert metadata["training"]["provenance"] == (
            "legacy_unrecorded"
        )
        assert metadata["training"]["timestamp_utc"] is None
        assert metadata["evaluation"]["metrics"]["average_precision"] == 1.0
    finally:
        model_service.clear_resources()
