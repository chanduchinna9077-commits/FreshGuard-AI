"""Persist and validate provenance metadata for trained model artifacts."""

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import tempfile


logger = logging.getLogger("freshguard.model_metadata")

METADATA_SCHEMA_VERSION = 1


def _json_safe(value):
    """Convert common estimator and NumPy values to JSON-compatible values."""

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite values cannot be stored in metadata.")

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if hasattr(value, "item"):
        return _json_safe(value.item())

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    raise TypeError(
        f"Unsupported metadata value type: {type(value).__name__}"
    )


class ModelMetadataService:
    """Read, persist, and validate model and dataset provenance records."""

    def __init__(self, metadata_path=None, project_root=None):
        self.project_root = (
            Path(project_root).resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[2]
        )
        self.metadata_path = (
            Path(metadata_path).resolve()
            if metadata_path is not None
            else self.project_root / "models" / "model_metadata.json"
        )

    @staticmethod
    def fingerprint(path):
        """Return a SHA-256 digest for a file using bounded memory."""

        digest = hashlib.sha256()

        with Path(path).open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    def _relative_path(self, path):
        path = Path(path).resolve()

        try:
            return path.relative_to(self.project_root).as_posix()
        except ValueError:
            return str(path)

    def load_metadata(self):
        """Load the manifest and reject unsupported or malformed versions."""

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Model metadata manifest not found: {self.metadata_path}"
            )

        with self.metadata_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        if not isinstance(manifest, dict):
            raise ValueError("Model metadata manifest must be an object.")

        if manifest.get("schema_version") != METADATA_SCHEMA_VERSION:
            raise ValueError(
                "Unsupported model metadata schema version."
            )

        models = manifest.get("models")
        if not isinstance(models, dict):
            raise ValueError(
                "Model metadata manifest must include a models object."
            )

        return manifest

    def get_model_metadata(self, model_name=None):
        """Return a copy of one model record or all model records."""

        models = self.load_metadata()["models"]

        if model_name is None:
            return deepcopy(models)

        try:
            return deepcopy(models[model_name])
        except KeyError as exc:
            raise KeyError(
                f"Metadata for model '{model_name}' is unavailable."
            ) from exc

    def validate_resources(self, manifest, models, pipelines):
        """Ensure manifest fingerprints and schemas match loaded resources."""

        records = manifest["models"]

        for name in ("regression", "classification", "anomaly"):
            if name not in records:
                raise ValueError(
                    f"Metadata for model '{name}' is missing."
                )

            record = records[name]
            artifact = record.get("artifact", {})
            pipeline_record = record.get("preprocessing", {})
            training_record = record.get("training", {})
            dataset_record = training_record.get("dataset", {})

            artifact_path = self.project_root / artifact.get("path", "")
            pipeline_path = self.project_root / pipeline_record.get(
                "artifact_path", ""
            )

            if not artifact_path.is_file():
                raise FileNotFoundError(
                    f"Model artifact listed in metadata is missing: "
                    f"{artifact_path}"
                )

            if not pipeline_path.is_file():
                raise FileNotFoundError(
                    f"Pipeline artifact listed in metadata is missing: "
                    f"{pipeline_path}"
                )

            artifact_hash = self.fingerprint(artifact_path)
            if artifact_hash != artifact.get("sha256"):
                raise ValueError(
                    f"Model artifact fingerprint mismatch for '{name}'."
                )

            if record.get("version") != f"sha256:{artifact_hash}":
                raise ValueError(
                    f"Model version mismatch for '{name}'."
                )

            pipeline_hash = self.fingerprint(pipeline_path)
            if pipeline_hash != pipeline_record.get("sha256"):
                raise ValueError(
                    f"Pipeline fingerprint mismatch for '{name}'."
                )

            if pipeline_record.get("version") != (
                f"sha256:{pipeline_hash}"
            ):
                raise ValueError(
                    f"Pipeline version mismatch for '{name}'."
                )

            dataset_hash = dataset_record.get("sha256")
            if dataset_record.get("version") != f"sha256:{dataset_hash}":
                raise ValueError(
                    f"Dataset version mismatch for '{name}'."
                )

            model_features = list(
                getattr(models[name], "feature_names_in_", [])
            )
            pipeline_features = list(
                pipelines[name].get_feature_names_out(
                    list(pipelines[name].feature_names_in_)
                )
            )

            if pipeline_record.get("input_features") != list(
                pipelines[name].feature_names_in_
            ):
                raise ValueError(
                    f"Pipeline input schema mismatch for '{name}'."
                )

            if pipeline_record.get("transformed_features") != (
                [str(feature) for feature in pipeline_features]
            ):
                raise ValueError(
                    f"Pipeline transformed schema mismatch for '{name}'."
                )

            if model_features and model_features != [
                str(feature) for feature in pipeline_features
            ]:
                raise ValueError(
                    f"Model feature schema mismatch for '{name}'."
                )

    def record_model(
        self,
        model_name,
        display_name,
        model,
        artifact_path,
        dataset_path,
        pipeline,
        pipeline_path,
        training_configuration,
        metrics,
        evaluation_report_path,
        training_timestamp_utc=None,
        provenance="recorded",
        dataset_kind="synthetic",
    ):
        """Add or replace one model record and atomically persist the manifest."""

        artifact_path = Path(artifact_path).resolve()
        dataset_path = Path(dataset_path).resolve()
        pipeline_path = Path(pipeline_path).resolve()

        for required_path in (
            artifact_path,
            dataset_path,
            pipeline_path,
        ):
            if not required_path.is_file():
                raise FileNotFoundError(required_path)

        if training_timestamp_utc is None and provenance == "recorded":
            training_timestamp_utc = datetime.now(
                timezone.utc
            ).isoformat()

        artifact_hash = self.fingerprint(artifact_path)
        dataset_hash = self.fingerprint(dataset_path)
        pipeline_hash = self.fingerprint(pipeline_path)
        input_features = [
            str(feature) for feature in pipeline.feature_names_in_
        ]
        transformed_features = [
            str(feature)
            for feature in pipeline.get_feature_names_out(input_features)
        ]

        record = {
            "model_name": display_name,
            "version": f"sha256:{artifact_hash}",
            "model_class": type(model).__name__,
            "artifact": {
                "path": self._relative_path(artifact_path),
                "sha256": artifact_hash,
            },
            "training": {
                "timestamp_utc": training_timestamp_utc,
                "provenance": provenance,
                "dataset": {
                    "kind": dataset_kind,
                    "version": f"sha256:{dataset_hash}",
                    "training_data_path": self._relative_path(dataset_path),
                    "sha256": dataset_hash,
                },
                "configuration": _json_safe(training_configuration),
            },
            "evaluation": {
                "metrics": _json_safe(metrics),
                "report_path": self._relative_path(
                    evaluation_report_path
                ),
                "data_note": (
                    "Metrics are from synthetic data and do not "
                    "demonstrate real-world food-safety performance."
                ),
            },
            "preprocessing": {
                "version": f"sha256:{pipeline_hash}",
                "artifact_path": self._relative_path(pipeline_path),
                "sha256": pipeline_hash,
                "input_features": input_features,
                "transformed_features": transformed_features,
            },
        }

        if self.metadata_path.exists():
            manifest = self.load_metadata()
        else:
            manifest = {
                "schema_version": METADATA_SCHEMA_VERSION,
                "models": {},
            }

        manifest["models"][model_name] = record
        self._write_manifest(manifest)

        logger.info(
            "Model metadata recorded model=%s version=%s",
            model_name,
            record["version"],
        )

        return deepcopy(record)

    def _write_manifest(self, manifest):
        """Atomically persist metadata so a partial write cannot corrupt it."""

        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.metadata_path.parent,
                prefix=f".{self.metadata_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                json.dump(manifest, file, indent=2, sort_keys=True)
                file.write("\n")

            os.replace(temporary_path, self.metadata_path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


model_metadata_service = ModelMetadataService()
