# Model and data version management

FreshGuard AI stores runtime model provenance in
`models/model_metadata.json`. `ModelMetadataService` reads and writes this
manifest, while `ModelService` validates it against the loaded model and
preprocessing artifacts before marking resources ready.

Each model record contains:

- A model version derived from the SHA-256 digest of its serialized artifact.
- The model class/name, training dataset path, dataset version and SHA-256
  fingerprint.
- Training timestamp and selected estimator/training configuration.
- Evaluation metrics and the report that produced them.
- Preprocessing artifact version, input feature names and transformed feature
  names.

Model and preprocessing digests are validated at startup. A mismatch prevents
the application from serving predictions rather than silently associating
metadata with a different artifact. Dataset files do not need to be shipped
with the inference service; their recorded fingerprints identify the data used
for training.

The original training run did not persist its timestamp or a formal model
version. Its manifest record therefore uses a content-derived version and
leaves the historical training timestamp unset. New training runs write a UTC
timestamp and refresh model metadata automatically.

## Git LFS staging

Model binaries are covered by the repository `.gitattributes` policy:

- Keep `models/**/*.joblib` artifacts in Git LFS.
- Keep `models/model_metadata.json` and
  `models/anomaly/final_anomaly_detector_metadata.json` in normal Git.
- The documented runtime staging subset is the three runtime models, three
  fitted pipelines, and the two JSON metadata files copied by the Dockerfile.
- Redundant anomaly variants, unfitted pipelines and regression robustness
  artifacts are not required for inference and should not be staged for the
  runtime release.

GitHub CI checkouts must enable LFS so binary artifacts are hydrated instead
of downloaded as pointers. No artifact upload or LFS migration is part of this
repository automation.

Current evaluation reports are based on synthetic records and labels. Those
metrics do not demonstrate real-world food-safety performance.
