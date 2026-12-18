# Local container deployment

The API container uses Python 3.14.11, installs only the pinned runtime
dependencies, runs as UID/GID 10001, and starts one Uvicorn worker. Keep one
worker per container: rate-limit counters and monitoring metrics are
process-local.

The image includes only the three model artifacts and three fitted pipelines
loaded by `ModelService`, the anomaly threshold metadata, and the model
provenance manifest. The model directory is about 786 MB on disk; the required
runtime subset is about 194 MB. Robustness models, redundant unfitted
pipelines, datasets, tests, reports, secrets, and the local virtual environment
are excluded.

## CI and reproducibility

GitHub Actions runs the complete Windows-independent pytest suite and a Linux
container smoke test for pull requests and `main`. The container smoke test
builds the Dockerfile, verifies pinned runtime package versions, waits for
Docker health, checks non-root execution and excluded image content, and
checks liveness, readiness, authentication, prediction and metrics.

No deployment workflow uploads the image or deploys to a cloud environment.

## Run with Docker Compose

Set `API_KEY` in the shell or in a local `.env` file. Do not commit `.env`.
Use a unique, randomly generated key for production deployments.

```powershell
$env:API_KEY = "<your-generated-api-key>"
docker compose up --build --wait
```

Compose publishes the API only on the local loopback interface at
`http://127.0.0.1:8000` by default. Override the host port with `HOST_PORT`.
The container health check requires both
`/health/live` and `/health/ready` to succeed; readiness validates that the
models loaded and their metadata fingerprints match.

Prediction requests continue to require the `X-API-Key` header. JSON logs are
written to standard output. Stop the local deployment with:

```powershell
docker compose down
```

## Image contents and model integrity

`.dockerignore` excludes local state and training data from the Docker build
context. The Dockerfile copies only inference code and runtime artifacts.
`ModelService` continues to validate model and pipeline fingerprints against
the included provenance manifest at startup; a mismatch prevents readiness.
