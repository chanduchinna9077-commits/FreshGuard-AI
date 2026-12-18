# Phase 9 Audit Report

Audit date: 2026-12-18

## Scope and methodology

This report is based on direct inspection of the local repository, current
working tree, local Git metadata, GitHub remote metadata, model files,
runtime configuration, test modules, Docker configuration and application
source. It does not assume unexecuted deployment steps succeeded.

## Current project status

The implementation is substantial and the core API, model services,
observability, Docker and test suites are present. The current Windows test
suite was executed and passed: **66 tests passed, 1 deprecation warning**.
All six registered model/pipeline metadata digests in
`models/model_metadata.json` match their files. Compose configuration also
parses successfully.

Docker engine verification remains blocked in the current environment:
Docker Desktop/engine access was unavailable, so no clean rebuild or container
smoke test has been claimed as passing.

## Completed functionality

- **Already complete:** Phase 1 project foundation.
- **Already complete:** Synthetic data engineering and preprocessing.
- **Already complete:** Three-model prediction architecture.
- **Already complete:** FastAPI prediction, authentication, validation and
  inventory decision integration.
- **Already complete:** Startup model loading and SHA-256 artifact validation.
- **Already complete:** Health, readiness and metrics endpoints.
- **Already complete:** Structured JSON logging and request IDs.
- **Already complete:** Process-local bounded metrics and rate limiting.
- **Already complete:** Dockerfile and Compose configuration.
- **Already complete:** Non-root container UID/GID 10001 configuration.
- **Already complete:** Windows pytest suite with 66 tests.

## Verified findings

| Severity | Finding | Evidence / status |
|---|---|---|
| Critical | The local branch tracks the old repository. | `main` has `old-repo/main` as its upstream; `origin` is the current FreshGuard-AI repository. Repointing the tracking branch and reconciliation require explicit approval. |
| Critical | Model artifacts are not yet configured or tracked in Git LFS. | `git lfs ls-files` returned no tracked files; no `.gitattributes` file exists. |
| High | The repository has significant uncommitted work. | Phase 8 Docker files, models, API code, tests and reports are untracked or modified. |
| High | There is a large uncommitted artifact set. | 16 model files total 785.67 MiB; the Docker runtime subset is approximately 193.75 MiB. |
| High | The remote repository is not reconciled with local work. | `origin/main` is an unrelated README-only commit; local `main` is 12 commits ahead and 1 commit behind in the observed ref comparison. |
| High | Docker build and runtime verification are not complete in this environment. | Docker engine access and clean rebuild could not be verified. |
| High | README and repository content contain AWS references. | The README lists AWS S3/Lambda/API Gateway and an untracked `aws/` directory exists. AWS must not be used in the project or CI/CD implementation. |
| Medium | CI/CD automation is absent locally and remotely. | No `.github` directory or workflows exist. |
| Medium | `.gitignore` does not cover all generated and sensitive project state. | It ignores `.env` and `.venv` but not `.env.*`, `aws/`, `data/processed/`, `reports/`, `artifacts/`, or `frontend/`/`backend/` directories. |
| Medium | Coverage reporting and coverage thresholds are absent. | `requirements-dev.txt` has test tools but no coverage package or CI coverage gate. |
| Medium | Docker scan, dependency scan and secret scan workflows are absent. | No pip-audit, Trivy, Gitleaks or Dependabot configuration exists. |
| Medium | Documentation contains outdated AWS/deployment claims. | README project status and AWS stack entries do not match the current Docker-first implementation. |
| Low | Dockerfile pins a future runtime with a moving upstream image. | `python:3.14.11-slim` is intended, but a clean rebuild must verify package availability and actual installed versions. |
| Low | Runtime metrics are process-local and not external. | One worker is intentional; Prometheus or exporter infrastructure is not present. |
| Already complete | Runtime dependencies are fully pinned. | `requirements.txt` contains 25 exact `==` pins and local `pip check` found no conflicts. |
| Already complete | Model and pipeline artifact integrity is implemented. | Startup validates SHA-256, versions and feature schemas. All current fingerprints match. |
| Already complete | Docker build context excludes secrets and generated state. | `.dockerignore` excludes `.env*`, `.venv`, tests, data, reports, artifacts and redundant model variants. |

## Model artifact storage implications

Git LFS is suitable for the 14 `.joblib` model and pipeline files:

- Best suited for large binary artifacts.
- Normal Git remains appropriate for JSON metadata and source code.
- Runtime subset: 193.75 MiB.
- Full model directory: 785.67 MiB.
- The 16 files currently include 14 `.joblib` files and 2 JSON metadata files.
- Git LFS quota, available bandwidth and repository storage are not known
  because they require account/authenticated repository settings. Upload must
  remain blocked until quota is verified.

The highest-risk Git operation is the first push of LFS artifacts. No LFS
objects should be uploaded during this audit or implementation phase.

## Docker and CI implications

- The Dockerfile is a targeted build: it copies three runtime models,
  three fitted pipelines and two JSON metadata files.
- The build context should remain `.dockerignore`-controlled.
- CI needs Linux Docker, test-only API key configuration and a real container
  health/readiness smoke test.
- The model metadata and Docker smoke tests must remain independent of
  datasets and reports.
- Docker verification cannot be claimed until the engine is available.

## Security concerns

- `.env` is present locally and ignored, but must never be committed.
- `.env.example` contains only a placeholder key.
- Public repository status increases the importance of secret scanning and
  history review.
- The 66-test suite includes authentication and validation coverage.
- Dependency vulnerability automation is missing.
- Docker image scanning is missing.
- GitHub Actions must use read-only contents permissions and separate
  fork-PR handling.

## Missing tests

The current suite contains 66 pytest tests across 13 modules. Potential future
coverage gaps include:

- A real Docker startup/health smoke test in CI.
- Model artifact-size and LFS pointer clean-clone tests.
- Container image exclusion verification.
- Container non-root UID verification.
- Metrics endpoint response shape in a running container.
- Scheduled dependency and image vulnerability scans.
- Branch/repository reconciliation checks.

## Remaining implementation modules

1. Repository and Git readiness configuration, excluding push, commit and
   branch reconciliation.
2. GitHub Actions CI test workflow.
3. Docker build and container smoke workflow.
4. Dependency, secret and container vulnerability automation.
5. Dependabot configuration.
6. CI/CD documentation and reproducibility updates.
