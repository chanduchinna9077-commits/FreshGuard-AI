# Phase 9 Implementation Plan

## 1. Repository and artifact readiness

**Objective:** Make artifact storage and ignore rules explicit without uploading
artifacts or changing Git history/remotes.

**Existing files involved:**

- `.gitignore`
- `.dockerignore`
- `models/`

**Files to create:**

- `.gitattributes`

**Files to modify:**

- `.gitignore`
- `README.md`

**Implementation approach:**

- Track `*.joblib` with Git LFS.
- Keep JSON metadata, source and test code under normal Git.
- Ignore generated data, reports, artifacts, AWS/legacy directories and
  environment variants.
- Do not stage or upload artifacts.
- Do not change branch tracking or remotes.

**Validation:**

- `git check-attr filter -- models/**/*.joblib`
- `git lfs ls-files` before upload.
- Verify no `.env`, `.venv`, tests, datasets or reports become image/context
  inputs.

**Risks:**

- Git LFS pointer-only checkouts require LFS quotas and network access.
- LFS does not retroactively remove large blobs from old history.

## 2. GitHub Actions test CI

**Objective:** Run the full test suite on pull requests and `main`.

**Existing files involved:**

- `requirements.txt`
- `requirements-dev.txt`
- `tests/`
- `.python-version`

**Files to create:**

- `.github/workflows/ci.yml`

**Implementation approach:**

- Use Python 3.14.11.
- Install runtime and development requirements.
- Set a test-only API key from workflow environment.
- Run pytest with JUnit output.
- Grant read-only contents permission.
- Upload test results only as CI artifacts.

**Validation:**

- Workflow syntax parses.
- 66 tests execute.
- No API key or secret is printed.

**Risks:**

- Setup-Python availability for Python 3.14.11.
- Future pinned packages may require platform-specific wheels.

## 3. Docker build and smoke automation

**Objective:** Reproduce the Docker build and verify startup/health/auth/metrics.

**Existing files involved:**

- `Dockerfile`
- `compose.yaml`
- `src/api/main.py`
- `models/`

**Files to modify:**

- `docs/deployment.md`

**Implementation approach:**

- Build the image from the Dockerfile.
- Start one container with a test-only API key.
- Wait for liveness and readiness.
- Verify expected UID/GID.
- Verify unauthenticated prediction is 401.
- Verify authenticated prediction is 200.
- Verify `/metrics` is 200.
- Verify forbidden files/directories are absent.
- Inspect container logs for startup failures.

**Validation:**

- Actual Docker daemon commands must complete in CI.
- Container health must become healthy.
- Model metadata startup integrity must pass.

**Risks:**

- Docker engine availability in the local Windows environment.
- Image build time and 194 MiB runtime artifact size.

## 4. Security automation

**Objective:** Add dependency, secret and image scanning with minimal permissions.

**Existing files involved:**

- `requirements.txt`
- `requirements-dev.txt`
- `Dockerfile`

**Files to create:**

- `.github/workflows/security.yml`
- `.github/dependabot.yml`

**Implementation approach:**

- Run pip-audit against pinned requirements.
- Run Gitleaks for secret patterns.
- Build and scan the Docker image with Trivy.
- Configure Dependabot for pip and GitHub Actions only.
- Use read-only permissions for ordinary pull requests.

**Validation:**

- Dependency, secret and image scans execute.
- Any findings are explicit and do not include secret values.
- Fork PRs receive no write permissions or secrets.

**Risks:**

- Existing vulnerabilities may require dependency updates.
- Full Trivy and pip-audit databases require network access.
- Scanner findings may initially block the workflow.

## 5. End-to-end CI/CD verification

**Objective:** Verify the workflows against pull requests and `main`.

**Existing files involved:**

- `.github/workflows/`
- `docs/`

**Implementation approach:**

- Validate workflow YAML before a push.
- Run pull-request and main-branch workflow checks.
- Keep deployment manual or absent; no cloud deployment is included.
- Update CI/CD documentation with exact commands and limits.

**Validation:**

- Test workflow passes.
- Docker workflow passes.
- Security workflow produces visible reports.
- No AWS or remote deployment configuration is added.
