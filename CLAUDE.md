# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A fork (`origin`: `vaishnavi2810-code/MLOps_Assignment01`) of the DADS 7305 / IE 7305 MLOps teaching repo (upstream: `raminmohammadi/MLOps`). It is a collection of **independent, self-contained labs** under `Labs/<Topic>_Labs/<LabN>/` (Airflow, API, Data, Docker, ELK, Experiment Tracking, GCP, GitHub Actions, …), plus `Reading Materials/` (slides/PDFs).

- There is **no repo-wide build, lint, or test entry point.** The root `requirements.txt` (tfx, matplotlib, scipy, seaborn) is not used by any lab. Each lab has its own `requirements.txt` and README; install and run from there.
- Labs do not import from each other. Treat the lab directory you're working in as the unit of change.
- Student work happens on per-lab branches off `main` (e.g. `MLOPS-Lab-02`, used for Github Lab2 and Docker Lab1). `Labs/Github_Labs/Lab2/CLAUDE.md` has detailed, lab-specific guidance — read it before touching Lab2.

## Docker Lab1 (`Labs/Docker_Labs/Lab1`)

Trains a StandardScaler + GradientBoostingClassifier `Pipeline` on the sklearn-bundled Wine dataset inside a `python:3.12-slim` container. `src/train.py` writes `wine_model.joblib` (a dict bundling the pipeline with feature/target names) and `metrics.json` to `$OUTPUT_DIR` (default `/app/output`); `src/predict.py` reads that same bundle, so changing the saved dict's keys means changing both scripts. The container runs as non-root `appuser`, which owns `/app/output`.

```bash
cd Labs/Docker_Labs/Lab1
docker build -t wine-lab1:v1 .
docker run --rm -v "$PWD/output:/app/output" wine-lab1:v1                     # train
docker run --rm -v "$PWD/output:/app/output" wine-lab1:v1 python predict.py   # predict (built-in sample)
docker run --rm -v "$PWD/output:/app/output" wine-lab1:v1 python predict.py 13.2 1.78 ...  # predict on your own 13 feature values
```

Without the volume mount, outputs vanish with the container and `predict.py` exits with "No model". `output/` and `*.tar` are gitignored (lab-local `.gitignore`). No CI workflow builds this lab. The image installs only `src/requirements.txt` (exact-pinned versions) and copies only `src/`, so new dependencies or files must go under `src/`.

## Commands (GitHub Actions labs)

Run these from the **repo root**, matching how CI invokes them:

```bash
# Lab1 – calculator tests
pip install -r Labs/Github_Labs/Lab1/requirements.txt
pytest Labs/Github_Labs/Lab1/test/test_pytest.py
pytest Labs/Github_Labs/Lab1/test/test_pytest.py::test_fun1      # single test
python -m unittest Labs/Github_Labs/Lab1/test/test_unittest.py

# Lab2 – retrain + evaluate (writes artifacts into the CWD; see Lab2/CLAUDE.md)
pip install -r Labs/Github_Labs/Lab2/requirements.txt
ts=$(date '+%Y%m%d%H%M%S')
python Labs/Github_Labs/Lab2/src/train_model.py    --timestamp "$ts"
python Labs/Github_Labs/Lab2/src/evaluate_model.py --timestamp "$ts"

# Lab4 – tests (CI runs these from inside the lab dir)
cd Labs/Github_Labs/Lab4 && pytest test/
```

Test imports use `from src import ...`; they rely on pytest rootdir insertion (Lab1, Lab4) or a manual `sys.path` append (`test_unittest.py`), so lab directories must not gain an `__init__.py` at the lab root. Lab4's tests import `google.cloud.storage` at module level, so they fail at collection unless `Lab4/requirements.txt` is installed.

A local `.venv/` exists at the repo root (Python 3.14), while CI pins 3.8 (Lab1), 3.9 (Lab2), 3.10 (Lab4) and 3.11 (Lab3). The GitHub labs' requirements are unpinned, so local and CI library versions can differ.

## GitHub Actions: two copies of every workflow

Each GitHub lab keeps workflow YAML in `Labs/Github_Labs/LabN/workflows/` — these are **teaching references written for a standalone repo and are never executed**. The workflows that actually run are in `.github/workflows/`, rewritten with monorepo paths (`Labs/Github_Labs/LabN/...`). Changing CI behavior means editing `.github/workflows/`; keep the lab-local copy in sync if it's meant to mirror it.

| `.github/workflows/` file | Trigger | Runs |
| --- | --- | --- |
| `github_lab1_pytest_action.yml` | push `main` | Lab1 pytest, uploads JUnit XML |
| `github_lab2_unittest_action.yml` | push `main` | **Lab1** unittests (misnamed) |
| `github_lab2_model_calibration_on_push.yml` | push `main` | Lab2 retrain → evaluate → commit models/metrics back to `main` |
| `github_lab2_model_calibration.yml` | nightly cron | same as above |
| `github_lab3_gcp_connection.yaml` | nightly cron, manual | Lab3 train & upload to GCS (`GCP_SA_KEY` secret) |
| `ci_cd_pipeline.yml` | push/PR `main`, nightly, manual | Lab4 tests → train → build/push image to Artifact Registry (`GCP_SA_KEY2`, `GCP_PROJECT_ID`, `GCS_BUCKET_NAME`, `VERSION_FILE_NAME` secrets) |

Workflows that push commits back need `permissions: contents: write` on the job. Pushes made with `GITHUB_TOKEN` don't retrigger workflows, so the on-push retrain doesn't loop. All push-triggered workflows only fire on `main`, so nothing runs for pushes to lab branches.

Known issue: in `ci_cd_pipeline.yml`, the Docker step tags with `${{ env.VERSION_FILE_NAME }}`, which is only defined as a step-level env on the training step (not job-wide), and the `IMAGE_NAME` uses `secrets.REGION` while the rest of the workflow uses `env.REGION`.
