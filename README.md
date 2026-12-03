# GENIE-Forensics â€” Structured Research Project

**Version 0.2.0. Generated source, not executed or validated. Not all research phases are complete.**

This repository contains a multimodal research implementation plus explicit integration boundaries. No pretrained GENIE weights, labeled dataset, successful CI run, measured accuracy, or legal certification is supplied. Unsupported capabilities fail or return unknown rather than producing simulated findings.

## Structure

```text
genie-forensics/
  src/genie/             # preprocessing, models, training, inference, API, reporting, security
  tools/                 # isolated SteganoGAN adapter, data generation, TSA, robustness
  frontend/              # React/Vite research dashboard
  tests/                 # starter regression/contract tests
  configs/               # research configuration
  docs/                  # phase status, contracts, security limitations
  .github/workflows/     # Python checks and frontend build
  Dockerfile
  compose.yaml
  pyproject.toml
```

## Installation and verification

Use Python 3.11, Node.js 22, and a CPU environment initially. GPU installation should follow PyTorch's official instructions for your CUDA platform. Install only from trusted package sources; dependency ranges are not a reproducible lockfile.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install -e '.[dev]'
python -m compileall src tools tests
ruff check --select E9,F63,F7,F82 src tools tests
pytest -q
python -m pip freeze > requirements.lock.txt
cd frontend
npm install
npm run build
cd ..
```

These checks have **not** been run by the authoring assistant. Resolve failures before training. Commit reviewed lockfiles once the environment passes. Run dependency audits before deployment. There is no type-check configuration or full integration-test coverage yet.

## Windows API Test Sandbox Note

`tests/test_api.py` uses FastAPI `TestClient` (backed by `anyio` / Windows `ProactorEventLoop` `socket.socketpair()` on loopback `127.0.0.1`), which blocks inside restricted Windows sandboxes. Run `tests/test_api.py` outside the sandbox:

```bash
py -m pytest tests/test_api.py -q --tb=short
```

Inside a restricted Windows sandbox, run the remaining suite with:

```bash
py -m pytest tests/ --ignore=tests/test_api.py -q --tb=short
```

## Dataset

Prepare a CSV with `path,label,source_id,split,family,sha256`. Paths resolve relative to the CSV; SHA-256 must match actual media bytes. Label 0 is a controlled cover; label 1 is verified stego. Splits are `train`, `val`, `test`, and optionally `holdout`. Assign source groups approximately 70/15/15 before generation; reserve separate sources for holdout. Keep originals, derivatives, related sessions, and near-duplicates in one split. Exact hash checks do not detect perceptual duplicates.

```csv
path,label,source_id,split,family,sha256
covers/a.png,0,source-a,train,cover,REPLACE_WITH_ACTUAL_SHA256
stego/a.png,1,source-a,train,steganogan-dense,REPLACE_WITH_ACTUAL_SHA256
```

The example is not a usable dataset. Every training/validation modality needs both classes. Audio/video training assumes the label applies to every sampled segment/frame. For sparse payloads this assumption fails: implement supervised region labels or a validated multiple-instance training approach before using those samples. Center-cropped images have the same constraint.

The isolated SteganoGAN adapter creates image pairs only. Supply your own legally usable media, reviewed embedder environment, and actual tool version. Its official README specifies legacy PyTorch 1.0.0; do not install it into the detector environment.

```bash
python tools/generate_images.py --covers covers.csv --output data/image-v1 --embedder-python /path/to/legacy/python --tool-version YOUR_REVIEWED_COMMIT
```

`covers.csv` needs `path,source_id,split`. Generation validates round-trip recovery; provenance stores parameters and hashes. Review all outputs and matched clean processing controls. Audio/video/diffusion embedding adapters are not included.

## Training and evaluation

Set a meaningful `dataset_version` in `configs/research.json`. Choose `branch` as `spatial` or `dual` for an ablation. Train separate modality models first if debugging is difficult; one mixed-data checkpoint can use the shared model for all trained modalities.

```bash
genie train --manifest data/image-v1/manifest.csv --config configs/research.json --output runs/baseline
genie evaluate --manifest data/image-v1/manifest.csv --checkpoint runs/baseline/best.pt --split test > metrics.json
genie analyze --input evidence.png --checkpoint runs/baseline/best.pt --output work --analyst researcher --case demo
genie batch --input evidence-folder --checkpoint runs/baseline/best.pt --output work
python tools/robustness_images.py --manifest data/image-v1/manifest.csv --checkpoint runs/baseline/best.pt --output robustness.json
```

Output directories for training must be new. Checkpoints record configuration, training-manifest hash, families, and supported modalities. v0.1 standalone checkpoints are incompatible: preserve the old project; this is a new architecture requiring retraining. Scores are uncalibrated. The attribution head is closed-set and has no reliable unknown-family rejection. Video aggregates sampled frame logits, not learned motion features. Audio analyzes a bounded prefix using resampled mono STFT magnitude. Image analysis uses only a center crop.

## API and dashboard

Generate a strong random token locally; do not commit it.

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
# Linux/macOS: set to the generated token, not the literal placeholder.
export GENIE_API_TOKEN='YOUR_GENERATED_TOKEN'
export GENIE_CHECKPOINT='runs/baseline/best.pt'
uvicorn genie.api:app --host 127.0.0.1 --port 8000 --workers 1
# Separate terminal:
cd frontend
npm run dev
```

Open the local URL printed by Vite. Enter the token, upload media, and download reports. API docs are at `http://127.0.0.1:8000/docs`. Missing checkpoints yield an explicit error; the app does not invent detections. Keep the API local. Only one worker is supported; there is no durable queue or multi-user RBAC.

Alternatively, after training and setting the token:

```bash
docker compose up --build
```

The container is CPU-only. Run the UI locally; it proxies to port 8000. API uploads are temporary and deleted after analysis; preserve original evidence independently in an approved evidence store. CLI analysis leaves originals untouched. Hashes alone do not establish custody.

## Optional cryptography and timestamps

Provision and pin reviewed compatible `liboqs` and `liboqs-python` separately. Python import is `oqs`; do not install an unrelated similarly named package. Check enabled signature mechanisms. OQS is a research integration here, not a FIPS-validated module or production key manager.

```bash
genie keygen --keys keys/research
genie sign --bundle work/ANALYSIS_UUID --keys keys/research
genie verify --bundle work/ANALYSIS_UUID --trusted-public-key keys/research/public.key
genie audit-verify --database work/audit.sqlite3
python tools/timestamp.py --bundle work/ANALYSIS_UUID --tsa-url https://YOUR-TSA-ENDPOINT --ca-file trusted-ca.pem --tsa-chain tsa-chain.pem
```

Replace placeholders. Timestamping needs OpenSSL, a permitted TSA endpoint, and independently trusted certificates. It is separate from signing and not automatically PQC-secure. Detached artifacts do not rewrite the report's original unsigned/unavailable status. File-based secret keys require OS ACL review, especially on Windows; use a proper key manager for real deployment.

See `docs/PHASE_STATUS.md` and `docs/SECURITY.md` before extending or using this code.
