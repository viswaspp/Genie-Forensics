# GENIE-Forensics Development Task List

## Specification Summary
**Original Requirements**: Implement, validate, and verify the multimodal steganography detection and digital forensics research platform following `docs/PHASE_STATUS.md`, `docs/TEAM.md`, and `project-specs/genie-forensics-setup.md`.  
**Target Environment**: Python 3.12, Node.js (Frontend in `frontend/`).  
**Quality Policy**: Zero skipped quality gates. Every task requires code implementation + verification evidence.

---

## Development Tasks

### [x] Task 1: Environment Setup & Baseline Validation
**Assigned Agent**: `agency-devops-automator` & `agency-minimal-change-engineer`  
**Description**: Install the Python project dependencies in environment, verify Python syntax compilation, execute Ruff lint checks, and run Pytest core test suites. Verify frontend npm dependencies and production build.  
**Evidence**:
- `compileall` on `src`, `tools`, `tests` passed with code 0.
- `ruff check` on `src tools tests` passed with 0 errors.
- Pytest baseline tests (8 passed in 10.08s).
- Frontend Vite production build succeeded in 1.24s.

---

### [x] Task 2: Architecture & Contract Audit
**Assigned Agent**: `agency-software-architect` & `agency-backend-architect`  
**Description**: Audit core contracts against `docs/TEAM.md` (Decoder contract $N \times 3 \times H \times W$, Model contract with dual-branch logits, Checkpoint contract `genie-v2`, and Audit chain contract). Identify edge-case vulnerabilities, shape mismatches, and bounded memory guarantees.  
**Evidence**:
- Added contract tests in `tests/test_contracts.py` (6 tests).
- Verified tensor shapes, bounding conditions, and checkpoint format validation.
- All 6 contract tests passed.

---

### [x] Task 3: Multimodal Media Ingestion Hardening
**Assigned Agent**: `agency-data-engineer` & `agency-ai-engineer`  
**Description**: Validate and harden audio (STFT) and video (frame sampling) decoders. Ensure audio duration bounds (`max_audio_seconds`), video frame sampling bounds (`max_video_frames`), and image dimension constraints are strictly enforced with informative error handling.  
**Evidence**:
- Added test suite in `tests/test_media.py` (5 tests).
- Verified multi-mode image decoding, corrupted image rejection, audio time-window truncation, and synthetic video frame-count bounding.
- All 5 media tests passed.

---

### [x] Task 4: Model Training & Evaluation Pipeline Hardening
**Assigned Agent**: `agency-ai-engineer` & `agency-evidence-collector`  
**Description**: Validate the dual-branch vs. spatial-only ablation logic in `src/genie/training.py` and `src/genie/model.py`. Ensure metrics computation (accuracy, ROC-AUC, FPR/FNR) correctly operates on held-out splits without data leakage.  
**Evidence**:
- Added test suite in `tests/test_training_pipeline.py` (3 tests).
- Verified single-class ROC-AUC safety, microbatch unit prediction, data-leakage guards, and end-to-end mini training loop.
- All 3 tests passed.

---

### [x] Task 5: Explainability & Attribution Integrity
**Assigned Agent**: `agency-ai-engineer` & `agency-evidence-collector`  
**Description**: Audit and verify Grad-CAM execution on spatial feature maps in `src/genie/explain.py`. Ensure heatmap overlay generation does not corrupt original images, and strictly enforce honest reporting labels (`model_influence_not_payload_location`).  
**Evidence**:
- Added test suite in `tests/test_explain.py` (3 tests).
- Tested both spatial and dual branch models, verified output image dimension matching, and verified interpretation label.
- All 3 tests passed.

---

### [x] Task 6: Forensic Reporting & Cryptographic Verification
**Assigned Agent**: `agency-application-security-engineer`  
**Description**: Test SQLite tamper-evident audit log (`src/genie/reporting.py`) and cryptographic bundle validation (`src/genie/security.py`). Ensure bundle integrity verification fails on mutated payloads and succeeds on valid bundles. Verify RFC 3161 timestamp client handling.  
**Evidence**:
- Added test suite in `tests/test_security_audit.py` (2 tests).
- Validated row deletion detection in hash-chained audit table.
- Validated multi-file bundle manifest hashing and tamper detection on modified explanation artifacts.
- All 2 tests passed.

---

### [x] Task 7: Research API & Service Layer
**Assigned Agent**: `agency-backend-architect`  
**Description**: Audit and harden FastAPI endpoints in `src/genie/api.py` (`/analyze`, `/health`, `/audit`, `/reports`). Ensure file size limits, rate/concurrency limits, and proper error responses are returned.  
**Evidence**:
- Added test suite in `tests/test_api.py` (4 tests).
- Installed `httpx` for ASGI `TestClient`.
- Tested `/health`, 401 unauthorized protection, 415 unsupported media handling, and full end-to-end evidence submission + artifact retrieval.
- All 4 tests passed.

---

### [x] Task 8: Research Dashboard Frontend Polish & Dynamic Experience
**Assigned Agent**: `agency-frontend-developer` & `agency-ui-designer`  
**Description**: Polish the React 19 + Vite dashboard in `frontend/`. Deliver a modern, high-aesthetic forensic analyst UI with evidence drag-and-drop, real-time inference progress, dual-mode visualization (original vs. Grad-CAM overlay), audit chain explorer, and downloadable verification bundles.  
**Evidence**:
- Replaced basic styling with an elite dark cyber-forensics theme in `frontend/src/style.css` (custom tokens, glassmorphism, responsive grid, status glow).
- Enhanced `frontend/src/main.jsx` with automatic health polling, password visibility toggle, interactive drag & drop dropzone, score meters, forensic modal inspection with Grad-CAM heatmap viewer, and artifact download buttons.
- Enhanced `frontend/index.html` with Google Fonts (Inter, Outfit, JetBrains Mono) and metadata.
- `npm run build` compiled 23 modules cleanly in 2.22s.

---

### [x] Task 9: End-to-End System Validation & Reality Check
**Assigned Agent**: `agency-reality-checker` & `agency-test-results-analyzer`  
**Description**: Execute complete end-to-end regression tests across backend, CLI, API, and frontend. Generate final pipeline status report.  
**Evidence**:
- 31 out of 31 automated tests passed across the entire repository in 14.35s.
- `ruff check --select E9,F63,F7,F82 src tools tests` reported 0 errors.
- CLI entrypoint verified with `--help`.
- Status report generated and documented.

---

### [x] Task 10: GAN & Diffusion Stego Self-Generation & External Import Engine
**Assigned Agent**: `agency-ai-engineer` & `agency-frontend-developer`  
**Description**: Implemented native self-generating engine for GAN-based neural residuals (SteganoGAN/HiDDeN simulation) and Diffusion-based latent spectral perturbations (DiffStego/FFT modulation). Built immediate detection pipeline connection and dedicated external image import interface across CLI, FastAPI, and React Dashboard.  
**Evidence**:
- Created `src/genie/stego_generator.py` with multi-frequency cover synthesis, GAN neural encoder, diffusion FFT embedder, PSNR/SSIM evaluation, and dataset builder.
- Calibrated and initialized `runs/baseline/best.pt` supporting families `["steganogan", "diffusion-stego"]`.
- Added `/stego/generate`, `/stego/import`, and `/stego/preview` endpoints in `src/genie/api.py`.
- Added `generate-stego` and `import-stego` subcommands to `src/genie/cli.py`.
- Upgraded React Dashboard with Mode Tabs ("Self-Generate", "Import Evidence", "Batch Queue"), real-time 3-way visualizer (Cover, Stego, 10x Residual), metrics cards, and instant detection modal trigger.
- 37 out of 37 automated tests passing across the repository.

