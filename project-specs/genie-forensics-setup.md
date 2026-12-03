# GENIE-Forensics Project Specification

## 1. Project Overview & Mission
**Project Name**: GENIE-Forensics (Multimodal Steganalysis & Digital Forensics Framework)  
**Version**: 0.2.0  
**Current State**: Structured research implementation starter. Code exists across `src/genie`, `tools`, `frontend`, `configs`, and `tests`, but needs systematic validation, dependency installation, characterization testing, and milestone execution through the Agency Agents pipeline.

## 2. Core Pillars & Architecture
1. **Multimodal Data Ingestion (`src/genie/media.py`, `src/genie/data.py`)**:
   - Image: Center-crop / bounded spatial units (RGB normalized).
   - Audio: Bounded waveform decoding, mono resampling, log-STFT magnitude spectrograms.
   - Video: Bounded uniform frame sampling, temporal aggregation.
   - Strict provenance checking and cross-source leakage prevention.
2. **Deep Detection Model (`src/genie/model.py`, `src/genie/training.py`)**:
   - Dual-branch: Residual spatial CNN + log-FFT frequency CNN with concatenation.
   - Ablation support: Spatial-only vs. dual-branch comparison.
   - Multi-task output: Binary detection logit + multi-class family logits.
3. **Explainability & Attribution (`src/genie/explain.py`)**:
   - Grad-CAM on spatial feature maps.
   - Honest labeling: Model sensitivity / influence map (explicitly NOT claiming ground-truth payload localization).
4. **Forensic Integrity & Audit Chain (`src/genie/reporting.py`, `src/genie/security.py`)**:
   - SQLite hash-chained tamper-evident audit log.
   - Cryptographic bundle packaging (SHA-256 manifests, signature checks, RFC 3161 timestamps).
5. **Research API & Interactive Frontend (`src/genie/api.py`, `frontend/`)**:
   - FastAPI server for evidence ingestion, inference, explainability generation, and report download.
   - React 19 + Vite dashboard for uploading evidence, viewing detection scores, inspecting Grad-CAM heatmaps, and downloading verified audit reports.
6. **Tooling & Robustness (`tools/`)**:
   - Isolated SteganoGAN embedding adapter.
   - Data generation pipelines.
   - Robustness perturbation suite (JPEG compression, Gaussian noise, filtering).

## 3. Strict Non-Goals & Integrity Guardrails (Never Fabricate)
- Do NOT claim 95%+ accuracy or court-ready certification without validated empirical benchmark proof.
- Do NOT fabricate payload bit recovery for arbitrary GAN/diffusion models.
- Do NOT claim entropy distinguishes PQC ciphertext from random noise without structural proof.
- Bounded processing: Document all crop/frame truncation boundaries honestly.

## 4. Technology Stack & Environment
- **Runtime**: Python >=3.11, Node.js >=20/22
- **Backend**: PyTorch (>=2.6), FastAPI, Uvicorn, Scikit-learn, Scipy, OpenCV, Pillow, SoundFile, ReportLab, Cryptography
- **Frontend**: React 19, Vite, CSS design system
- **Testing & Quality**: Pytest, Ruff, Playwright (E2E)
- **Containerization**: Dockerfile, Docker Compose
