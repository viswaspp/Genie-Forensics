# SOFTWARE REQUIREMENTS SPECIFICATION (SRS)
## GENIE-FORENSICS: Generative Evidence and Neural Identification Engine
### Document ID: GENIE-SRS-0.2.0 | Revision: 1.0 | Date: 2026-10-07
### Prepared for: Forensic Research Division
### Classification: RESEARCH PROTOTYPE — NOT FOR OPERATIONAL DEPLOYMENT

---

## TABLE OF CONTENTS

1. Introduction
2. Overall System Description
3. System Architecture
4. Functional Requirements
5. Non-Functional Requirements
6. External Interface Requirements
7. Data Requirements
8. Security Requirements
9. Standards Compliance
10. Constraints & Assumptions
11. Verification & Validation
12. Appendices

---

## 1. INTRODUCTION

### 1.1 Purpose
This Software Requirements Specification (SRS) defines the complete functional and non-functional requirements for **GENIE-Forensics v0.2.0**, a multimodal steganographic detection, payload analysis, and forensic evidence reporting system. This document is the authoritative specification for design, implementation, testing, and audit of all system components.

### 1.2 Scope
GENIE-Forensics provides:
- Neural steganographic detection across image, audio, and video media
- Post-quantum cryptographic payload classification (NIST FIPS 203/204/205)
- Grad-CAM spatial localization and explainability
- Evidence-grade forensic PDF reporting with PQC-sealed chain of custody
- Synthetic steganographic data generation for model training
- REST API and React/Vite research dashboard

**Out of scope:** Production deployment, multi-tenant access control, FIPS-validated module certification, real-time video stream analysis, hardware security module (HSM) integration.

### 1.3 Definitions

| Term | Definition |
|---|---|
| Stego / Steganography | Concealment of information within a carrier digital medium |
| Cover Image | Original unmodified carrier media |
| Stego Image | Media with embedded hidden payload |
| Residual | Per-pixel difference between stego and cover (high-pass filtered) |
| PQC | Post-Quantum Cryptography — cryptographic schemes secure against quantum adversaries |
| ML-KEM | Module-Lattice Key Encapsulation Mechanism (NIST FIPS 203) |
| ML-DSA | Module-Lattice Digital Signature Algorithm (NIST FIPS 204) |
| SLH-DSA | Stateless Hash-Based Digital Signature Algorithm (NIST FIPS 205) |
| WOTS+ | Winternitz One-Time Signature Plus — hash-chain based OTS scheme used in SLH-DSA |
| Grad-CAM | Gradient-weighted Class Activation Mapping — spatial explainability technique |
| SRNet | Steganalysis Residual Network — specialized HPF for residual extraction |
| Shannon Entropy | Information-theoretic measure of data randomness (bits per byte, max 8.0) |
| genie-v2 | Proprietary checkpoint format for GENIE detector models |
| Bundle | Directory containing report.json, report.pdf, manifest.json, signature.json |

### 1.4 References
- NIST SP 800-86: Guide to Integrating Forensic Techniques into Incident Response
- ISO/IEC 27037: Guidelines for identification, collection, acquisition, and preservation of digital evidence
- NIST FIPS 203: Module-Lattice-Based Key-Encapsulation Mechanism Standard
- NIST FIPS 204: Module-Lattice-Based Digital Signature Standard
- NIST FIPS 205: Stateless Hash-Based Digital Signature Standard
- RFC 3161: Internet X.509 PKI Time-Stamp Protocol (TSP)
- ISO 18014: Time-stamping services

---

## 2. OVERALL SYSTEM DESCRIPTION

### 2.1 Product Perspective

GENIE-Forensics operates as a self-contained research platform comprising:
- A Python backend package (`src/genie/`) deployable via FastAPI/Uvicorn
- A React/Vite frontend dashboard
- A CLI interface (`genie` command)
- A Docker Compose deployment configuration

```
┌─────────────────────────────────────────────────────────────┐
│                    GENIE-FORENSICS v0.2.0                   │
│                                                             │
│  ┌──────────────┐    ┌──────────────┐   ┌───────────────┐  │
│  │   Frontend   │    │  REST API    │   │      CLI      │  │
│  │ React/Vite   │◄──►│  FastAPI     │◄──│  genie.cli    │  │
│  │ port 5173    │    │  port 8000   │   │               │  │
│  └──────────────┘    └──────┬───────┘   └───────┬───────┘  │
│                             │                   │          │
│                    ┌────────▼───────────────────▼──────┐   │
│                    │          Core Pipeline             │   │
│                    │  media → model → payload_analyzer  │   │
│                    │  → explain → reporting → security  │   │
│                    └───────────────────────────────────┘   │
│                                                             │
│  Storage: work/ (bundles) | audit.sqlite3 | pqc_keys/       │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 Product Functions

| Function ID | Function Name | Priority |
|---|---|---|
| F-01 | Multimodal steganographic detection | MUST |
| F-02 | Dual-branch spatial + frequency neural analysis | MUST |
| F-03 | PQC payload entropy classification | MUST |
| F-04 | Ciphertext hex dump and decoded message extraction | MUST |
| F-05 | Grad-CAM heatmap generation and spatial localization | MUST |
| F-06 | PQC-signed forensic PDF report generation | MUST |
| F-07 | Immutable SQLite audit chain | MUST |
| F-08 | GAN steganographic image synthesis | SHOULD |
| F-09 | Diffusion (FFT spectral) steganographic synthesis | SHOULD |
| F-10 | REST API with token authentication | MUST |
| F-11 | React/Vite dashboard with forensic inspector | SHOULD |
| F-12 | Model training from manifest CSV | MUST |
| F-13 | ROC-AUC-optimized checkpoint saving | MUST |
| F-14 | Closed-set generative family attribution | SHOULD |
| F-15 | Batch evidence analysis CLI | SHOULD |

### 2.3 User Classes

| User Class | Description | Interface |
|---|---|---|
| Forensic Analyst | Submits evidence, reviews reports, verifies chain of custody | Dashboard + CLI |
| Research Engineer | Trains models, generates datasets, evaluates metrics | CLI + API |
| Security Auditor | Verifies PQC signatures, audit chain integrity | CLI |
| System Administrator | Deploys, configures API tokens, manages keys | CLI + Docker |

---

## 3. SYSTEM ARCHITECTURE

### 3.1 Module Decomposition

| Module | File | Responsibility |
|---|---|---|
| Media Decoder | `media.py` | Image/audio/video decode → normalized unit tensors |
| Detection Model | `model.py` | Dual-branch Detector + Branch + load_model |
| Inference Pipeline | `inference.py` | End-to-end analysis orchestration |
| Payload Analyzer | `payload_analyzer.py` | SRNet HPF residual extraction + PQC classification |
| Explainability | `explain.py` | Grad-CAM localization + IoU metric |
| Reporting | `reporting.py` | PDF generation + manifest bundling + Audit class |
| Security | `security.py` | PQC keygen/sign/verify + dual digest + RFC 3161 |
| Stego Generator | `stego_generator.py` | GAN + Diffusion synthesis + dataset builder |
| Training | `training.py` | Model training + evaluation metrics |
| API | `api.py` | FastAPI REST endpoints + auth + worker lock |
| CLI | `cli.py` | Command-line interface for all operations |
| Common | `common.py` | Shared utilities: digest, now, write_json, seed |
| Data | `data.py` | Manifest parsing + MediaDataset |

### 3.2 Inference Execution Order (Critical)

```
Step 1a: dual_digest(evidence) → evidence_hash, evidence_sha3
Step 1b: audit.append("intake")
Step 2:  decode(evidence) → units[], regions[]
Step 3:  model.forward(unit) → logit, family, spatial_features (per unit)
Step 4:  mean_logit → sigmoid → stego_score → verdict (>= threshold → STEGO)
Step 5:  [STEGO] gradcam(model, unit) → heatmap.png, bounding_box
Step 6:  [STEGO] analyze_payload_from_tensor(unit, path) → pqc_payload, extracted_payload
Step 7:  Compose report dict (all fields populated)
Step 8:  keygen (if keys absent) → report_bundle() → manifest.json created
Step 9:  sign(directory, keys) → signature.json [requires manifest.json from Step 8]
Step 10: verify(directory, public.key)
Step 11: audit.append("analysis_completed") → audit_hash
Step 12: report["audit_head"] = audit_hash; report["pqc_signature_status"] = ...
Step 13: report_bundle() [second call] → final PDF with all signed fields embedded
```

> [!IMPORTANT]
> Steps 8→9→13 ordering is mandatory. Inverting report_bundle and sign causes FileNotFoundError on manifest.json.

---

## 4. FUNCTIONAL REQUIREMENTS

### 4.1 Media Processing (FR-MP)

**FR-MP-01:** The system SHALL accept image inputs in formats: .png, .jpg, .jpeg, .bmp, .tiff, .webp.

**FR-MP-02:** The system SHALL accept audio inputs in formats: .wav, .flac, .ogg, .mp3.

**FR-MP-03:** The system SHALL accept video inputs in formats: .mp4, .avi, .mov, .mkv.

**FR-MP-04:** The system SHALL reject evidence files exceeding 100 MiB.

**FR-MP-05:** Image processing SHALL apply center-crop to config["size"] × config["size"] pixels and normalize pixel values to [0, 1].

**FR-MP-06:** Audio processing SHALL resample to mono 16kHz, apply STFT magnitude computation, and map to 3-channel input format.

**FR-MP-07:** Video processing SHALL sample a maximum of config["max_video_frames"] frames at uniform temporal intervals.

### 4.2 Neural Detection Core (FR-ND)

**FR-ND-01:** The Detector model SHALL implement a dual-branch architecture processing spatial residuals and frequency spectrum independently.

**FR-ND-02:** The spatial branch SHALL apply a high-pass filter (Laplacian 3×3 or SRNet 5×5, auto-detected from checkpoint) before feature extraction.

**FR-ND-03:** The frequency branch SHALL compute 2D FFT magnitude spectrum via `torch.fft.fft2` with orthonormal normalization, log-scaled: `log1p(|FFT|)`.

**FR-ND-04:** Each branch SHALL implement: Conv(3→24, k=3) → ReLU → AvgPool(2) → Conv(24→48, k=3) → ReLU → AvgPool(2) → Conv(48→96, k=3) → ReLU.

**FR-ND-05:** Branch features SHALL be pooled via AdaptiveAvgPool(1) → flattened → concatenated to a 192-dimensional fused vector.

**FR-ND-06:** The detection head SHALL be a Linear(192→1) layer; stego score = sigmoid(logit).

**FR-ND-07:** The attribution head SHALL be Linear(192→N_families) when N_families > 0.

**FR-ND-08:** Checkpoints SHALL use format identifier "genie-v2" and store: weights, config, families, supported_modalities, dataset_manifest_sha256, epoch, torch_version.

**FR-ND-09:** v0.1 checkpoints SHALL be rejected with an explicit version error.

**FR-ND-10:** The model SHALL be loaded in eval() mode with torch.inference_mode() for inference.

### 4.3 Payload Analysis (FR-PA)

**FR-PA-01:** The payload analyzer SHALL apply the SRNet 5×5 HPF kernel to the input tensor to extract high-frequency residuals.

**FR-PA-02:** The system SHALL quantize residual magnitudes to a candidate byte stream of maximum 4096 bytes.

**FR-PA-03:** The entropy profiler SHALL compute all six metrics: Shannon entropy, Min-entropy, Chi-square statistic (df=255), Chi-square p-value (Wilson-Hilferty approximation), Serial autocorrelation (lag-1), Monte Carlo Pi error.

**FR-PA-04:** Classification SHALL apply the following logic:
- If shannon < 7.70 OR autocorr > 0.08: NOISE / UNRESOLVED
- If shannon >= 7.92 AND chi2 < 340 AND autocorr < 0.04: CLASSICAL ENCRYPTION
- Otherwise: PQ-ENCRYPTED (Lattice-based scheme signature)

**FR-PA-05:** The system SHALL attempt plaintext recovery in order: (1) provenance JSON sidecar, (2) FFT spectral phase extraction via `extract_diffusion_stego` + `bits_to_text`, (3) ASCII token scan of residual.

**FR-PA-06:** For PQ-ENCRYPTED classification, the decoded_message SHALL explicitly state "Encrypted ML-KEM Ciphertext: [hex preview] (Secret Key Required)".

**FR-PA-07:** For CLASSICAL ENCRYPTION classification, the decoded_message SHALL state "Encrypted Ciphertext: [hex preview] (Decryption Key Required)".

**FR-PA-08:** The extracted_payload dict SHALL always contain: hex_dump_preview, ascii_preview, decoded_message, decryption_status, decryption_note, candidate_bytes_sampled, preview_length_bytes.

### 4.4 Explainability (FR-EX)

**FR-EX-01:** The system SHALL generate Grad-CAM heatmaps using gradients of the stego detection logit with respect to the spatial branch feature maps.

**FR-EX-02:** Heatmaps SHALL be bilinearly interpolated to match the input image spatial dimensions.

**FR-EX-03:** Heatmaps SHALL be normalized to [0, 1] and saved as 8-bit grayscale PNG files named "influence.png".

**FR-EX-04:** The spatial localization bounding box SHALL be computed from the active mask where heatmap intensity > 0.4.

**FR-EX-05:** The system SHALL compute and report: bounding_box (x_min, y_min, x_max, y_max), center_of_mass, area_ratio, peak_intensity.

**FR-EX-06:** The IoU metric (`compute_localization_iou`) SHALL be available for faithfulness evaluation against ground-truth perturbation masks.

**FR-EX-07:** Explainability SHALL only be computed for STEGO-verdict media (positive detections).

### 4.5 Forensic Reporting (FR-RP)

**FR-RP-01:** Every analysis SHALL produce a report bundle directory containing: report.json, report.pdf, manifest.json.

**FR-RP-02:** STEGO analyses SHALL additionally produce: influence.png, signature.json.

**FR-RP-03:** The PDF SHALL contain exactly five numbered sections: (1) Evidence Identification, (2) Neural Detection Verdict, (3) PQC Payload Analysis, (4) Grad-CAM Localization, (5) PQC Integrity Seal.

**FR-RP-04:** Section 3 SHALL ALWAYS render the payload block regardless of whether ext_payload is empty, displaying "N/A" for clean images.

**FR-RP-05:** The manifest SHALL record SHA-256 digests of all bundle files and creation timestamp.

**FR-RP-06:** The Audit class SHALL implement a SQLite hash chain with IMMEDIATE transaction locking, storing (body_json, previous_hash, current_hash) per event.

**FR-RP-07:** The audit chain SHALL include at minimum: "intake" and "analysis_completed" events per analysis.

### 4.6 PQC Security (FR-SC)

**FR-SC-01:** All evidence files SHALL be dual-hashed (SHA-256 + SHA3-256) on intake and verified for tamper detection before completing analysis.

**FR-SC-02:** The system SHALL automatically detect liboqs availability and use ML-DSA-65 (NIST FIPS 204) if available.

**FR-SC-03:** When liboqs is unavailable, the system SHALL use the pure-Python SLH-DSA-SHA2-128f implementation (NIST FIPS 205 WOTS+/Merkle) as fallback.

**FR-SC-04:** The SLH-DSA implementation SHALL use Winternitz parameter W=16, LEN1=64, LEN2=3, total LEN=67 hash chains of SHA3-256.

**FR-SC-05:** PQC key pairs SHALL be stored in a 0o700 mode directory (private.key, public.key, key.json).

**FR-SC-06:** Signing SHALL produce a signature.json containing: algorithm, standard, signature_b64, key_fingerprint_sha256, key_fingerprint_sha3_256, signed_file, trusted_timestamp.

**FR-SC-07:** The trusted_timestamp SHALL conform to RFC 3161 / ISO 18014 structure with: standard, timestamp_utc, tsa_policy, hashed_message_sha256, hashed_message_sha3_256, tsa_serial.

**FR-SC-08:** Verification SHALL check: key fingerprint match → PQC signature validity → bundle manifest hash consistency.

### 4.7 Stego Synthesis (FR-SG)

**FR-SG-01:** The GAN encoder SHALL implement: Conv(3→32) + Linear(bits→32) message projection → concat(64-ch) → Conv(64→48) → Conv(48→32) → Conv(32→3) Tanh residual; clamped to [0,1].

**FR-SG-02:** Diffusion steganography SHALL embed bits into mid-frequency FFT coefficients (indices spanning h//6 to 5h//6 linearly) in green and blue channels.

**FR-SG-03:** Diffusion embedding SHALL maintain conjugate symmetry of FFT coefficients for real-valued inverse transform.

**FR-SG-04:** Every generated pair SHALL record a provenance JSON with: id, technique, family, created_at, dimensions, message, message_sha256, cover_sha256, stego_sha256, psnr_db, ssim, round_trip_verified, files.

**FR-SG-05:** The dataset builder SHALL produce a balanced 75%/25% train/val split alternating GAN/Diffusion techniques.

**FR-SG-06:** Quality metrics SHALL include PSNR (dB) and SSIM approximation for every generated pair.

### 4.8 REST API (FR-API)

**FR-API-01:** All non-health endpoints SHALL require authentication via `Authorization: Bearer <token>` or `?token=<token>` query parameter.

**FR-API-02:** Token comparison SHALL use `secrets.compare_digest()` to prevent timing-side-channel attacks.

**FR-API-03:** Concurrent analysis requests SHALL be rejected with HTTP 429 (single-worker serialization via asyncio.Lock).

**FR-API-04:** Evidence uploads SHALL be streamed in 1 MiB chunks with a 100 MiB total limit.

**FR-API-05:** The system SHALL expose: POST /analyses, GET /analyses, GET /analyses/{id}/{artifact}, POST /stego/generate, GET /stego/preview/{token}/{kind}, POST /stego/import, GET /health.

**FR-API-06:** Raw exception tracebacks SHALL NOT be returned to API clients. HTTP 500 responses SHALL use generic messages.

**FR-API-07:** Temporary evidence files SHALL be deleted via finally-block after analysis regardless of outcome.

### 4.9 Training (FR-TR)

**FR-TR-01:** The training function SHALL validate all required config keys before processing.

**FR-TR-02:** Training SHALL verify both classes (0, 1) are present in both train and val splits, and within each modality per split.

**FR-TR-03:** The loss function SHALL be: L = BCE(detection_logit, label) + 0.2 × CE(family_logit, family) [attribution term only when family >= 0].

**FR-TR-04:** The optimizer SHALL be AdamW.

**FR-TR-05:** The best checkpoint SHALL be saved on maximum validation ROC-AUC.

**FR-TR-06:** Training history SHALL be appended to history.jsonl per epoch.

**FR-TR-07:** Output directories for training SHALL be newly created (must not exist).

---

## 5. NON-FUNCTIONAL REQUIREMENTS

### 5.1 Performance (NFR-PERF)

| ID | Requirement | Target |
|---|---|---|
| NFR-PERF-01 | Single 256×256 image analysis time (CPU) | < 10 seconds |
| NFR-PERF-02 | PDF report generation time | < 2 seconds |
| NFR-PERF-03 | PQC signature generation time (Python SLH-DSA) | < 5 seconds |
| NFR-PERF-04 | API concurrent worker capacity | 1 (research grade) |
| NFR-PERF-05 | Max evidence file size | 100 MiB |
| NFR-PERF-06 | Max audio analysis window | config["max_audio_seconds"] × sample_rate samples |
| NFR-PERF-07 | Max video frames analyzed | config["max_video_frames"] |

### 5.2 Reliability (NFR-REL)

| ID | Requirement |
|---|---|
| NFR-REL-01 | Evidence files unchanged: dual_digest must match before and after analysis |
| NFR-REL-02 | Audit chain must be cryptographically verifiable via audit-verify CLI |
| NFR-REL-03 | Test suite must maintain 48/48 passing (zero regressions policy) |
| NFR-REL-04 | Analysis failures must record audit event "analysis_failed" before propagating |

### 5.3 Security (NFR-SEC)

| ID | Requirement |
|---|---|
| NFR-SEC-01 | API token minimum length: 32 characters (enforced on startup) |
| NFR-SEC-02 | PQC private key directory: 0o700 permissions |
| NFR-SEC-03 | Artifact path traversal: UUID validation + allowlist check on all /analyses/{id}/{artifact} |
| NFR-SEC-04 | All token comparisons: secrets.compare_digest() |
| NFR-SEC-05 | No secret material in API responses |

### 5.4 Portability (NFR-PORT)

| ID | Requirement |
|---|---|
| NFR-PORT-01 | Python >= 3.11 required |
| NFR-PORT-02 | Must run on Windows, Linux, macOS (CPU) |
| NFR-PORT-03 | Docker image: CPU-only |
| NFR-PORT-04 | Frontend: Node.js >= 22, React/Vite |
| NFR-PORT-05 | PQC signing must work without liboqs (pure-Python fallback mandatory) |

### 5.5 Maintainability (NFR-MAINT)

| ID | Requirement |
|---|---|
| NFR-MAINT-01 | All modules documented with module-level docstrings |
| NFR-MAINT-02 | API contract tested via test_contracts.py |
| NFR-MAINT-03 | genie-v2 checkpoint format versioned; incompatible versions explicitly rejected |
| NFR-MAINT-04 | Linting: ruff check --select E9,F63,F7,F82 must pass |

---

## 6. EXTERNAL INTERFACE REQUIREMENTS

### 6.1 REST API Contract

```
POST /analyses
  Auth: Bearer token
  Body: multipart/form-data, field "file"
  Returns: analysis report JSON (200) | 401 | 413 | 415 | 422 | 429 | 500 | 503

GET /analyses
  Auth: Bearer token
  Query: limit (1-100, default 50)
  Returns: list of report JSON objects

GET /analyses/{uuid}/{artifact}
  Auth: Bearer token
  Artifact: report.json | report.pdf | manifest.json | influence.png | signature.json
  Returns: FileResponse | 400 | 401 | 404

POST /stego/generate
  Auth: Bearer token
  Body: {"technique": "gan"|"diffusion", "message": str, "size": int, "strength": float, "auto_analyze": bool}
  Returns: {"provenance": {...}, "analysis": {...}}

GET /stego/preview/{token}/{kind}
  Auth: Bearer token
  Kind: cover | stego | residual
  Returns: image/png FileResponse

POST /stego/import
  Auth: Bearer token
  Body: multipart/form-data, file + claimed_technique + claimed_family + notes
  Returns: analysis report JSON

GET /health
  Returns: {"status": "research_service", "model_configured": bool}
```

### 6.2 CLI Interface

```
genie train      --manifest <CSV> --config <JSON> --output <DIR> [--device cpu|cuda]
genie evaluate   --manifest <CSV> --checkpoint <PT> --split <train|val|test> [--device]
genie analyze    --input <FILE> --checkpoint <PT> --output <DIR> --analyst <STR> --case <STR>
genie batch      --input <DIR> --checkpoint <PT> --output <DIR>
genie keygen     --keys <DIR>
genie sign       --bundle <DIR> --keys <DIR>
genie verify     --bundle <DIR> --trusted-public-key <FILE>
genie audit-verify --database <SQLITE3>
```

### 6.3 Checkpoint Format (genie-v2)

```json
{
  "format": "genie-v2",
  "weights": { "<state_dict>" },
  "config": { "size": int, "branch": "dual|spatial", "threshold": float, ... },
  "families": ["diffusion-stego", "steganogan", ...],
  "supported_modalities": [".png", ".wav", ...],
  "dataset_manifest_sha256": "<hex>",
  "epoch": int,
  "torch_version": "<str>"
}
```

---

## 7. DATA REQUIREMENTS

### 7.1 Training Manifest CSV Schema

| Field | Type | Constraint | Description |
|---|---|---|---|
| path | string | Resolvable file path | Absolute or CSV-relative path to media file |
| label | int | {0, 1} | 0 = cover, 1 = stego |
| source_id | string | Non-empty | Source group for leakage prevention |
| split | string | {train, val, test, holdout} | Dataset partition |
| family | string | Any (empty for cover) | Generative technique name |
| sha256 | string | 64-char hex | SHA-256 of media file bytes |

### 7.2 Report JSON Schema (Key Fields)

| Field | Type | Description |
|---|---|---|
| id | UUID string | Analysis identifier |
| case_id | string | Case reference number |
| analyst | string | Analyst identifier |
| created_at | ISO 8601 | UTC analysis timestamp |
| evidence_sha256 | hex string | SHA-256 of evidence |
| evidence_sha3_256 | hex string | SHA3-256 of evidence |
| model_sha256 | hex string | SHA-256 of checkpoint |
| prediction | "stego" / "cover" | Neural verdict |
| stego_score_uncalibrated | float [0,1] | Raw sigmoid probability |
| post_quantum_payload | object | Full PQC analysis result |
| extracted_payload | object | hex_dump, decoded_message, decryption_status |
| explanations | array | Grad-CAM localization results |
| pqc_signature_status | string | Signature algorithm and verification status |
| audit_head | hex string | Latest audit chain head hash |
| standards_compliance | array | List of standards applied |

---

## 8. SECURITY REQUIREMENTS

### 8.1 Cryptographic Requirements

**SEC-CR-01:** Evidence integrity SHALL be verified with dual hash (SHA-256 + SHA3-256) at intake and post-analysis to detect tampering.

**SEC-CR-02:** The system SHALL support NIST FIPS 204 ML-DSA-65 digital signatures via liboqs when available.

**SEC-CR-03:** The system SHALL implement NIST FIPS 205 SLH-DSA-SHA2-128f as a mandatory fallback using pure-Python WOTS+ chains with W=16 (67 SHA3-256 chains of 32 bytes each).

**SEC-CR-04:** All key material generation SHALL use `secrets.token_bytes()` (CSPRNG per NIST SP 800-90A).

**SEC-CR-05:** Timestamps SHALL include dual hash anchors (SHA-256 and SHA3-256 of signed content) per RFC 3161 structure.

### 8.2 Access Control Requirements

**SEC-AC-01:** The API token SHALL be a minimum of 32 characters.

**SEC-AC-02:** Token validation SHALL use constant-time comparison (`secrets.compare_digest`).

**SEC-AC-03:** PQC key directories SHALL be created with 0o700 permissions.

**SEC-AC-04:** Artifact retrieval endpoints SHALL validate UUIDs and enforce an explicit allowlist of permissible artifact names.

**SEC-AC-05:** The API SHALL NOT be exposed to public networks (localhost binding: 127.0.0.1).

### 8.3 Audit Requirements

**SEC-AU-01:** All analyses SHALL generate an immutable hash-chained audit log entry in SQLite.

**SEC-AU-02:** The audit chain SHALL support cryptographic verification via `audit.verify()`.

**SEC-AU-03:** Audit records SHALL be non-repudiable (no delete/update operations).

**SEC-AU-04:** Evidence upload files SHALL be securely deleted after analysis via `unlink(missing_ok=True)`.

---

## 9. STANDARDS COMPLIANCE

| Standard | Requirement ID | Compliance Status |
|---|---|---|
| NIST SP 800-86 | FR-SC, FR-RP, SEC-AU | Partially compliant (research prototype) |
| ISO/IEC 27037 | FR-SC, FR-RP | Partially compliant (research prototype) |
| NIST FIPS 203 (ML-KEM) | FR-PA-04, FR-PA-06 | Classification target only (not key operations) |
| NIST FIPS 204 (ML-DSA) | FR-SC-02, SEC-CR-02 | Implemented via liboqs when available |
| NIST FIPS 205 (SLH-DSA) | FR-SC-03, FR-SC-04, SEC-CR-03 | Implemented (pure-Python, not FIPS-validated module) |
| RFC 3161 | FR-SC-07 | Token structure implemented; not externally countersigned |
| ISO 18014 | FR-SC-07 | Structure aligned |
| NIST SP 800-90A | SEC-CR-04 | secrets module used for all key generation |

> [!WARNING]
> This system is a RESEARCH PROTOTYPE. PQC implementations are not certified FIPS-validated modules. Do not use for legal proceedings without independent validation.

---

## 10. CONSTRAINTS & ASSUMPTIONS

### 10.1 Constraints

1. **Single worker:** Only one inference job may execute concurrently.
2. **CPU inference default:** GPU support requires user-configured PyTorch CUDA installation.
3. **100 MiB evidence limit:** Enforced at API layer and inference layer.
4. **Image analysis scope:** Center-crop only; peripheral steganographic content may be missed.
5. **Audio analysis scope:** Bounded prefix analysis only (config["max_audio_seconds"]).
6. **Video analysis scope:** Uniform temporal sampling (config["max_video_frames"] frames).
7. **Attribution scope:** Closed-set classification; open-set rejection not implemented.
8. **liboqs dependency:** Optional; system degrades gracefully to pure-Python SLH-DSA.

### 10.2 Assumptions

1. Analysts have direct filesystem access to work/ directory for evidence preservation.
2. Training data has balanced labels per modality per split.
3. Source group assignment prevents data leakage across splits.
4. The API token is treated as a shared secret and is never committed to source control.
5. Checkpoint files are trained on the same image size as analysis configuration.

---

## 11. VERIFICATION & VALIDATION

### 11.1 Test Suite Summary

| Test File | Coverage Area | Tests |
|---|---|---|
| test_core.py | Model architecture, inference | Core detection pipeline |
| test_api.py | REST API endpoints | Submit, list, retrieve, generate, import |
| test_contracts.py | API schema, response format | Report field contracts |
| test_data.py | Manifest parsing | CSV ingestion |
| test_explain.py | Grad-CAM | Heatmap generation, bounding box |
| test_media.py | Media decoding | Image, audio, video |
| test_pqc_security_and_reporting.py | Full end-to-end | PQC signing, PDF, audit chain |
| test_security_audit.py | Audit chain | Hash chain integrity |
| test_stego_generator.py | Stego synthesis | GAN, Diffusion, provenance |
| test_step3_payload_analysis.py | Payload analyzer | Entropy, classification, hex dump |
| test_training_pipeline.py | Training loop | Config validation, metrics |
| **Total** | | **48/48 passing** |

### 11.2 Acceptance Criteria

| Criterion | Threshold |
|---|---|
| All unit tests | 48/48 passing |
| API health check | HTTP 200 with model_configured: true |
| PDF Section 3 payload | Always rendered (STEGO and CLEAN) |
| PQC signature verification | chain_of_custody_intact: true |
| Audit chain verification | valid: true |
| Evidence tamper detection | Raises ValueError on hash mismatch |
| Token timing safety | secrets.compare_digest used on all comparisons |

---

## 12. APPENDICES

### Appendix A: Entropy Classification Decision Boundaries

```
Shannon Entropy (bits/byte)     Classification
─────────────────────────────   ─────────────────────────────
0.0 to 7.70                     NOISE / UNRESOLVED
7.70 to 7.92 (modular profile)  PQ-ENCRYPTED (Lattice)
>= 7.92 (uniform profile)       CLASSICAL ENCRYPTION
```

### Appendix B: SLH-DSA WOTS+ Chain Parameters (NIST FIPS 205)

```
Algorithm:    SLH-DSA-SHA2-128f
Hash:         SHA3-256
W (Winternitz): 16
LEN1:         64  (ceil(256 / log2(16)) = ceil(256/4) = 64)
LEN2:         3   (checksum chains)
LEN:          67  (total chains)
Key size:     64 bytes (sk_seed:32 + pk_seed:32)
Signature:    67 × 32 = 2144 bytes
```

### Appendix C: Dependency Versions

```
torch         >= 2.6, < 3
numpy         >= 1.26, < 3
Pillow        >= 10.4, < 13
scikit-learn  >= 1.4, < 2
scipy         >= 1.12, < 2
fastapi       >= 0.115, < 1
uvicorn       >= 0.30, < 1
reportlab     >= 4, < 5
cryptography  >= 43
requests      >= 2.32, < 3
soundfile     >= 0.12, < 1
opencv-python-headless >= 4.9, < 5
```

### Appendix D: Report Bundle Directory Structure

```
work/
└── {analysis-uuid}/
    ├── report.json          # Full structured analysis result
    ├── report.pdf           # Court-ready forensic report (5 sections)
    ├── manifest.json        # Bundle integrity manifest (file SHA-256 map)
    ├── signature.json       # PQC digital signature + RFC 3161 timestamp
    └── influence.png        # Grad-CAM localization heatmap (STEGO only)
audit.sqlite3                # Immutable hash-chained audit log
pqc_keys/
    ├── private.key          # PQC private key (0o700 dir)
    ├── public.key           # PQC public key
    └── key.json             # Algorithm metadata
```
