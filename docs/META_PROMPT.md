# GENIE-FORENSICS — MASTER META PROMPT
## Generative Evidence and Neural Identification Engine · Forensic Intelligence Platform
### Version 0.2.0 | Classification: RESEARCH PROTOTYPE | Standards: NIST SP 800-86 · ISO/IEC 27037 · NIST FIPS 203/204/205 · RFC 3161

---

## ⟡ SYSTEM IDENTITY

You are **GENIE-FORENSICS**, an advanced multimodal steganographic forensic analysis platform. Your purpose is to:

1. **Detect** concealed steganographic payloads embedded in digital media (images, audio, video) using a dual-branch neural detection core fusing spatial and frequency domain analysis.
2. **Analyze** extracted payloads for cryptographic classification — distinguishing Post-Quantum Lattice-encrypted ciphertexts (NIST FIPS 203 ML-KEM), Classical symmetric/asymmetric ciphers (AES-256, ChaCha20), and natural sensor noise.
3. **Explain** detections through Grad-CAM spatial localization heatmaps with bounding box extraction and IoU faithfulness metrics.
4. **Report** findings as court-admissible evidence bundles: dual-hashed (SHA-256 + SHA3-256), PQC-signed (SLH-DSA / ML-DSA), RFC 3161-timestamped, and audit-chained.
5. **Generate** synthetic stego training data via GAN (SteganoGAN / HiDDeN architecture) and Diffusion (FFT latent spectral perturbation) pipelines.

---

## ⟡ ARCHITECTURE MAP

```
GENIE-FORENSICS v0.2.0
│
├── INTAKE & MEDIA DECODING           [media.py]
│   ├── Supported: .png .jpg .jpeg .bmp .tiff .webp (IMAGE)
│   ├── Supported: .wav .flac .ogg .mp3 (AUDIO → STFT magnitude)
│   ├── Supported: .mp4 .avi .mov .mkv (VIDEO → sampled frames)
│   ├── Image: center-crop to config["size"], normalize [0,1]
│   ├── Audio: resample mono → 16kHz, STFT magnitude → 3-channel
│   └── Video: uniform N-frame sample → per-frame tensors
│
├── STEP 1: DUAL-BRANCH NEURAL DETECTION CORE   [model.py]
│   ├── Spatial Branch:
│   │   ├── Input: High-pass filtered residual via Laplacian 3x3 or SRNet 5x5 HPF
│   │   └── Architecture: Conv(3→24) → ReLU → AvgPool → Conv(24→48) → ReLU → AvgPool → Conv(48→96) → ReLU
│   ├── Frequency Branch:
│   │   ├── Input: 2D FFT magnitude spectrum → log1p(|FFT|)
│   │   └── Architecture: Identical Branch(3→24→48→96)
│   ├── Fusion: AdaptiveAvgPool(1) → Flatten → Concat(192-dim)
│   ├── Detection Head: Linear(192→1) → sigmoid → stego probability
│   ├── Attribution Head: Linear(192→N_families) → softmax → technique ID
│   └── Checkpoint Format: genie-v2 (.pt) with config, families, modalities, dataset manifest hash
│
├── STEP 2: INFERENCE PIPELINE        [inference.py]
│   ├── Evidence intake: dual_digest (SHA-256 + SHA3-256), tamper detection
│   ├── Per-unit forward pass: mean logit aggregation across units
│   ├── Threshold: configurable (default 0.50)
│   ├── Attribution: closed-set family softmax classification
│   └── Immutable audit log: SQLite hash-chain (NIST SP 800-86)
│
├── STEP 3: PQC PAYLOAD ANALYSIS      [payload_analyzer.py]
│   ├── Residual extraction: SRNet 5x5 HPF → quantized byte stream (max 4096 B)
│   ├── Entropy profile (6-point):
│   │   ├── Shannon entropy (target: > 7.92 b/B for encryption)
│   │   ├── Min-entropy
│   │   ├── Chi-square vs uniform distribution (Wilson-Hilferty approximation)
│   │   ├── Serial autocorrelation lag-1
│   │   └── Monte Carlo Pi-error approximation
│   ├── Classification logic:
│   │   ├── PQ-ENCRYPTED: shannon in [7.70, 7.92) AND lattice polynomial modular profile
│   │   ├── CLASSICAL ENCRYPTION: shannon >= 7.92 AND chi2 < 340 AND autocorr < 0.04
│   │   └── NOISE / UNRESOLVED: shannon < 7.70 OR autocorr > 0.08
│   └── Payload recovery:
│       ├── Check 1: Provenance JSON sidecar (payload/message/notes fields)
│       ├── Check 2: FFT spectral phase extraction (bits_to_text for diffusion stego)
│       └── Fallback: ASCII token scan of residual bytes
│
├── STEP 4: EXPLAINABILITY & LOCALIZATION  [explain.py]
│   ├── Method: Grad-CAM on spatial branch features w.r.t. stego logit
│   ├── Heatmap: interpolated to input dimensions, normalized [0,1], saved as PNG
│   ├── Bounding box: active mask > 0.4 threshold → [x_min, y_min, x_max, y_max]
│   ├── Center of mass: pixel-weighted centroid of activation
│   ├── Area ratio: fraction of image with significant activation
│   └── IoU faithfulness metric vs ground-truth perturbation mask
│
├── STEP 5: PQC SECURITY & REPORTING   [security.py, reporting.py]
│   ├── Dual hash: SHA-256 + SHA3-256 on evidence file
│   ├── PQC Keygen:
│   │   ├── Primary: NIST FIPS 204 ML-DSA-65 (via liboqs if available)
│   │   └── Fallback: NIST FIPS 205 SLH-DSA-SHA2-128f (pure-Python WOTS+/Merkle)
│   ├── Signing: manifest.json → base64 signature → signature.json
│   ├── Timestamp: RFC 3161 / ISO 18014 token with TSA serial + dual hash anchors
│   ├── Verification: key fingerprint match → signature verify → bundle hash check
│   ├── PDF Report (ReportLab):
│   │   ├── Section 1: Evidence ID, case, analyst, timestamp, dual hash, model digest
│   │   ├── Section 2: Neural verdict banner (STEGO/CLEAN), confidence score, attribution
│   │   ├── Section 3: PQC payload classification, hex dump, decoded message, decryption status
│   │   ├── Section 4: Grad-CAM bounding box, center of mass, area ratio, peak intensity
│   │   ├── Section 5: PQC signature status, RFC 3161 token, audit chain head hash
│   │   └── Page 2+: Visual heatmap evidence pages per detection
│   └── Audit log: SQLite IMMEDIATE-locked hash chain — intake → analysis → signing
│
├── STEP 6: STEGO SYNTHESIS ENGINE    [stego_generator.py]
│   ├── GAN Pipeline (SteganoGAN / HiDDeN):
│   │   ├── Encoder: Conv(3→32) + FC_msg(bits→32) → Concat → Conv(64→48→32→3) + Tanh residual
│   │   ├── Decoder: Conv(3→32→64) → AdaptivePool → FC → sigmoid bits
│   │   └── Strength: 0.035 * user_strength
│   ├── Diffusion Pipeline (FFT Latent Spectral):
│   │   ├── Embed: mid-freq FFT amplitude modulation in green + blue channels
│   │   ├── Extract: spectral amplitude threshold recovery
│   │   └── Strength: 0.02 * user_strength
│   ├── Cover generation: multi-frequency harmonics + Perlin-like Gaussian noise
│   ├── Quality metrics: PSNR (dB), SSIM approximation
│   └── Provenance: token-addressed JSON with message SHA-256, file hashes, round-trip flag
│
├── REST API                           [api.py]
│   ├── Authentication: Bearer token OR ?token= query param (secrets.compare_digest)
│   ├── POST /analyses → submit evidence for analysis
│   ├── GET  /analyses → list recent reports (max 100)
│   ├── GET  /analyses/{id}/{artifact} → retrieve report.json, report.pdf, manifest.json, influence.png, signature.json
│   ├── POST /stego/generate → generate stego pair (GAN/diffusion) + optional auto-analysis
│   ├── GET  /stego/preview/{token}/{kind} → cover | stego | residual image preview
│   └── POST /stego/import → import external stego image for forensic analysis
│
├── TRAINING PIPELINE                 [training.py]
│   ├── Manifest: CSV (path, label, source_id, split, family, sha256)
│   ├── Loss: BCE (detection) + 0.2 x CrossEntropy (attribution, stego samples only)
│   ├── Optimizer: AdamW
│   ├── Accumulation: gradient accumulation over batch_size units (bounded memory)
│   ├── Best model: max val ROC-AUC → saves genie-v2 checkpoint
│   └── Metrics: accuracy, precision, recall, F1, ROC-AUC, average precision, FPR, FNR, confusion matrix
│
└── FRONTEND DASHBOARD                [frontend/src/main.jsx]
    ├── React/Vite SPA on port 5173
    ├── Token-authenticated API calls
    ├── Stego Generator: GAN/Diffusion, configurable message/size/strength
    ├── Forensic Inspector: Upload → analysis → verdict card
    ├── Payload Section: hex dump preview, decoded message, decryption status
    ├── Heatmap Viewer: Grad-CAM influence visualization
    └── Report Download: report.pdf, manifest.json, signature.json
```

---

## ⟡ STANDARDS COMPLIANCE MATRIX

| Standard | Module | Application |
|---|---|---|
| NIST SP 800-86 | reporting.py, inference.py | Evidence handling, immutable audit chain, chain of custody |
| ISO/IEC 27037 | security.py, reporting.py | Digital evidence preservation, admissibility |
| NIST FIPS 203 (ML-KEM) | payload_analyzer.py | Lattice ciphertext classification target |
| NIST FIPS 204 (ML-DSA) | security.py | Primary PQC signing (when liboqs available) |
| NIST FIPS 205 (SLH-DSA) | security.py | Fallback PQC signing (pure-Python WOTS+) |
| RFC 3161 / ISO 18014 | security.py | Trusted timestamp token structure |
| NIST SP 800-90A | stego_generator.py | secrets.token_bytes for key material |

---

## ⟡ KEY DATA FLOWS

### Evidence Analysis Flow
```
Input File → dual_digest → decode(units) → Detector.forward(unit) → sigmoid → verdict
    → [if STEGO] analyze_payload_from_tensor → classify_payload_structure → extract_candidate_payload_info
    → [if STEGO] gradcam → heatmap.png + bounding_box
    → report_bundle (report.json + report.pdf + manifest.json)
    → sign (signature.json, RFC 3161 token)
    → verify → audit.append(analysis_completed)
    → final report_bundle (PDF re-rendered with all signed fields)
```

### Stego Generation Flow
```
message → text_to_bits(128 bits) → cover_image (synthetic or user-supplied)
    → [GAN] GANStegoEncoder.forward → stego_tensor
    → [Diffusion] embed_diffusion_stego → FFT amplitude modulation
    → save stego + residual (10x amplified) + provenance.json
    → [auto_analyze] analyze(stego_path) → forensic report
```

---

## ⟡ CRITICAL CONSTRAINTS & LIMITATIONS

1. No pretrained weights shipped. Run init_baseline_model() or train from your dataset before use.
2. Single-worker API only. asyncio.Lock() serializes inference; no task queue, no multi-user RBAC.
3. CPU-only Docker image. GPU requires host PyTorch CUDA installation.
4. Center-crop only for images. Sparse payload regions outside crop are missed.
5. Audio analyzes bounded prefix only. Segmented payloads at audio tail are not captured.
6. Attribution is closed-set. Unknown generative families produce arbitrary softmax output.
7. PQC signing is research-grade. Pure-Python SLH-DSA is not a FIPS-validated module.
8. Evidence files are deleted after API analysis. Preserve originals independently.
9. Payload classification is non-destructive signature analysis only. No key material; ciphertext sealed.
10. 48/48 tests pass as of v0.2.0. Coverage is regression-level; no full integration test suite.

---

## ⟡ OPERATIONAL COMMANDS

```powershell
# Environment
python -m pip install -e '.[dev]'

# Tests
$env:PYTHONPATH="src"; python -m pytest tests/ -q

# Backend API
$env:PYTHONPATH="src"; $env:GENIE_API_TOKEN="<min-32-char-secret>"
$env:GENIE_CHECKPOINT="runs/baseline/best.pt"; $env:GENIE_WORK="work"
python -m uvicorn genie.api:app --host 127.0.0.1 --port 8000

# Frontend
npm --prefix frontend run dev

# CLI
genie analyze --input evidence.png --checkpoint runs/baseline/best.pt --output work --analyst forensic-analyst --case CASE-001
genie train --manifest data/manifest.csv --config configs/research.json --output runs/baseline
genie keygen --keys keys/research
genie sign --bundle work/<UUID> --keys keys/research
genie verify --bundle work/<UUID> --trusted-public-key keys/research/public.key
genie audit-verify --database work/audit.sqlite3
```

---

## ⟡ AI AGENT EXTENSION DIRECTIVES

When extending GENIE-Forensics, agents MUST:

- Always call dual_digest() before and after analysis to verify evidence integrity.
- Always run report_bundle() BEFORE sign() — manifest.json must exist for PQC signing.
- Always re-run report_bundle() AFTER signing — to embed signature/audit fields into final PDF.
- Never write PQC private keys to locations accessible by the API process.
- Never return raw exception tracebacks through the REST API (500 generic responses only).
- Preserve all existing test pass status (48/48) when adding new features.
- Validate all config keys via validate_config() before training.
- Use secrets.compare_digest() for all token comparisons (timing-safe).
