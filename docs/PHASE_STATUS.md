# Phase-by-phase status

Every phase is represented in structure or documentation. **No phase is certified complete, and none has been executed in this environment.** This is an implementation starter substantially beyond the original single-file baseline, not a trained full-capability forensic system.

| Phase | Supplied implementation | Remaining completion gate |
|---|---|---|
| 1: Image baseline | Provenance-checked data loading, isolated SteganoGAN adapter, source split validation, training, evaluation, inference | Provision legacy embedder, curate/split dataset, test adapter, verify recovery, train, measure held-out results |
| 2: Fusion | Residual spatial CNN plus log-FFT CNN and concatenation; spatial-only ablation | Run ablations and measure generalization; cross-attention not implemented |
| 3: Explainability | Spatial-branch Grad-CAM for image/frame/spectrogram units | Faithfulness testing; no SHAP, no region-ground-truth IoU, no payload-location claim |
| 4: Reports | PDF/JSON, external file-hash manifest, metadata, transactional audit hash chain | Independent custody controls, retention, anchoring, schema review, production evidence store |
| 5: Audio | Bounded waveform decoding, mono resampling, STFT, shared-model train/inference adapter | Validated audio stego generation, region-aware labeling, training, calibration, audio robustness suite |
| 6: Video | Bounded uniform frame sampling, shared-model training, mean-logit aggregation | Validated video stego generation and decode tests; learned temporal model; variable-frame-rate precision |
| 7: PQC | Optional ML-DSA-65 keygen, signing and trusted-key verification; separate RFC 3161 client | Compatible installed provider, tests, key management, hybrid/SLH-DSA agility, reviewed encryption-at-rest/transit solution |
| 8: Hardening | Per-modality metrics, holdout split, image JPEG perturbations, integrity tests | Benchmarks, unknown-family rejection, source-held-out studies, adversarial testing, calibration, confidence intervals |
| 9: Deployment | FastAPI, React UI, single-worker Docker Compose, CLI batch mode, CI definitions | Durable Celery queue, Redis, PostgreSQL/object storage, RBAC/OIDC, TLS, monitoring, sandboxed workers, load/security tests |

## Capabilities intentionally not fabricated

| Proposed claim | Implemented behavior |
|---|---|
| Detect PQC encryption by entropy | Always unknown without validated recovered structure; no entropy classifier |
| Extract arbitrary GAN/diffusion payloads | Not implemented; embedding-specific recovery exists only in the controlled image generation adapter |
| Localize hidden bits using heatmaps | Influence map labeled explicitly as model sensitivity, not payload location |
| Immutable audit log | Local tamper-evident chain only; no claim of immutable storage |
| Whole-file clean verdict | Crop/sampling bounds documented; negative prediction is not an absence guarantee |
| 95% accuracy / latency targets | Unmeasured targets, not achieved results |
| Court-ready / standards compliant | No certification or legal admissibility claim |

## Acceptance sequence

First run static checks and tests on a clean environment. Then validate one embedding tool on a small set with exact recovery, matched cover encoding, and verifiable provenance. Establish an image-only baseline before mixing modalities. Train and evaluate each modality independently, then jointly; inspect source and codec shortcuts. Keep test and holdout data out of model selection. Benchmark classical datasets only as transfer tests, not proof of GAN generalization. Conduct security review and external validation before handling sensitive evidence.

## Sources checked on 2026-10-01

| Source | Use |
|---|---|
| https://github.com/DAI-Lab/SteganoGAN | Official embedding/recovery interface and legacy torch requirement |
| https://github.com/open-quantum-safe/liboqs-python/blob/main/examples/sig.py | Signature key generation, export, signing, verification, supported-mechanism discovery |

Dependency ranges and frontend choices are implementation assumptions, not an audited compatibility matrix. Pin actual passing versions in lockfiles before reproducible training or deployment.
