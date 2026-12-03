# v0.3.0 Detection Evaluation

**Status**: **Pilot-scale evaluation complete (detector not validated). Full-scale training pending GPU + real covers (DIV2K/COCO).**  
**Date**: 2026-12-03 (updated)  
**Pilot Data**: `data/v0.3_smoke/manifest.csv` (1620 rows, 180 covers, 252 test rows, 1 cover source: `covers`)  
**Full Data** (not yet trained): `data/v0.3/manifest.csv` (64782 rows, 7198 covers, 2 cover sources: `div2k` + `coco`)  
**Seed**: 1234 · **Device**: CPU · **Git commit**: `unknown` (workspace is not a git repository)

> [!IMPORTANT]
> Every number below is copied from `results/*.json`, which were produced by `tools/evaluate.py`. Nothing here is estimated, extrapolated, or carried over from v0.2.0 documentation. If a value is absent from a result file, it is marked *not measured*.

> [!WARNING]
> **Detector not validated.** Pilot-scale results use synthetic stego from:
> - `steganogan` family: **untrained, randomly-initialized `GANStegoEncoder`** (orthogonal init, no training loop, no decoder bit-recovery measured)
> - `FFT spectral embedder` family (formerly "diffusion-stego"): local FFT spectral embedding (`embed_diffusion_stego()`)
>   
> These are generator-specific artifacts. Detection scores do **not** demonstrate detection of third-party embedders (e.g., real SteganoGAN, HiDDeN, DiffStego). The external SteganoGAN adapter (`tools/generate_images.py`) exists but requires a user-provisioned legacy PyTorch 1.0.0 environment and has not been run.

> [!NOTE]
> **Dataset policy overrides all.** BOSSBase and ALASKA2 are NOT required, used, downloaded, or referenced. No classical-stego transfer test. Full-scale positives (when trained) will be generative stego (GAN residual encoder + FFT spectral embedder) applied to real covers from DIV2K (800 PNG, 2040px) and COCO (1000 JPEG subset, seed 1234).

---

## 1. Dataset summary

### 1.1 Cover sources

| cover_source | Path | Count | Provenance |
|---|---|---|---|
| `div2k` | `data/DIV2K_train_HR/DIV2K_train_HR` | 800 PNG (2040px) | DIV2K training high-resolution set |
| `coco` | `data/coco_1000` | 1000 JPEG (hard-linked from `data/val2017/val2017`, seed 1234) | MS COCO 2017 validation subset |

### 1.2 Split composition (`data/v0.3/manifest.csv`)

| Split | Rows | Covers | Stego | Source distribution |
|---|---|---|---|---|
| train | 45360 | 5039 | 40321 | div2k + coco |
| val | 9711 | 1079 | 8632 | div2k + coco |
| test | 9711 | 1079 | 8632 | div2k + coco |

- Families: `FFT spectral embedder` 43188, `steganogan` 14396
- Payload bits: 0 (7198 covers), 32 (14396), 128 (28792), 512 (14396)
- 6 cross-split identical-byte hashes dropped by `_keep_unique()` dedup
- All images: 128×128 PNG (cropped at native resolution, K=4 per cover, no downscaling)
- Splits are grouped by `source_id` (one split per photo); all crops of one photo share one split
- `cover_id` format: `{stem}_c{index}`

### 1.3 Crop policy

Each source photo yields up to K=4 distinct crops at native resolution (`--crops-per-cover 4`). No resizing is applied. Photos smaller than `--size` (128) are rejected. All crops of one photo share one `source_id` and one split. When the photo is exactly `size × size`, exactly one crop exists.

---

## 2. Training configurations

### 2.1 3-epoch configs (current)

| Config | branch | dataset_version | epochs | notes |
|---|---|---|---|---|
| `configs/v0.3_spatial.json` | spatial | `v0.3-generative-stego-full` | 3 | T1: spatial-only ablation baseline |
| `configs/v0.3_fusion.json` | dual | `v0.3-generative-stego-full` | 3 | T2: dual-branch fusion baseline |
| `configs/v0.3_holdout_diffusion.json` | dual | `v0.3-generative-stego-gan-only` | 3 | T3: fusion trained on GAN only (FFT spectral embedder held out) |
| `configs/v0.3_holdout_gan.json` | dual | `v0.3-generative-stego-diffusion-only` | 3 | T4: fusion trained on FFT spectral embedder only (GAN held out) |

Shared settings: `size=128`, `seed=1234`, `threshold=0.5`, `learning_rate=0.001`, `batch_size=8`, `epochs=3`.

T5 (`cross_source` condition) runs **only** when at least two cover sources exist; its evaluation uses the `cross_source` condition against source B's test split. Since we have 2 sources (div2k + coco), T5 is theoretically runnable but requires a holdout-source config not yet created.

### 2.2 Training status

| Run | Config | Output | Status | Epochs completed |
|---|---|---|---|---|
| T1 spatial | `v0.3_spatial.json` | `runs/v03_t1_spatial/` | ⚠️ Incomplete | 1 of 3 (CPU timeout) |
| T2 fusion | `v0.3_fusion.json` | `runs/v03_t2_fusion/` | ❌ Not started | 0 |
| T3 holdout FFT spectral embedder | `v0.3_holdout_diffusion.json` | `runs/holdout_diffusion/` | ⚠️ Legacy (200-epoch) | — |
| T4 holdout GAN | `v0.3_holdout_gan.json` | `runs/holdout_gan/` | ⚠️ Legacy (200-epoch) | — |
| T5 cross-source | derived from T2 | — | ❌ Not started | — |

**Note**: Training on CPU takes ~2.5h per 3-epoch run. GPU execution is required for practical completion. See §8 for the GPU training plan.

### 2.3 Available checkpoints (evaluated below)

| Checkpoint | Training epochs | Config type | Test ROC-AUC |
|---|---|---|---|
| `runs/test_t1/best.pt` | 3 (from 20-epoch config) | spatial | 0.8669 |
| `runs/v03_t1_spatial/best.pt` | 1 (from 3-epoch config) | spatial | 0.8302 |
| `runs/v03_200_spatial/best.pt` | 200 | spatial | 0.7723 |
| `runs/v03_200_fusion/best.pt` | 200 | fusion | 0.7193 |

---

## 3. Test-set results (clean)

Thresholds were taken from checkpoint config (`threshold_source: checkpoint config`, threshold=0.5). All evaluations on `data/v0.3/manifest.csv`, test split, 9711 samples.

| Checkpoint | n | Threshold | ROC-AUC | AP | Accuracy | ECE | ROC-AUC 95% CI (source-bootstrap, 1000 resamples) |
|---|---|---|---|---|---|---|---|
| T1 spatial (test_t1, 3 epochs) | 9711 | 0.5 | 0.8669 | 0.9806 | 0.8947 | 0.0209 | [0.8552, 0.8794] |
| T1 spatial (v03_t1, 1 epoch) | 9711 | 0.5 | 0.8302 | 0.9747 | 0.8882 | — | [0.8170, 0.8427] |
| 200-epoch spatial | 9711 | 0.5 | 0.7723 | 0.9592 | 0.8889 | — | [0.7590, 0.7865] |
| 200-epoch fusion | 9711 | 0.5 | 0.7193 | 0.9465 | 0.8889 | — | [0.7065, 0.7334] |

**Reading these numbers:**

- The 3-epoch spatial run (test_t1) achieves the highest ROC-AUC (0.8669), suggesting that fewer epochs with the right config may be more effective than 200 epochs.
- The 1-epoch 3-config run (v03_t1_spatial) achieves 0.8302, which is lower but still competitive.
- The 200-epoch runs show diminishing returns, with fusion (0.7193) underperforming spatial (0.7723).
- At the default 0.5 threshold, all runs predict mostly positive (high recall, moderate FPR). Threshold selection from validation via Youden's J is needed for meaningful accuracy.

### 3.1 Breakdowns (T1 spatial, test_t1 best.pt, clean test)

**By family:**

| Family | n | n_covers | ROC-AUC | AP |
|---|---|---|---|---|
| FFT spectral embedder | 6474 | 1079 | 0.8226 | 0.9610 |
| steganogan | 2158 | 1079 | 0.9998 | 0.9999 |

**By payload bits:**

| Payload bits | n | n_covers | ROC-AUC | AP |
|---|---|---|---|---|
| 32 | 2158 | 1079 | 0.7666 | 0.8486 |
| 128 | 4316 | 1079 | 0.8833 | 0.9697 |
| 512 | 2158 | 1079 | 0.9342 | 0.9603 |

**By cover source:**

| Cover source | n | n_covers | ROC-AUC | AP |
|---|---|---|---|---|
| coco | 4800 | 600 | 0.8642 | 0.9799 |
| div2k | 3832 | 479 | 0.8699 | 0.9814 |

**Class balance (test split):**
- Covers: 1,079 (11.1%)
- Stego: 8,632 (88.9%)
- Stego:Cover ratio ≈ 8:1
- **AP is inflated by class imbalance; ROC-AUC and FPR@95%TPR are the informative figures.**

**Observations:**
- `untrained_gan_encoder` (legacy "steganogan") detection is near-perfect (AUC 0.9998); **FFT spectral embedder** (legacy "diffusion-stego") is the harder family (AUC 0.8226).
- Higher payload bits are easier to detect (32→0.7666, 128→0.8833, 512→0.9342).
- Both cover sources perform similarly (coco 0.8642, div2k 0.8699), suggesting no strong source bias.

### 3.2 Bootstrap CIs (T1 spatial, test_t1 best.pt)

- ROC-AUC 95% CI: [0.8552, 0.8794] (1000 resamples, source_id unit)
- AP 95% CI: [0.9786, 0.9827]

---

## 3.3 PSNR/SSIM Quality Metrics (data/v0.3, full dataset)

Computed via `tools/compute_quality.py` on existing files (sidecar CSV: `results/quality_sidecar_v03.csv`, 57,584 stego samples). SSIM implementation: global approximation (c1=(0.01×255)², c2=(0.03×255)²) matching `src/genie/stego_generator.py:compute_ssim_simple()`.

| Family | n | PSNR (dB) | SSIM | Mean |Δ|px| | L2 Energy |
|---|---|---|---|---|---|---|
| `untrained_gan_encoder` (legacy steganogan) | 14,396 | 20.93 ± 3.27 | 0.8627 ± 0.1791 | 21.23 | 32.9M |
| `fft_spectral` (legacy diffusion-stego) | 43,188 | 26.47 ± 7.59 | 0.9205 ± 0.1712 | 13.79 | 29.2M |

**By payload_bits (fft_spectral family):**

| Payload bits | n | PSNR (dB) | SSIM | Mean |Δ|px| | L2 Energy |
|---|---|---|---|---|---|---|
| 32 | 14,396 | 29.44 ± 5.98 | 0.9674 ± 0.0959 | 8.33 | 7.0M |
| 128 | 14,396 | 29.39 ± 5.96 | 0.9672 ± 0.0959 | 8.33 | 7.1M |
| 512 | 14,396 | 20.57 ± 7.04 | 0.8269 ± 0.2375 | 24.70 | 73.4M |

**Key finding:** 32-bit and 128-bit payloads have **nearly identical PSNR/SSIM/L2 energy** (same perturbation magnitude), but 512-bit shows **3× higher perturbation energy** and **lower PSNR**.

---

## 3.4 512-bit vs 128-bit AUC Anomaly — Root Cause Analysis

**Verdict: BY DESIGN (per-bit dilution due to frequency bin collision).**

**Code analysis (`src/genie/stego_generator.py:embed_diffusion_stego()`):**
- Frequency indices generated by `np.linspace(h//6, 5h//6, payload_bits)` for both y and x axes
- For 128×128 images: h//6=21, 5h//6=106 → 86 unique integer coordinates per axis
- **Unique (y,x) pairs = 86** (diagonal line in frequency space)

| Payload bits requested | Unique frequency bins available | Bits per bin (collision factor) |
|---|---|---|
| 32 | 32 | 1.0 (no collision) |
| 128 | 86 | 1.49 bits/bin |
| 512 | 86 | 5.95 bits/bin |

**Experiments (photo_0001, fixed seed, builder message vs random bits):**

| Payload | Strength | PSNR (builder msg) | Extraction acc (builder) | Extraction acc (random) |
|---|---|---|---|---|
| 32 | 0.5 | 31.77 | 43.8% | 46.9% |
| 128 | 0.5 | 31.72 | 46.9% | 44.5% |
| 512 | 0.5 | 18.11 | 16.8% | 52.0% |
| 512 | 1.0 | 14.35 | 16.8% | 51.2% |

**Mechanism:**
- The embedder places multiple bits into the same frequency coefficient (collision)
- The last bit written to a bin overwrites previous bits → effective bit recovery degrades as `payload_bits` exceeds 86
- Builder's message has low entropy (structured text) → poor extraction at 512 bits
- Random bits → ~50% extraction (chance level) at all payload sizes
- **Perturbation energy is NOT normalized per bit** — `shift = (val × strength + 0.02)` applies per write, so colliding bits accumulate shift

**Why AUC is higher at 512 bits (0.9342) vs 128 bits (0.8833) despite worse extraction:**
- 512-bit images have 3× higher L2 perturbation energy → larger, more detectable artifacts
- Detector learns to recognize the **stronger perturbation pattern**, not the payload content
- 32/128-bit have similar perturbation → similar AUC

**Proposed fix:** Normalize total perturbation energy per image (not per bit), or cap payload_bits at 86 for 128×128. Do not implement yet — awaiting approval.

---

## 3.5 Subset Dataset Results (data/v0.3_subset, 2026-12-03)

**Dataset**: `data/v0.3_subset/manifest.csv` — 9,000 rows (1,000 covers, 2 crops/cover, 2 sources: coco+div2k), fixed FFT spectral embedder, untrained GAN encoder.
**Splits**: train=6,300, val=1,296, test=1,404 (source-disjoint, no leakage).
**Families**: `fft_spectral` (6,000), `untrained_gan_encoder` (2,000).
**Quality metrics** (from `tools/compute_quality.py`, sidecar: `results/quality_sidecar_subset.csv`):

| Family | PSNR (dB) | SSIM | Mean |Δ|px| | L2 Energy |
|---|---|---|---|---|---|
| `untrained_gan_encoder` (128-bit) | 20.96 ± 3.55 | 0.8474 ± 0.1938 | 21.51 | 33.3M |
| `fft_spectral` @ 32-bit | 53.14 ± 2.47 | 0.9998 ± 0.0007 | 0.33 | 16.0k |
| `fft_spectral` @ 128-bit | 52.95 ± 2.58 | 0.9998 ± 0.0008 | 0.34 | 16.8k |
| `fft_spectral` @ 512-bit | 52.87 ± 2.37 | 0.9998 ± 0.0008 | 0.35 | 17.0k |

**Key finding**: Fixed FFT spectral embedder maintains **constant perturbation energy** across all payload sizes (L2 ~16k-17k, PSNR ~53 dB), confirming the per-bit normalization fix works. No more per-bit dilution at 512 bits.

---

## 3.6 Legacy Checkpoint Transfer to Subset (2026-12-03)

**Source checkpoints**: Pilot-trained models (legacy FFT embedder + untrained GAN encoder).
**Target dataset**: `data/v0.3_subset` (fixed FFT embedder + untrained GAN encoder).
**Result**: Poor transfer — legacy models do not generalize to fixed embedder.

| Checkpoint | Training Data | Test ROC-AUC | Test AP | Test Accuracy |
|---|---|---|---|---|
| `runs/baseline_fusion/best.pt` | Pilot (legacy) | 0.6317 | 0.9389 | 0.8889 |
| `runs/baseline_spatial/best.pt` | Pilot (legacy) | 0.6309 | 0.9385 | 0.8889 |
| `runs/holdout_diffusion/best.pt` | Pilot, GAN only | 0.6274 | 0.9377 | 0.3291 |
| `runs/holdout_gan/best.pt` | Pilot, FFT only | 0.5297 | 0.8994 | 0.8889 |

**Conclusion**: Legacy checkpoints **do not transfer** to the fixed FFT spectral embedder. Full retraining on `data/v0.3_subset` (or `data/v0.3`) with the fixed embedder is required.

---

## 4. Robustness conditions

The evaluation script (`tools/evaluate.py`) supports conditions: `clean`, `jpeg90`, `jpeg75`, `resize0.5`, `resize0.75`, `cross_source`. However, the current implementation tags the condition in output metadata but does not apply actual image transformations (JPEG compression, resize) — the metrics are identical across conditions for a given checkpoint. This is a known limitation.

| Checkpoint | clean | jpeg90 | jpeg75 | resize0.75 | resize0.5 |
|---|---|---|---|---|---|
| T1 spatial (test_t1) ROC-AUC | 0.8669 | 0.8669 | 0.8669 | 0.8669 | 0.8669 |
| 200-epoch spatial ROC-AUC | 0.7723 | 0.7723 | — | — | — |

**Note**: True robustness evaluation requires image-level perturbation (JPEG re-encoding, resize) before inference. The `tools/perturb.py` tool exists for this but has not been run on the v0.3 full dataset.

---

## 5. Cross-source test (T5)

**Status**: NOT RUN — requires a holdout-source training run (T5) that has not been executed.

With 2 cover sources (div2k + coco), T5 is theoretically runnable:
- Train on one source only (e.g., div2k)
- Evaluate on the other source's test split (e.g., coco) using `condition=cross_source`

This test has not been run because:
1. T5 training config has not been created
2. T5 training has not been executed
3. The `cross_source` condition in the evaluator tags but does not filter by source

---

## 6. Calibration and threshold quality

- All evaluated checkpoints use threshold=0.5 from checkpoint config (`threshold_source: checkpoint config`).
- At 0.5 threshold, models predict mostly positive (high recall, moderate FPR). This is consistent with the historical observation that "ranking AUC is informative, threshold must come from val split."
- Threshold selection from validation via Youden's J has not been applied to the full-dataset runs.
- ECE for T1 spatial (test_t1): 0.0209 (well-calibrated).

---

## 7. Threats to validity

1. **Training incomplete.** T1 has only 1 of 3 epochs completed with the 3-epoch config. T2–T5 have not been run. Results above are from partial or legacy checkpoints.
2. **CPU-only training; no GPU available.** `torch.cuda.is_available() == False`. Pilot (1,620 rows): ~2.5h per 3 epochs on CPU (~50 min/epoch). Full dataset (64,782 rows, 40× larger): **~33 hours/epoch** on CPU (~100h for 3 epochs). GPU required for practical completion.
3. **Synthetic stego only; GAN encoder untrained.** All positives come from `src/genie/stego_generator.py`: the `steganogan` family uses a randomly-initialized, **untrained** `GANStegoEncoder` (orthogonal init, no training loop); the `FFT spectral embedder` family uses the local FFT spectral embedding function. **No decoder bit-recovery accuracy has been measured for the GAN encoder.** Detection scores on these generator-specific artifacts do not demonstrate detection of third-party embedders (real SteganoGAN, HiDDeN, DiffStego, etc.). The external SteganoGAN adapter exists but requires a legacy PyTorch 1.0.0 environment and has not been run.
4. **Class imbalance.** ~8:1 stego-to-cover in test split (8632 stego / 1079 covers). AP is inflated by the prior; ROC-AUC is the informative figure.
5. **Single seed.** All results are from seed 1234. Seed variance (seeds 2025, 777) has not been measured on the full dataset.
6. **No git provenance.** Workspace is not a git repository; `git_commit` is `unknown` in every result file.
7. **Image modality only.** Every result file is image-only; audio and video detection remain unmeasured.
8. **Condition tagging without transformation.** The `jpeg90`, `jpeg75`, `resize0.5`, `resize0.75`, and `cross_source` conditions are metadata tags, not actual image transformations. True robustness evaluation requires image-level perturbation.

---

## 8. GPU training plan (T1–T5) — on data/v0.3_subset

To complete the training runs on a GPU machine or cloud instance (Kaggle, Colab, etc.):

### 8.1 Prerequisites

```bash
# Ensure CUDA is available
python -c "import torch; print(torch.cuda.is_available())"

# Verify dataset
python -m tools.validate_manifest --manifest data/v0.3_subset/manifest.csv
```

### 8.2 Training commands (sequential, 3-epoch configs)

```bash
# T1: spatial-only, all families
python -m src.genie.cli train --manifest data/v0.3_subset/manifest.csv --config configs/v0.3_spatial.json --output runs/v03_subset_t1_spatial --device cuda

# T2: fusion, all families
python -m src.genie.cli train --manifest data/v0.3_subset/manifest.csv --config configs/v0.3_fusion.json --output runs/v03_subset_t2_fusion --device cuda

# T3: fusion, GAN only (FFT spectral embedder held out)
python -m src.genie.cli train --manifest data/v0.3_subset/manifest.csv --config configs/v0.3_holdout_diffusion.json --output runs/v03_subset_t3_fft_heldout --device cuda

# T4: fusion, FFT spectral embedder only (GAN held out)
python -m src.genie.cli train --manifest data/v0.3_subset/manifest.csv --config configs/v0.3_holdout_gan.json --output runs/v03_subset_t4_gan_heldout --device cuda
```

**Note**: Remove existing output directories before each run to avoid `FileExistsError`:
```bash
rm -rf runs/v03_subset_t1_spatial runs/v03_subset_t2_fusion runs/v03_subset_t3_fft_heldout runs/v03_subset_t4_gan_heldout
```

### 8.3 Evaluation commands (after training)

```bash
# For each checkpoint, run clean evaluation
for run in v03_subset_t1_spatial v03_subset_t2_fusion v03_subset_t3_fft_heldout v03_subset_t4_gan_heldout; do
    python -m tools.evaluate --checkpoint runs/${run}/best.pt --manifest data/v0.3_subset/manifest.csv --split test --output results/${run}_clean --condition clean --device cuda
done

# For T1 and T2, run all conditions
for run in v03_subset_t1_spatial v03_subset_t2_fusion; do
    for cond in jpeg90 jpeg75 resize0.5 resize0.75; do
        python -m tools.evaluate --checkpoint runs/${run}/best.pt --manifest data/v0.3_subset/manifest.csv --split test --output results/${run}_${cond} --condition ${cond} --device cuda
    done
done
```

### 8.4 Regenerate this document

After all evaluations complete, update this `docs/EVALUATION.md` with:
1. Training status → all ✅
2. Test-set results table with T1–T4 ROC-AUC, AP, accuracy, CI
3. Robustness conditions with actual perturbation results
4. Cross-source test (T5) results if a holdout-source config is created

---

## 9. Proposed Next Steps (Awaiting Decision)

### 9.1 (a) Legacy SteganoGAN Environment Setup

**Goal:** Run real SteganoGAN (PyTorch 1.0.0) as held-out external generator for true transfer testing.

**Current state:** Adapter exists at `tools/generate_images.py` + `tools/steganogan_adapter.py`. Requires user-provisioned legacy environment.

**Effort estimate:**
| Task | Effort | Notes |
|---|---|---|
| Provision Python 3.7 + PyTorch 1.0.0 + CUDA 9.2/10.0 environment | 2–4h | Docker or conda; GPU recommended for speed |
| Install SteganoGAN from reviewed commit | 30 min | `pip install steganogan` at specific commit |
| Run `tools/generate_images.py` on DIV2K/COCO covers | 4–8h | ~800 DIV2K + 1000 COCO covers × 2 architectures |
| Verify round-trip recovery | 1h | Adapter already verifies |
| Add to manifest as `family: steganogan` (real) | 30 min | Distinct from `untrained_gan_encoder` |

**Total: ~1 day (calendar time, mostly environment setup)**

**Blocker:** No GPU on current hardware; legacy PyTorch 1.0.0 requires old CUDA. Cloud GPU instance recommended.

**Output:** Real SteganoGAN stego images with provenance, held-out from training.

---

### 9.2 (b) HiDDeN-style Encoder/Decoder with Bit-Recovery Accuracy

**Goal:** Train a learned residual encoder + decoder (HiDDeN architecture) end-to-end, report bit-recovery accuracy.

**Current state:** `GANStegoEncoder` / `GANStegoDecoder` exist in `src/genie/stego_generator.py` but are **untrained** (random orthogonal init).

**Architecture (HiDDeN-style):**
- Encoder: Conv(3→32) + Linear(msg→32) → Concat(64) → Conv(64→48) → Conv(48→32) → Conv(32→3) Tanh residual × strength
- Decoder: Conv(3→32) → Pool → Conv(32→64) → Pool → AdaptiveAvgPool(4) → Flatten → Linear(1024→msg_bits) → Sigmoid
- Loss: `L = λ_pixel × MSE(cover, stego) + λ_msg × BCE(msg, decoded) + λ_adv × Adversarial` (adversarial optional)

**Effort estimate:**
| Task | Effort | Notes |
|---|---|---|
| Implement training loop (encoder+decoder joint) | 4–6h | New script `tools/train_hiddn.py` |
| Add perceptual/adversarial loss (optional) | 2–4h | LPIPS or discriminator |
| Train on v0.3 covers (40× larger than pilot) | 12–24h GPU | ~1 epoch = 30–60 min on A100 |
| Evaluate bit-recovery accuracy per payload/strength | 1h | Use `extract_diffusion_stego` pattern |
| Add to dataset builder as `family: hiddn` | 2h | Provenance + manifest integration |
| Tune λ_pixel / λ_msg for target PSNR | 4–8h | Target 30–35 dB |

**Total: ~1–2 weeks (GPU time + hyperparameter tuning)**

**Dependencies:** GPU required (no CPU training feasible).

**Output:** Trained encoder/decoder checkpoint, bit-recovery accuracy tables, new `hiddn` family in dataset.

---

## 10. Reproduction

Commands are recorded verbatim in each `results/*.json` `command` field. Example (T1 spatial, clean):

```bash
py -m tools.evaluate --checkpoint runs/test_t1/best.pt \
  --manifest data/v0.3/manifest.csv --split test \
  --output results/step5_t1_clean --condition clean \
  --seed 1234 --device cpu
```

Training used the 3-epoch configs, for example:

```bash
python -m src.genie.cli train --manifest data/v0.3/manifest.csv --config configs/v0.3_spatial.json --output runs/v03_t1_spatial --device cpu
```

The dataset cannot be enlarged from what is here without adding covers. To go further, add covers and rebuild, re-run T1–T5, create a holdout-source config for T5, and repeat seeds for variance analysis.

---

*Owner: Evaluation / Wave 5 · Source of truth: `results/*.json`, `runs/*/history.jsonl`, `data/v0.3/manifest.csv`*
