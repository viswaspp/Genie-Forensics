# Team ownership and contracts

| Role | Modules | Responsibility |
|---|---|---|
| A: Data | media.py, data.py, tools/generate_images.py | Controls, source grouping, verified embedding and provenance |
| B: ML | model.py, training.py, configs | Architecture, ablations, training, checkpoint approval |
| C: Evaluation | explain.py, tests, robustness tool | Metrics, robustness, calibration, false positives, faithfulness |
| D: Integration | api.py, reporting.py, security.py, frontend, Docker | Local workflows, trust boundaries, integration and deployment checks |

Decoder contract: return a float32 tensor of shape N x 3 x H x W and one region record per unit. N is bounded by config. Pixel units use RGB values in [0,1]; audio units are log-STFT magnitudes, not calibrated image pixels. Shared representation is an engineering baseline, not evidence of optimal multimodal learning.

Model contract: N x 3 x H x W input; per-unit detection logits; optional family logits; spatial features for Grad-CAM. Inference uses the mean unit logit. Training samples one unit per media item for bounded memory. Clip labels are valid only if all eligible units carry the assigned label. For sparse embedding, replace this with a tested multiple-instance or region-supervised implementation.

Checkpoint contract: format genie-v2, weights, config, families, supported_modalities, dataset_manifest_sha256, epoch, torch_version. The earlier standalone genie-image-baseline-0.1 checkpoint is not migrated automatically. Model changes require a new format identifier, characterization tests and consumer review.

Contribution gate: read relevant code; add characterization tests for current behavior; make focused changes; run Python checks, relevant tests and frontend build. Never promote generated code solely because it looks plausible. New modes require real data-backed validation rather than synthetic success labels.
