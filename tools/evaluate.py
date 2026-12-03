"""
GENIE-Forensics v0.3.0 — Unified Checkpoint Evaluator
Runs checkpoint inference on a manifest split, exports per-sample predictions (.jsonl),
and computes metrics, clustered bootstrap CIs, breakdowns, and calibration data (.json).

Usage:
    py -m tools.evaluate --checkpoint runs/baseline_fusion/best.pt ^
        --manifest data/v0.3/manifest.csv --split test --output results/baseline_fusion_clean
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

# Ensure src/ is importable when invoked as `py -m tools.evaluate` without editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from genie.common import digest  # noqa: E402
from genie.data import manifest  # noqa: E402
from genie.media import decode  # noqa: E402
from genie.model import load_model  # noqa: E402
from genie.training import predict_units  # noqa: E402

VALID_SPLITS = ("train", "val", "test", "holdout")
VALID_CONDITIONS = (
    "clean",
    "jpeg90",
    "jpeg75",
    "resize0.5",
    "resize0.75",
    "cross_source",
)

# Family name display mapping — pre-2026-12-03 artifacts use legacy names.
# "steganogan" → untrained GAN encoder (randomly initialized, no training).
# "diffusion-stego" → FFT spectral embedder.
FAMILY_DISPLAY = {
    "steganogan": "untrained_gan_encoder",
    "diffusion-stego": "fft_spectral",
    "untrained_gan_encoder": "untrained_gan_encoder",
    "fft_spectral": "fft_spectral",
}


def _display_family(fam: str) -> str:
    """Return display name for a family key, falling back to the key itself."""
    return FAMILY_DISPLAY.get(fam, fam)


def _parse_int(value: Any, default: int = 0) -> int:
    """Parse an integer CSV field, returning default when missing or blank."""
    if value is None:
        return default
    text = str(value).strip()
    return int(text) if text else default


def _parse_float(value: Any, default: float = 0.0) -> float:
    """Parse a float CSV field, returning default when missing or blank."""
    if value is None:
        return default
    text = str(value).strip()
    return float(text) if text else default


def _resolve_csv_path(base_dir: Path, raw_path: str) -> str:
    """Resolve a manifest or sidecar path identically to genie.data.manifest()."""
    return str((base_dir / raw_path).resolve())


def _load_extra_metadata(manifest_path: Path) -> dict[str, dict[str, Any]]:
    """
    Read payload_bits and strength from the raw manifest CSV and optional manifest_extra.csv
    sidecar, keyed by resolved path string matching genie.data.manifest().
    """
    resolved_manifest = manifest_path.resolve()
    base_dir = resolved_manifest.parent
    metadata: dict[str, dict[str, Any]] = {}

    with resolved_manifest.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            resolved = _resolve_csv_path(base_dir, row["path"])
            metadata[resolved] = {
                "payload_bits": _parse_int(row.get("payload_bits"), 0),
                "strength": _parse_float(row.get("strength"), 0.0),
                "cover_source": str(row.get("cover_source") or "").strip(),
            }

    sidecar_path = base_dir / "manifest_extra.csv"
    if sidecar_path.is_file():
        with sidecar_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                raw_path = row.get("path", "").strip()
                if not raw_path:
                    continue
                resolved = _resolve_csv_path(base_dir, raw_path)
                entry = metadata.setdefault(
                    resolved,
                    {"payload_bits": 0, "strength": 0.0, "cover_source": ""},
                )
                if str(row.get("payload_bits", "")).strip():
                    entry["payload_bits"] = _parse_int(row.get("payload_bits"), entry["payload_bits"])
                if str(row.get("strength", "")).strip():
                    entry["strength"] = _parse_float(row.get("strength"), entry["strength"])

    return metadata


def _get_git_commit(repo_root: Path) -> str:
    """Return current git HEAD SHA, or 'unknown' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = proc.stdout.strip()
    return commit if proc.returncode == 0 and commit else "unknown"


def compute_fpr_at_95tpr(
    labels: Sequence[int],
    scores: Sequence[float],
    target_tpr: float = 0.95,
) -> float | None:
    """
    Sweep unique score thresholds descending and return the lowest FPR among
    thresholds achieving TPR >= target_tpr. Returns None if <2 classes or 0 positives.
    """
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None

    # Sort scores descending; evaluate cumulative TP/FP at the end of each tied score group.
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    distinct_mask = np.r_[np.diff(s_sorted) != 0, True]

    tpr = tp_cum[distinct_mask] / n_pos
    fpr = fp_cum[distinct_mask] / n_neg
    valid_fpr = fpr[tpr >= target_tpr]
    return float(np.min(valid_fpr)) if len(valid_fpr) > 0 else 1.0


def compute_calibration(
    labels: Sequence[int],
    scores: Sequence[float],
    n_bins: int = 10,
) -> tuple[float, dict[str, list[float | None]]]:
    """
    Compute Expected Calibration Error (ECE) and reliability diagram statistics
    over n_bins equal-width bins in [0.0, 1.0].
    """
    y = np.asarray(labels, dtype=float)
    s = np.asarray(scores, dtype=float)
    if len(y) == 0:
        raise ValueError("Cannot compute calibration on empty predictions")
    if not (np.isfinite(y).all() and np.isfinite(s).all()):
        raise ValueError("Non-finite label or score encountered")

    s_clipped = np.clip(s, 0.0, 1.0)
    bin_edges = [round(i / n_bins, 4) for i in range(n_bins + 1)]
    mean_confidence: list[float | None] = []
    fraction_positive: list[float | None] = []
    ece = 0.0
    n_total = len(y)

    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (s_clipped >= lo) & (s_clipped <= hi)
        else:
            mask = (s_clipped >= lo) & (s_clipped < hi)

        bin_n = int(np.sum(mask))
        if bin_n == 0:
            mean_confidence.append(None)
            fraction_positive.append(None)
            continue

        bin_conf = float(np.mean(s_clipped[mask]))
        bin_acc = float(np.mean(y[mask]))
        mean_confidence.append(bin_conf)
        fraction_positive.append(bin_acc)
        ece += abs(bin_acc - bin_conf) * (bin_n / n_total)

    reliability_data = {
        "bin_edges": bin_edges,
        "mean_confidence": mean_confidence,
        "fraction_positive": fraction_positive,
    }
    return float(ece), reliability_data


def compute_classification_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    threshold: float,
) -> tuple[dict[str, Any], dict[str, list[float | None]]]:
    """Compute overall binary detection metrics and calibration data."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(y) == 0:
        raise ValueError("Cannot compute metrics on empty predictions")

    two_classes = len(set(y.tolist())) == 2
    roc_auc = float(roc_auc_score(y, s)) if two_classes else None
    average_precision = float(average_precision_score(y, s)) if two_classes else None
    fpr_at_95tpr = compute_fpr_at_95tpr(y, s) if two_classes else None
    accuracy = float(np.mean((s >= threshold).astype(int) == y))
    ece, reliability_data = compute_calibration(y, s, n_bins=10)

    metrics = {
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "fpr_at_95tpr": fpr_at_95tpr,
        "accuracy": accuracy,
        "ece": ece,
    }
    return metrics, reliability_data


def _slice_roc_ap(
    covers: Sequence[dict[str, Any]],
    stego_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate a stego subset against all covers in the split."""
    combined = list(covers) + list(stego_rows)
    labels = [int(row["label"]) for row in combined]
    scores = [float(row["score"]) for row in combined]
    two_classes = len(set(labels)) == 2
    return {
        "n": len(stego_rows),
        "n_covers": len(covers),
        "roc_auc": float(roc_auc_score(labels, scores)) if two_classes else None,
        "ap": float(average_precision_score(labels, scores)) if two_classes else None,
    }


def compute_breakdowns(predictions: Sequence[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute per-family, per-payload-bits and per-cover-source breakdowns."""
    covers = [row for row in predictions if int(row["label"]) == 0]
    stego = [row for row in predictions if int(row["label"]) == 1]

    families = sorted({str(row["family"]) for row in stego if str(row["family"]).strip()})
    by_family = {
        _display_family(fam): _slice_roc_ap(covers, [row for row in stego if row["family"] == fam])
        for fam in families
    }

    payload_sizes = sorted({int(row["payload_bits"]) for row in stego if int(row["payload_bits"]) > 0})
    by_payload_bits = {
        str(bits): _slice_roc_ap(covers, [row for row in stego if int(row["payload_bits"]) == bits])
        for bits in payload_sizes
    }

    # Each cover source is scored against its own covers so source-specific bias
    # cannot be hidden by pooling sources into one ROC curve.
    sources = sorted(
        {
            str(row.get("cover_source", "")).strip()
            for row in predictions
            if str(row.get("cover_source", "")).strip()
        }
    )
    by_cover_source: dict[str, dict[str, Any]] = {}
    for source in sources:
        source_covers = [
            row for row in covers if str(row.get("cover_source", "")) == source
        ]
        source_stego = [
            row for row in stego if str(row.get("cover_source", "")) == source
        ]
        if source_covers and source_stego:
            by_cover_source[source] = _slice_roc_ap(source_covers, source_stego)

    return {
        "by_family": by_family,
        "by_payload_bits": by_payload_bits,
        "by_cover_source": by_cover_source,
    }


def compute_bootstrap_ci(
    predictions: Sequence[dict[str, Any]],
    n_resamples: int = 1000,
    seed: int = 1234,
) -> dict[str, Any]:
    """
    Compute 95% percentile bootstrap CIs by resampling source_id groups with replacement.
    Degenerate single-class bootstrap samples are ignored; returns None if none are valid.
    """
    grouped: dict[str, list[tuple[int, float]]] = {}
    for row in predictions:
        grouped.setdefault(str(row["source_id"]), []).append((int(row["label"]), float(row["score"])))

    group_keys = sorted(grouped.keys())
    group_labels = [np.array([item[0] for item in grouped[k]], dtype=int) for k in group_keys]
    group_scores = [np.array([item[1] for item in grouped[k]], dtype=float) for k in group_keys]
    group_has_pos = np.array([bool(np.any(arr == 1)) for arr in group_labels], dtype=bool)
    group_has_neg = np.array([bool(np.any(arr == 0)) for arr in group_labels], dtype=bool)

    n_groups = len(group_keys)
    rng = np.random.default_rng(seed)
    roc_samples: list[float] = []
    ap_samples: list[float] = []

    if n_groups > 0 and np.any(group_has_pos) and np.any(group_has_neg):
        for _ in range(n_resamples):
            sampled = rng.integers(0, n_groups, size=n_groups)
            if not (np.any(group_has_pos[sampled]) and np.any(group_has_neg[sampled])):
                continue
            boot_y = np.concatenate([group_labels[idx] for idx in sampled])
            boot_s = np.concatenate([group_scores[idx] for idx in sampled])
            roc_samples.append(float(roc_auc_score(boot_y, boot_s)))
            ap_samples.append(float(average_precision_score(boot_y, boot_s)))

    roc_ci = (
        [float(v) for v in np.percentile(roc_samples, [2.5, 97.5])]
        if roc_samples
        else None
    )
    ap_ci = (
        [float(v) for v in np.percentile(ap_samples, [2.5, 97.5])]
        if ap_samples
        else None
    )
    return {
        "method": "bootstrap",
        "n_resamples": n_resamples,
        "resample_unit": "source_id",
        "roc_auc_ci95": roc_ci,
        "ap_ci95": ap_ci,
    }


def evaluate_checkpoint(
    checkpoint: str | Path,
    manifest_path: str | Path,
    split: str,
    output_prefix: str | Path,
    condition: str = "clean",
    run_name: str | None = None,
    threshold: float | None = None,
    seed: int = 1234,
    device: str = "cpu",
    command_str: str | None = None,
) -> dict[str, Any]:
    """
    Evaluate a genie-v2 checkpoint on a manifest split, writing <prefix>.jsonl and <prefix>.json.
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split '{split}'; expected one of {VALID_SPLITS}")
    if condition not in VALID_CONDITIONS:
        raise ValueError(f"Invalid condition '{condition}'; expected one of {VALID_CONDITIONS}")

    ckpt_path = Path(checkpoint)
    manifest_file = Path(manifest_path)

    model, state = load_model(ckpt_path, device)
    checkpoint_sha256 = digest(ckpt_path)

    all_rows = manifest(manifest_file, verify=False)
    rows = [row for row in all_rows if row["split"] == split]
    if not rows:
        raise ValueError(f"No rows found in manifest '{manifest_file}' for split '{split}'")

    extra_meta = _load_extra_metadata(manifest_file)

    if threshold is not None:
        eval_threshold = float(threshold)
        threshold_source = "cli --threshold"
    else:
        eval_threshold = float(state["config"]["threshold"])
        threshold_source = "checkpoint config"

    if not math.isfinite(eval_threshold):
        raise ValueError(f"Invalid non-finite threshold: {eval_threshold}")

    resolved_run = run_name if run_name is not None else ckpt_path.resolve().parent.name

    predictions: list[dict[str, Any]] = []
    model.eval()
    with torch.inference_mode():
        for row in rows:
            units, _ = decode(row["path"], state["config"])
            logit, _ = predict_units(model, units, device)
            score = float(torch.sigmoid(logit).cpu())

            row_meta = extra_meta.get(row["path"], {})
            label = int(row["label"])
            family = "" if label == 0 else str(row["family"]).strip()
            payload_bits = 0 if label == 0 else int(row_meta.get("payload_bits", 0))
            strength = 0.0 if label == 0 else float(row_meta.get("strength", 0.0))

            predictions.append(
                {
                    "path": row["path"],
                    "source_id": str(row["source_id"]),
                    "cover_source": str(row_meta.get("cover_source", "")),
                    "label": label,
                    "family": family,
                    "payload_bits": payload_bits,
                    "strength": strength,
                    "score": score,
                    "split": str(row["split"]),
                    "condition": condition,
                }
            )

    labels = [pred["label"] for pred in predictions]
    scores = [pred["score"] for pred in predictions]
    overall_metrics, reliability_data = compute_classification_metrics(labels, scores, eval_threshold)
    breakdowns = compute_breakdowns(predictions)
    confidence_intervals = compute_bootstrap_ci(predictions, n_resamples=1000, seed=seed)

    prefix_str = str(output_prefix)
    jsonl_path = Path(f"{prefix_str}.jsonl")
    json_path = Path(f"{prefix_str}.json")
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    with jsonl_path.open("w", encoding="utf-8", newline="\n") as stream:
        for pred in predictions:
            stream.write(json.dumps(pred, allow_nan=False) + "\n")

    results: dict[str, Any] = {
        "run": resolved_run,
        "condition": condition,
        "split": split,
        "seed": int(seed),
        "git_commit": _get_git_commit(_REPO_ROOT),
        "command": command_str or f"py -m tools.evaluate --checkpoint {ckpt_path} --manifest {manifest_file} --split {split} --output {prefix_str}",
        "checkpoint_sha256": checkpoint_sha256,
        "n_samples": len(predictions),
        "threshold": eval_threshold,
        "threshold_source": threshold_source,
        "metrics": overall_metrics,
        "confidence_intervals": confidence_intervals,
        "breakdowns": breakdowns,
        "reliability_data": reliability_data,
    }

    with json_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(results, indent=2, allow_nan=False) + "\n")

    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tools.evaluate",
        description="Evaluate a GENIE-Forensics checkpoint on a dataset split",
    )
    parser.add_argument("--checkpoint", required=True, help="Path to genie-v2 checkpoint (.pt)")
    parser.add_argument("--manifest", required=True, help="Path to manifest CSV")
    parser.add_argument("--split", required=True, choices=VALID_SPLITS, help="Split to evaluate")
    parser.add_argument(
        "--output",
        required=True,
        help="Output path prefix (writes <prefix>.jsonl and <prefix>.json)",
    )
    parser.add_argument(
        "--condition",
        default="clean",
        choices=VALID_CONDITIONS,
        help="Evaluation condition tag (default: clean)",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run name (default: checkpoint parent directory name)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Decision threshold override (default: checkpoint config threshold)",
    )
    parser.add_argument("--seed", type=int, default=1234, help="Bootstrap RNG seed (default: 1234)")
    parser.add_argument("--device", default="cpu", help="Torch device (default: cpu)")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(raw_argv)

    command_str = subprocess.list2cmdline(["py", "-m", "tools.evaluate", *raw_argv])
    try:
        results = evaluate_checkpoint(
            checkpoint=args.checkpoint,
            manifest_path=args.manifest,
            split=args.split,
            output_prefix=args.output,
            condition=args.condition,
            run_name=args.run_name,
            threshold=args.threshold,
            seed=args.seed,
            device=args.device,
            command_str=command_str,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    m = results["metrics"]
    roc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "null"
    ap_str = f"{m['average_precision']:.4f}" if m["average_precision"] is not None else "null"
    acc_str = f"{m['accuracy']:.4f}"
    print(f"ROC-AUC={roc_str} AP={ap_str} ACC={acc_str}")


if __name__ == "__main__":
    main()
