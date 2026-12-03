"""
Tests for tools/evaluate.py

Uses synthetic unit-test fixtures ONLY (never real datasets or production weights).
All outputs are isolated inside pytest's tmp_path.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from genie.common import digest  # noqa: E402
from genie.model import Detector  # noqa: E402
from tools.evaluate import (  # noqa: E402
    compute_bootstrap_ci,
    compute_calibration,
    compute_classification_metrics,
    compute_fpr_at_95tpr,
    main,
    FAMILY_DISPLAY,
    _display_family,
)


def _create_synthetic_checkpoint(ckpt_path: Path, families: list[str]) -> Path:
    """Create a synthetic Detector(branch='dual') genie-v2 checkpoint for unit testing ONLY."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)
    model = Detector(branch="dual", families=families)
    config = {
        "size": 128,
        "max_video_frames": 16,
        "max_audio_seconds": 30,
        "sample_rate": 16000,
        "batch_size": 8,
        "epochs": 1,
        "learning_rate": 0.001,
        "seed": 1234,
        "threshold": 0.5,
        "branch": "dual",
        "dataset_version": "synthetic-unit-test-v0.3",
    }
    torch.save(
        {
            "format": "genie-v2",
            "weights": model.state_dict(),
            "config": config,
            "families": families,
            "supported_modalities": ["image"],
            "dataset_manifest_sha256": "0" * 64,
            "epoch": 1,
            "torch_version": str(torch.__version__),
        },
        ckpt_path,
    )
    return ckpt_path


def _create_synthetic_png(path: Path, seed: int) -> str:
    """Write a synthetic 128x128 RGB PNG for unit testing ONLY and return its SHA-256."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)
    return digest(path)


def _build_synthetic_fixture_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """
    Create synthetic unit-test fixture ONLY:
    - 10 synthetic 128x128 PNGs (5 covers + 5 stego across 2 families and payload_bits {32, 128})
    - 9-column manifest.csv in tmp_path
    - Synthetic Detector(branch='dual') genie-v2 checkpoint
    """
    families = ["steganogan", "diffusion-stego"]
    ckpt_path = _create_synthetic_checkpoint(tmp_path / "runs" / "synth_dual" / "best.pt", families)

    media_dir = tmp_path / "data"
    rows: list[dict[str, object]] = []

    # 5 covers (source_id src_0..src_4)
    for idx in range(5):
        img_path = media_dir / "covers" / f"cover_{idx:02d}.png"
        sha = _create_synthetic_png(img_path, seed=100 + idx)
        rows.append(
            {
                "path": str(img_path.relative_to(tmp_path)),
                "label": 0,
                "source_id": f"src_{idx}",
                "split": "test",
                "family": "",
                "sha256": sha,
                "payload_bits": 0,
                "strength": 0.0,
                "cover_id": f"cover_{idx:02d}",
                "cover_source": "synthetic",
            }
        )

    # 5 stego across 2 families and payload_bits {32, 128}
    stego_specs = [
        ("steganogan", 128, 0.5, "src_0", "cover_00"),
        ("steganogan", 128, 1.0, "src_1", "cover_01"),
        ("diffusion-stego", 32, 0.5, "src_2", "cover_02"),
        ("diffusion-stego", 32, 1.0, "src_3", "cover_03"),
        ("diffusion-stego", 128, 1.0, "src_4", "cover_04"),
    ]
    for idx, (family, payload_bits, strength, source_id, cover_id) in enumerate(stego_specs):
        img_path = media_dir / "stego" / f"stego_{idx:02d}.png"
        sha = _create_synthetic_png(img_path, seed=200 + idx)
        rows.append(
            {
                "path": str(img_path.relative_to(tmp_path)),
                "label": 1,
                "source_id": source_id,
                "split": "test",
                "family": family,
                "sha256": sha,
                "payload_bits": payload_bits,
                "strength": strength,
                "cover_id": cover_id,
                "cover_source": "synthetic",
            }
        )

    manifest_path = tmp_path / "manifest.csv"
    fieldnames = [
        "path",
        "label",
        "source_id",
        "split",
        "family",
        "sha256",
        "payload_bits",
        "strength",
        "cover_id",
        "cover_source",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return ckpt_path, manifest_path


# ---------------------------------------------------------------------------
# End-to-end evaluation & contract schema tests (synthetic fixture)
# ---------------------------------------------------------------------------


def test_evaluate_end_to_end_contracts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt_path, manifest_path = _build_synthetic_fixture_dataset(tmp_path)
    out_prefix = tmp_path / "results" / "nested" / "synth_dual_resize0.5"

    main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--manifest",
            str(manifest_path),
            "--split",
            "test",
            "--output",
            str(out_prefix),
            "--condition",
            "resize0.5",
            "--seed",
            "1234",
            "--device",
            "cpu",
        ]
    )

    stdout = capsys.readouterr().out.strip()
    assert stdout.startswith("ROC-AUC=")
    assert " AP=" in stdout
    assert " ACC=" in stdout

    jsonl_path = Path(f"{out_prefix}.jsonl")
    json_path = Path(f"{out_prefix}.json")
    assert jsonl_path.is_file()
    assert json_path.is_file()

    # Validate §2 predictions.jsonl schema (10 lines, exact keys & types)
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    expected_jsonl_keys = {
        "path",
        "source_id",
        "cover_source",
        "label",
        "family",
        "payload_bits",
        "strength",
        "score",
        "split",
        "condition",
    }
    for line in lines:
        rec = json.loads(line)
        assert set(rec.keys()) == expected_jsonl_keys
        assert Path(rec["path"]).is_absolute()
        assert rec["label"] in (0, 1)
        assert isinstance(rec["payload_bits"], int)
        assert isinstance(rec["strength"], float)
        assert 0.0 <= rec["score"] <= 1.0
        assert rec["split"] == "test"
        assert rec["condition"] == "resize0.5"
        if rec["label"] == 0:
            assert rec["family"] == ""
            assert rec["payload_bits"] == 0
            assert rec["strength"] == 0.0
        else:
            assert rec["family"] in {"steganogan", "diffusion-stego"}
            assert rec["payload_bits"] in {32, 128}
            assert rec["strength"] in {0.5, 1.0}

    # Validate §3 results.json schema
    res = json.loads(json_path.read_text(encoding="utf-8"))
    expected_top_keys = {
        "run",
        "condition",
        "split",
        "seed",
        "git_commit",
        "command",
        "checkpoint_sha256",
        "n_samples",
        "threshold",
        "threshold_source",
        "metrics",
        "confidence_intervals",
        "breakdowns",
        "reliability_data",
    }
    assert set(res.keys()) == expected_top_keys
    assert res["run"] == "synth_dual"
    assert res["condition"] == "resize0.5"
    assert res["split"] == "test"
    assert res["seed"] == 1234
    assert isinstance(res["git_commit"], str) and len(res["git_commit"]) > 0
    assert "tools.evaluate" in res["command"]
    assert res["checkpoint_sha256"] == digest(ckpt_path)
    assert res["n_samples"] == 10
    assert res["threshold"] == 0.5
    assert res["threshold_source"] == "checkpoint config"

    metrics = res["metrics"]
    assert set(metrics.keys()) == {"roc_auc", "average_precision", "fpr_at_95tpr", "accuracy", "ece"}
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["average_precision"] <= 1.0
    assert 0.0 <= metrics["fpr_at_95tpr"] <= 1.0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0

    ci = res["confidence_intervals"]
    assert ci["method"] == "bootstrap"
    assert ci["n_resamples"] == 1000
    assert ci["resample_unit"] == "source_id"
    assert len(ci["roc_auc_ci95"]) == 2
    assert len(ci["ap_ci95"]) == 2
    assert ci["roc_auc_ci95"][0] <= ci["roc_auc_ci95"][1]
    assert ci["ap_ci95"][0] <= ci["ap_ci95"][1]

    by_family = res["breakdowns"]["by_family"]
    assert set(by_family.keys()) == {"untrained_gan_encoder", "fft_spectral"}
    assert by_family["untrained_gan_encoder"]["n"] == 2
    assert by_family["fft_spectral"]["n"] == 3
    for entry in by_family.values():
        assert 0.0 <= entry["roc_auc"] <= 1.0
        assert 0.0 <= entry["ap"] <= 1.0

    by_source = res["breakdowns"]["by_cover_source"]
    assert set(by_source.keys()) == {"synthetic"}
    assert by_source["synthetic"]["n"] == 5
    assert by_source["synthetic"]["n_covers"] == 5

    by_bits = res["breakdowns"]["by_payload_bits"]
    assert set(by_bits.keys()) == {"32", "128"}
    assert by_bits["32"]["n"] == 2
    assert by_bits["128"]["n"] == 3
    for entry in by_bits.values():
        assert 0.0 <= entry["roc_auc"] <= 1.0

    rel = res["reliability_data"]
    assert len(rel["bin_edges"]) == 11
    assert rel["bin_edges"][0] == 0.0 and rel["bin_edges"][-1] == 1.0
    assert len(rel["mean_confidence"]) == 10
    assert len(rel["fraction_positive"]) == 10


def test_evaluate_cli_module_and_overrides(tmp_path: Path) -> None:
    ckpt_path, manifest_path = _build_synthetic_fixture_dataset(tmp_path)
    out_prefix = tmp_path / "results" / "custom_run_clean"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.evaluate",
            "--checkpoint",
            str(ckpt_path),
            "--manifest",
            str(manifest_path),
            "--split",
            "test",
            "--output",
            str(out_prefix),
            "--run-name",
            "custom_run",
            "--threshold",
            "0.75",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    line = proc.stdout.strip()
    assert line.startswith("ROC-AUC=") and " AP=" in line and " ACC=" in line

    res = json.loads(Path(f"{out_prefix}.json").read_text(encoding="utf-8"))
    assert res["run"] == "custom_run"
    assert res["threshold"] == 0.75
    assert res["threshold_source"] == "cli --threshold"


def test_evaluate_manifest_extra_sidecar(tmp_path: Path) -> None:
    """Verify 6-column manifest + manifest_extra.csv sidecar populates payload_bits and strength."""
    families = ["steganogan"]
    ckpt_path = _create_synthetic_checkpoint(tmp_path / "ckpt" / "best.pt", families)

    cover_path = tmp_path / "imgs" / "c0.png"
    stego_path = tmp_path / "imgs" / "s0.png"
    c_sha = _create_synthetic_png(cover_path, seed=1)
    s_sha = _create_synthetic_png(stego_path, seed=2)

    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "label", "source_id", "split", "family", "sha256"])
        writer.writeheader()
        writer.writerow({"path": "imgs/c0.png", "label": 0, "source_id": "g0", "split": "val", "family": "", "sha256": c_sha})
        writer.writerow({"path": "imgs/s0.png", "label": 1, "source_id": "g0", "split": "val", "family": "steganogan", "sha256": s_sha})

    sidecar_path = tmp_path / "manifest_extra.csv"
    with sidecar_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "payload_bits", "strength", "cover_id", "condition"])
        writer.writeheader()
        writer.writerow({"path": "imgs/c0.png", "payload_bits": 0, "strength": 0.0, "cover_id": "c0", "condition": "jpeg90"})
        writer.writerow({"path": "imgs/s0.png", "payload_bits": 512, "strength": 0.5, "cover_id": "c0", "condition": "jpeg90"})

    out_prefix = tmp_path / "out" / "sidecar_eval"
    main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--manifest",
            str(manifest_path),
            "--split",
            "val",
            "--output",
            str(out_prefix),
            "--condition",
            "jpeg90",
        ]
    )

    preds = [json.loads(line) for line in Path(f"{out_prefix}.jsonl").read_text(encoding="utf-8").splitlines()]
    stego_pred = [p for p in preds if p["label"] == 1][0]
    assert stego_pred["payload_bits"] == 512
    assert stego_pred["strength"] == 0.5
    res = json.loads(Path(f"{out_prefix}.json").read_text(encoding="utf-8"))
    assert "512" in res["breakdowns"]["by_payload_bits"]


def test_evaluate_empty_split_exits_nonzero(tmp_path: Path) -> None:
    ckpt_path, manifest_path = _build_synthetic_fixture_dataset(tmp_path)
    out_prefix = tmp_path / "out" / "missing_split"
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--manifest",
                str(manifest_path),
                "--split",
                "holdout",
                "--output",
                str(out_prefix),
            ]
        )
    assert exc_info.value.code != 0


# ---------------------------------------------------------------------------
# Unit tests for metric formulas on synthetic score arrays
# ---------------------------------------------------------------------------


def test_metric_formulas_perfect_vs_inverted() -> None:
    labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    perfect_scores = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    inverted_scores = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    perf, perf_rel = compute_classification_metrics(labels, perfect_scores, threshold=0.5)
    assert perf["roc_auc"] == 1.0
    assert perf["average_precision"] == 1.0
    assert perf["fpr_at_95tpr"] == 0.0
    assert perf["accuracy"] == 1.0
    assert perf["ece"] == 0.0
    assert perf_rel["mean_confidence"][0] == 0.0
    assert perf_rel["fraction_positive"][0] == 0.0
    assert perf_rel["mean_confidence"][9] == 1.0
    assert perf_rel["fraction_positive"][9] == 1.0
    assert all(v is None for v in perf_rel["mean_confidence"][1:9])

    inv, _ = compute_classification_metrics(labels, inverted_scores, threshold=0.5)
    assert inv["roc_auc"] == 0.0
    assert inv["fpr_at_95tpr"] == 1.0
    assert inv["accuracy"] == 0.0
    assert inv["ece"] == 1.0


def test_metric_formulas_intermediate_ece_and_fpr95() -> None:
    # 20 positives, 20 negatives: 19 positives at [0.8..0.99], 1 positive at 0.3,
    # 2 negatives at 0.4 and 18 negatives at [0.0..0.2] -> TPR=0.95 achieved at 0.8 with 0 FP -> FPR=0.0
    labels = [1] * 20 + [0] * 20
    pos_scores = [0.8 + 0.01 * i for i in range(19)] + [0.3]
    neg_scores = [0.4, 0.4] + [0.01 * i for i in range(18)]
    assert compute_fpr_at_95tpr(labels, pos_scores + neg_scores) == 0.0

    # Calibration check: 2 samples in bin [0.2, 0.3) -> scores 0.2, 0.25 (mean=0.225), labels 0, 1 (acc=0.5)
    # 2 samples in bin [0.7, 0.8) -> scores 0.7, 0.75 (mean=0.725), labels 1, 1 (acc=1.0)
    ece, _ = compute_calibration([0, 1, 1, 1], [0.2, 0.25, 0.7, 0.75], n_bins=10)
    expected_ece = abs(0.5 - 0.225) * 0.5 + abs(1.0 - 0.725) * 0.5
    assert ece == pytest.approx(expected_ece)


def test_single_class_and_bootstrap_degenerate() -> None:
    single_metrics, _ = compute_classification_metrics([0, 0, 0], [0.1, 0.2, 0.3], threshold=0.5)
    assert single_metrics["roc_auc"] is None
    assert single_metrics["average_precision"] is None
    assert single_metrics["fpr_at_95tpr"] is None
    assert single_metrics["accuracy"] == 1.0

    single_preds = [
        {"source_id": "g0", "label": 0, "score": 0.1},
        {"source_id": "g1", "label": 0, "score": 0.2},
    ]
    ci = compute_bootstrap_ci(single_preds, n_resamples=100, seed=1234)
    assert ci["roc_auc_ci95"] is None
    assert ci["ap_ci95"] is None


# ---------------------------------------------------------------------------
# Family display name mapping tests
# ---------------------------------------------------------------------------


def test_family_display_mapping_legacy_to_current() -> None:
    """Legacy family names from pre-2026-12-03 artifacts map to new display names."""
    assert _display_family("steganogan") == "untrained_gan_encoder"
    assert _display_family("diffusion-stego") == "fft_spectral"
    # New names are identity
    assert _display_family("untrained_gan_encoder") == "untrained_gan_encoder"
    assert _display_family("fft_spectral") == "fft_spectral"
    # Unknown family falls back to itself
    assert _display_family("unknown_family") == "unknown_family"


def test_family_display_mapping_used_in_breakdowns(tmp_path: Path) -> None:
    """compute_breakdowns uses display names as keys, not legacy keys."""
    # Reuse the synthetic fixture builder
    families = ["steganogan", "diffusion-stego"]
    ckpt_path = tmp_path / "runs" / "synth_dual" / "best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    import torch
    from genie.model import Detector
    torch.manual_seed(1234)
    model = Detector(branch="dual", families=families)
    config = {
        "size": 128,
        "max_video_frames": 16,
        "max_audio_seconds": 30,
        "sample_rate": 16000,
        "batch_size": 8,
        "epochs": 1,
        "learning_rate": 0.001,
        "seed": 1234,
        "threshold": 0.5,
        "branch": "dual",
        "dataset_version": "synthetic-unit-test-v0.3",
    }
    torch.save(
        {
            "format": "genie-v2",
            "weights": model.state_dict(),
            "config": config,
            "families": families,
            "supported_modalities": ["image"],
            "dataset_manifest_sha256": "0" * 64,
            "epoch": 1,
            "torch_version": str(torch.__version__),
        },
        ckpt_path,
    )

    # Build minimal synthetic predictions directly (no need to run full evaluate)
    from tools.evaluate import compute_breakdowns
    preds = [
        {"label": 0, "family": "", "payload_bits": 0, "score": 0.1, "source_id": "s0", "cover_source": "syn"},
        {"label": 1, "family": "steganogan", "payload_bits": 128, "score": 0.9, "source_id": "s1", "cover_source": "syn"},
        {"label": 1, "family": "diffusion-stego", "payload_bits": 32, "score": 0.8, "source_id": "s2", "cover_source": "syn"},
        {"label": 1, "family": "diffusion-stego", "payload_bits": 128, "score": 0.85, "source_id": "s3", "cover_source": "syn"},
    ]
    breakdowns = compute_breakdowns(preds)
    assert set(breakdowns["by_family"].keys()) == {"untrained_gan_encoder", "fft_spectral"}
    assert "steganogan" not in breakdowns["by_family"]
    assert "diffusion-stego" not in breakdowns["by_family"]
