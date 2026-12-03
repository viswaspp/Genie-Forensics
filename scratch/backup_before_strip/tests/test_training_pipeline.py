import csv
import json
from pathlib import Path
import pytest
import torch
from PIL import Image

from genie.common import digest
from genie.training import metrics, validate_config, predict_units, train
from genie.model import Detector
from genie.data import MediaDataset, manifest


def test_metrics_edge_cases():
    # All negative labels
    res_neg = metrics([0, 0, 0], [0.1, 0.2, 0.3], 0.5)
    assert res_neg["accuracy"] == 1.0
    assert res_neg["roc_auc"] is None  # Single class returns None
    assert res_neg["false_positive_rate"] == 0.0

    # All positive labels
    res_pos = metrics([1, 1, 1], [0.6, 0.7, 0.8], 0.5)
    assert res_pos["accuracy"] == 1.0
    assert res_pos["roc_auc"] is None

    # Mixed with misclassifications
    res_mixed = metrics([0, 1, 0, 1], [0.8, 0.2, 0.1, 0.9], 0.5)
    # Predicted: [1, 0, 0, 1]
    # TP=1, FP=1, TN=1, FN=1
    assert res_mixed["accuracy"] == 0.5
    assert res_mixed["false_positive_rate"] == 0.5
    assert res_mixed["false_negative_rate"] == 0.5


def test_predict_units():
    model = Detector(branch="dual", families=["StegoGAN"])
    units = torch.rand(3, 3, 32, 32)
    logit, family = predict_units(model, units, device="cpu")
    assert logit.ndim == 0  # scalar mean logit
    assert family.shape == (1,)  # 1 family output


def test_mini_training_run(tmp_path):
    # Create mini dataset with train and val splits
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    rows = []
    
    # 2 train covers, 2 train stegos, 1 val cover, 1 val stego
    for split in ["train", "val"]:
        for label in [0, 1]:
            for i in range(2 if split == "train" else 1):
                fname = f"{split}_{label}_{i}.png"
                img_path = media_dir / fname
                offset = 10 if split == "train" else 80
                color = (label * 120 + offset, i * 40 + offset, (label + i) * 30 + offset)
                Image.new("RGB", (48, 48), color).save(img_path)
                rows.append({
                    "path": str(img_path),
                    "source_id": f"src_{split}_{label}_{i}",
                    "split": split,
                    "label": label,
                    "family": "FamA" if label == 1 else "",
                    "sha256": digest(img_path)
                })

    manifest_csv = tmp_path / "manifest.csv"
    with manifest_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    config = {
        "size": 32,
        "max_video_frames": 2,
        "max_audio_seconds": 2,
        "sample_rate": 16000,
        "batch_size": 2,
        "epochs": 1,
        "learning_rate": 0.001,
        "seed": 42,
        "threshold": 0.5,
        "branch": "spatial",
        "dataset_version": "mini-test-v1",
        "note": "Test config"
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))

    output_dir = tmp_path / "run"
    train(manifest_csv, config_path, output_dir, device="cpu")

    assert (output_dir / "best.pt").is_file()
    assert (output_dir / "checkpoint.json").is_file()
    assert (output_dir / "history.jsonl").is_file()
