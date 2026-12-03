"""
Ablation tests for Detector branch configurations (`spatial` vs `dual`) and v0.3 configs.

SYNTHETIC UNIT-TEST FIXTURES ONLY: all tensors, weights, checkpoints, and mini-training
images created by this module are synthetic fixtures used solely to verify architecture
shapes, checkpoint roundtrips, branch wiring, and determinism.
"""

import csv
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from genie.common import digest
from genie.model import Detector, load_model
from genie.training import train, validate_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

SHARED_V03_CONFIG = {
    "size": 128,
    "max_video_frames": 16,
    "max_audio_seconds": 30,
    "sample_rate": 16000,
    "batch_size": 8,
    "epochs": 3,
    "learning_rate": 0.001,
    "seed": 1234,
    "threshold": 0.5,
}

EXPECTED_V03_CONFIGS = {
    "v0.3_spatial.json": {
        "branch": "spatial",
        "dataset_version": "v0.3-generative-stego-full",
        "note": "v0.3 spatial-only ablation baseline",
    },
    "v0.3_fusion.json": {
        "branch": "dual",
        "dataset_version": "v0.3-generative-stego-full",
        "note": "v0.3 dual-branch fusion baseline",
    },
    "v0.3_holdout_diffusion.json": {
        "branch": "dual",
        "dataset_version": "v0.3-generative-stego-gan-only",
        "note": "v0.3 fusion trained on GAN only (diffusion held out)",
    },
    "v0.3_holdout_gan.json": {
        "branch": "dual",
        "dataset_version": "v0.3-generative-stego-diffusion-only",
        "note": "v0.3 fusion trained on diffusion only (GAN held out)",
    },
}


def test_spatial_branch_architecture():
    """Verify spatial-only Detector omits frequency branch and uses a 96-dim head."""
    model = Detector(branch="spatial")
    assert model.branch == "spatial"
    assert model.frequency is None
    assert model.detection.weight.shape == (1, 96)
    assert model.attribution is None

    model_with_families = Detector(branch="spatial", families=["steganogan", "diffusion-stego"])
    assert model_with_families.frequency is None
    assert model_with_families.detection.weight.shape == (1, 96)
    assert model_with_families.attribution is not None
    assert model_with_families.attribution.weight.shape == (2, 96)


def test_dual_branch_architecture_and_default():
    """Verify dual-branch Detector and default Detector() use a 192-dim head."""
    dual = Detector(branch="dual")
    default = Detector()

    for model in (dual, default):
        assert model.branch == "dual"
        assert model.frequency is not None
        assert model.detection.weight.shape == (1, 192)
        assert model.attribution is None

    dual_with_families = Detector(branch="dual", families=["steganogan", "diffusion-stego"])
    assert dual_with_families.attribution is not None
    assert dual_with_families.attribution.weight.shape == (2, 192)


@pytest.mark.parametrize("branch", ["spatial", "dual"])
def test_forward_pass_synthetic_128_tensor(branch):
    """Forward pass on a synthetic (1, 3, 128, 128) tensor succeeds for both branches."""
    torch.manual_seed(1234)
    x = torch.rand(1, 3, 128, 128)  # synthetic unit-test input tensor
    model = Detector(branch=branch, families=["steganogan", "diffusion-stego"])

    out = model(x)
    assert out["logit"].shape == (1,)
    assert torch.isfinite(out["logit"]).all()
    assert out["family"].shape == (1, 2)
    assert torch.isfinite(out["family"]).all()
    assert out["spatial_features"].shape == (1, 96, 32, 32)


def test_spatial_checkpoint_roundtrip(tmp_path):
    """Save synthetic Detector(branch='spatial') genie-v2 checkpoint and reload cleanly."""
    torch.manual_seed(1234)
    model = Detector(branch="spatial").eval()
    ckpt_path = tmp_path / "spatial.pt"

    torch.save(
        {
            "format": "genie-v2",
            "config": {"branch": "spatial"},
            "families": [],
            "weights": model.state_dict(),
        },
        ckpt_path,
    )

    reloaded, state = load_model(ckpt_path, device="cpu")
    assert state["config"]["branch"] == "spatial"
    assert reloaded.branch == "spatial"
    assert reloaded.frequency is None
    assert reloaded.detection.weight.shape == (1, 96)

    x = torch.rand(1, 3, 128, 128)  # synthetic unit-test input tensor
    with torch.no_grad():
        assert torch.allclose(model(x)["logit"], reloaded(x)["logit"])


def test_default_detector_identical_to_dual_and_deterministic():
    """Default Detector() matches Detector(branch='dual') and is deterministic on seeded inputs."""
    torch.manual_seed(1234)
    default_model = Detector().eval()

    torch.manual_seed(1234)
    dual_model = Detector(branch="dual").eval()

    default_state = default_model.state_dict()
    dual_state = dual_model.state_dict()
    assert set(default_state.keys()) == set(dual_state.keys())
    for key in default_state:
        assert torch.equal(default_state[key], dual_state[key])

    torch.manual_seed(5678)
    x = torch.rand(1, 3, 128, 128)  # synthetic unit-test input tensor

    with torch.no_grad():
        out_default_1 = default_model(x)["logit"]
        out_default_2 = default_model(x)["logit"]
        out_dual = dual_model(x)["logit"]

    assert torch.equal(out_default_1, out_default_2)
    assert torch.equal(out_default_1, out_dual)


@pytest.mark.parametrize("filename,expected", list(EXPECTED_V03_CONFIGS.items()))
def test_v03_ablation_configs_valid(filename, expected):
    """Verify all four v0.3 config JSON files match frozen schema and pass validate_config()."""
    config_path = CONFIG_DIR / filename
    assert config_path.is_file(), f"Missing config file: {config_path}"

    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)

    for key, value in SHARED_V03_CONFIG.items():
        assert config[key] == value, f"{filename}: expected {key}={value}, got {config.get(key)}"
    for key, value in expected.items():
        assert config[key] == value, f"{filename}: expected {key}={value}, got {config.get(key)}"


def test_train_preserves_spatial_branch_in_checkpoint(tmp_path):
    """Verify train() with branch='spatial' on synthetic PNG fixtures writes a spatial checkpoint."""
    media_dir = tmp_path / "synthetic_media"
    media_dir.mkdir()
    rows = []

    for split_idx, split in enumerate(("train", "val")):
        for label in (0, 1):
            img_path = media_dir / f"synth_{split}_{label}.png"
            offset = split_idx * 40
            color = (30 + label * 100 + offset, 60 + offset, 90)
            Image.new("RGB", (48, 48), color).save(img_path)
            rows.append(
                {
                    "path": str(img_path),
                    "label": label,
                    "source_id": f"synth_src_{split}_{label}",
                    "split": split,
                    "family": "steganogan" if label == 1 else "",
                    "sha256": digest(img_path),
                }
            )

    manifest_csv = tmp_path / "manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    config = {
        **SHARED_V03_CONFIG,
        "size": 32,
        "batch_size": 2,
        "epochs": 1,
        "branch": "spatial",
        "dataset_version": "synthetic-ablation-unit-test",
        "note": "synthetic unit-test fixture for spatial train() verification",
    }
    config_path = tmp_path / "spatial_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    output_dir = tmp_path / "run_spatial"
    train(manifest_csv, config_path, output_dir, device="cpu")

    reloaded, state = load_model(output_dir / "best.pt", device="cpu")
    assert state["config"]["branch"] == "spatial"
    assert reloaded.frequency is None
    assert reloaded.detection.weight.shape == (1, 96)
