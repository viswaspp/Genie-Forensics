import tempfile
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
import torch
from PIL import Image

from genie.media import modality, image_units, audio_units, decode
from genie.model import Detector, load_model
from genie.training import validate_config


def test_modality_resolution():
    assert modality("evidence.PNG") == "image"
    assert modality("evidence.webp") == "image"
    assert modality("recording.WAV") == "audio"
    assert modality("recording.ogg") == "audio"
    assert modality("clip.MP4") == "video"
    with pytest.raises(ValueError, match="Unsupported media extension"):
        modality("document.pdf")


def test_image_decoder_contract(tmp_path):
    config = {"size": 64}
    valid_img = tmp_path / "valid.png"
    Image.new("RGB", (128, 128), (100, 150, 200)).save(valid_img)

    units, regions = image_units(valid_img, config)
    assert units.shape == (1, 3, 64, 64)
    assert units.dtype == torch.float32
    assert len(regions) == 1
    assert regions[0]["region"] == "center_crop"
    assert regions[0]["original_width"] == 128
    assert regions[0]["original_height"] == 128

    small_img = tmp_path / "small.png"
    Image.new("RGB", (32, 32), (0, 0, 0)).save(small_img)
    with pytest.raises(ValueError, match="smaller than configured crop"):
        image_units(small_img, config)


def test_audio_decoder_contract(tmp_path):
    config = {
        "size": 64,
        "sample_rate": 16000,
        "max_audio_seconds": 5
    }
    sr = 16000
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    sine = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)

    valid_wav = tmp_path / "valid.wav"
    sf.write(valid_wav, sine, sr)

    units, regions = audio_units(valid_wav, config)
    assert units.ndim == 4
    assert units.shape[1:] == (3, 64, 64)
    assert units.dtype == torch.float32
    assert len(regions) == units.shape[0]
    assert regions[0]["representation"] == "log_STFT_magnitude"

    short_wav = tmp_path / "short.wav"
    sf.write(short_wav, np.zeros(200, dtype=np.float32), sr)
    with pytest.raises(ValueError, match="Audio too short or invalid"):
        audio_units(short_wav, config)


def test_model_contract_branches_and_families():
    model_spatial = Detector(branch="spatial", families=[])
    x = torch.rand(4, 3, 64, 64)
    out_spatial = model_spatial(x)
    assert out_spatial["logit"].shape == (4,)
    assert out_spatial["family"] is None
    assert out_spatial["spatial_features"].shape[0] == 4

    families = ["SteganoGAN", "HiDDeN", "Lsb"]
    model_dual = Detector(branch="dual", families=families)
    out_dual = model_dual(x)
    assert out_dual["logit"].shape == (4,)
    assert out_dual["family"].shape == (4, 3)
    assert out_dual["spatial_features"].shape[0] == 4

    with pytest.raises(ValueError, match="Unknown branch"):
        Detector(branch="unknown_branch")


def test_checkpoint_contract_validation(tmp_path):
    ckpt_path = tmp_path / "bad_format.pt"
    torch.save({"format": "legacy-v1", "weights": {}}, ckpt_path)

    with pytest.raises(ValueError, match="Unsupported checkpoint"):
        load_model(ckpt_path)


def test_config_contract_validation():
    valid = {
        "size": 128,
        "max_video_frames": 16,
        "max_audio_seconds": 30,
        "sample_rate": 16000,
        "batch_size": 4,
        "epochs": 10,
        "threshold": 0.5,
        "learning_rate": 0.001,
        "dataset_version": "v1.0"
    }
    validate_config(valid)

    invalid_size = valid.copy()
    invalid_size["size"] = 16
    with pytest.raises(ValueError, match="size must be between 32 and 512"):
        validate_config(invalid_size)

    placeholder_version = valid.copy()
    placeholder_version["dataset_version"] = "replace-with-your-version"
    with pytest.raises(ValueError, match="Set an actual dataset_version"):
        validate_config(placeholder_version)


def test_cli_evaluate_split_train(monkeypatch, capsys):
    import sys
    import genie.cli as cli_mod
    import genie.training as training_mod

    captured = {}

    def fake_evaluate(manifest, checkpoint, split, device):
        captured.update({"manifest": manifest, "checkpoint": checkpoint, "split": split, "device": device})
        return {"split": split, "accuracy": 1.0}

    monkeypatch.setattr(training_mod, "evaluate", fake_evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        ["genie", "evaluate", "--manifest", "m.csv", "--checkpoint", "c.pt", "--split", "train"],
    )
    cli_mod.main()
    out = capsys.readouterr().out
    assert '"split": "train"' in out
    assert captured["split"] == "train"


def test_src_genie_modules_have_docstrings():
    import ast
    src_dir = Path(__file__).resolve().parents[1] / "src" / "genie"
    py_files = sorted(src_dir.glob("*.py"))
    assert py_files, "Expected Python modules in src/genie"
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        doc = ast.get_docstring(tree)
        assert doc and doc.strip(), f"Missing module-level docstring in {py_file.name}"
