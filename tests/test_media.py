import tempfile
from pathlib import Path
import cv2
import numpy as np
import pytest
import soundfile as sf
import torch
from PIL import Image

from genie.media import modality, image_units, audio_units, video_units, decode


def test_image_modes(tmp_path):
    config = {"size": 32}
    
    gray_path = tmp_path / "gray.png"
    Image.new("L", (64, 64), 128).save(gray_path)
    units_gray, regions = image_units(gray_path, config)
    assert units_gray.shape == (1, 3, 32, 32)
    assert units_gray.dtype == torch.float32

    rgba_path = tmp_path / "rgba.png"
    Image.new("RGBA", (64, 64), (255, 0, 0, 128)).save(rgba_path)
    units_rgba, _ = image_units(rgba_path, config)
    assert units_rgba.shape == (1, 3, 32, 32)


def test_corrupted_image(tmp_path):
    config = {"size": 32}
    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"NOT_A_VALID_IMAGE_HEADER_DATA")
    with pytest.raises(Exception):
        image_units(corrupt_path, config)


def test_audio_duration_bounding(tmp_path):
    sr = 16000
    config = {
        "size": 32,
        "sample_rate": sr,
        "max_audio_seconds": 2
    }
    t = np.linspace(0, 5, 5 * sr, endpoint=False)
    waveform = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    
    audio_path = tmp_path / "long_audio.wav"
    sf.write(audio_path, waveform, sr)

    units, regions = audio_units(audio_path, config)
    for reg in regions:
        assert reg["end_seconds"] <= 2.1


def test_video_units_bounding(tmp_path):
    config = {
        "size": 32,
        "max_video_frames": 4
    }
    video_path = tmp_path / "synthetic.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(video_path), fourcc, 10.0, (64, 64))
    
    for i in range(20):
        frame = np.full((64, 64, 3), i * 10, dtype=np.uint8)
        out.write(frame)
    out.release()

    units, regions = video_units(video_path, config)
    assert units.shape[0] <= 4
    assert units.shape[1:] == (3, 32, 32)
    assert len(regions) == units.shape[0]
    assert regions[0]["region"] == "center_crop"


def test_decode_dispatcher(tmp_path):
    config = {"size": 32}
    img_path = tmp_path / "dispatch.png"
    Image.new("RGB", (48, 48), (50, 60, 70)).save(img_path)
    
    units, regions = decode(img_path, config)
    assert units.shape == (1, 3, 32, 32)


def test_webp_image_decoding(tmp_path):
    config = {"size": 32}
    webp_path = tmp_path / "sample.webp"
    Image.new("RGB", (64, 64), (10, 120, 220)).save(webp_path, format="WEBP")

    assert modality(webp_path) == "image"
    units, regions = decode(webp_path, config)
    assert units.shape == (1, 3, 32, 32)
    assert units.dtype == torch.float32
    assert len(regions) == 1


def test_ogg_audio_decoding(tmp_path):
    sr = 16000
    config = {
        "size": 32,
        "sample_rate": sr,
        "max_audio_seconds": 2
    }
    t = np.linspace(0, 1.0, sr, endpoint=False)
    waveform = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    ogg_path = tmp_path / "sample.ogg"
    sf.write(ogg_path, waveform, sr, format="OGG")

    assert modality(ogg_path) == "audio"
    units, regions = decode(ogg_path, config)
    assert units.ndim == 4
    assert units.shape[1:] == (3, 32, 32)
    assert units.dtype == torch.float32
    assert len(regions) == units.shape[0]
