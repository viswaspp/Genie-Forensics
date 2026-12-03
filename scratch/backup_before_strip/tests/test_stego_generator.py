from pathlib import Path
import pytest
import numpy as np
from PIL import Image

from genie.stego_generator import (
    generate_natural_cover,
    generate_stego_pair,
    build_stego_dataset,
    compute_psnr,
    compute_ssim_simple
)


def test_natural_cover_generation():
    img = generate_natural_cover(size=64, seed_val=42)
    assert img.size == (64, 64)
    assert img.mode == "RGB"
    arr = np.array(img)
    # Ensure not uniform blank
    assert arr.std() > 10.0


def test_gan_stego_generation(tmp_path):
    provenance = generate_stego_pair(
        output_dir=tmp_path,
        technique="gan",
        message="SECRET-PAYLOAD-1234",
        size=64,
        strength=1.0,
        seed_val=99
    )
    assert provenance["technique"] == "gan"
    assert provenance["family"] == "steganogan"
    assert provenance["psnr_db"] > 25.0
    assert provenance["ssim"] > 0.90
    assert Path(provenance["files"]["cover"]).is_file()
    assert Path(provenance["files"]["stego"]).is_file()
    assert Path(provenance["files"]["residual_amplified"]).is_file()


def test_diffusion_stego_generation(tmp_path):
    provenance = generate_stego_pair(
        output_dir=tmp_path,
        technique="diffusion",
        message="DIFFUSION-WATERMARK-XYZ",
        size=64,
        strength=1.0,
        seed_val=77
    )
    assert provenance["technique"] == "diffusion"
    assert provenance["family"] == "diffusion-stego"
    assert provenance["psnr_db"] > 25.0
    assert provenance["ssim"] > 0.90
    assert Path(provenance["files"]["cover"]).is_file()
    assert Path(provenance["files"]["stego"]).is_file()


def test_build_dataset_manifest(tmp_path):
    manifest_csv = build_stego_dataset(tmp_path, num_samples=4, size=32, seed_base=123)
    assert manifest_csv.is_file()
    content = manifest_csv.read_text()
    assert "path,label,source_id,split,family,sha256" in content
    # 4 samples * 2 (cover + stego) = 8 rows + 1 header = 9 lines
    lines = content.strip().splitlines()
    assert len(lines) == 9
