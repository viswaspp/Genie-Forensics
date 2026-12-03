"""
Tests for tools/perturb.py and tools/prepare_external.py.

IMPORTANT: All images and manifests created in this file are SYNTHETIC UNIT-TEST
FIXTURES ONLY (stored inside pytest's tmp_path) for verifying perturbation
transforms, manifest contracts, and missing-data BLOCKED handling.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (str(_SRC_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from genie.data import manifest as load_manifest  # noqa: E402
from tools.perturb import EXTRA_COLUMNS, MANIFEST_COLUMNS, perturb_manifest  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture
def synthetic_manifest(tmp_path: Path) -> tuple[Path, list[dict], dict[Path, str]]:
    """SYNTHETIC UNIT-TEST FIXTURE: 4 synthetic 64x64 PNGs + 9-column manifest CSV."""
    src_dir = tmp_path / "synthetic_source"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)

    specs = [
        ("syn_01_cover.png", 0, "grp_1", "train", "", 0, 0.0, "syn_01"),
        ("syn_01_gan.png", 1, "grp_1", "train", "steganogan", 128, 1.0, "syn_01"),
        ("syn_02_cover.png", 0, "grp_2", "test", "", 0, 0.0, "syn_02"),
        ("syn_02_diff.png", 1, "grp_2", "test", "diffusion-stego", 512, 0.5, "syn_02"),
    ]

    rows: list[dict] = []
    original_hashes: dict[Path, str] = {}
    for fname, label, source_id, split, family, bits, strength, cover_id in specs:
        arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        img_path = (src_dir / fname).resolve()
        Image.fromarray(arr, mode="RGB").save(img_path, format="PNG")
        digest_hex = _sha256_file(img_path)
        original_hashes[img_path] = digest_hex
        rows.append(
            {
                "path": str(img_path),
                "label": label,
                "source_id": source_id,
                "split": split,
                "family": family,
                "sha256": digest_hex,
                "payload_bits": bits,
                "strength": strength,
                "cover_id": cover_id,
                "cover_source": "synthetic",
            }
        )

    manifest_path = src_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    return manifest_path, rows, original_hashes


def test_perturb_jpeg90_and_resize05(
    synthetic_manifest: tuple[Path, list[dict], dict[Path, str]],
    tmp_path: Path,
) -> None:
    """Verify jpeg90 and resize0.5 outputs, SHA-256 changes, unchanged originals, and sidecars."""
    manifest_path, orig_rows, orig_hashes = synthetic_manifest
    out_dir = tmp_path / "perturbed"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.perturb",
            "--source-manifest",
            str(manifest_path),
            "--conditions",
            "jpeg90,resize0.5",
            "--output-dir",
            str(out_dir),
            "--seed",
            "1234",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"perturb failed:\n{proc.stdout}\n{proc.stderr}"

    # Verify original synthetic files were never modified
    for orig_path, expected_sha in orig_hashes.items():
        assert _sha256_file(orig_path) == expected_sha

    for condition in ("jpeg90", "resize0.5"):
        cond_dir = out_dir / condition
        cond_manifest = cond_dir / "manifest.csv"
        cond_extra = cond_dir / "manifest_extra.csv"
        assert cond_manifest.is_file()
        assert cond_extra.is_file()

        # Confirm compatibility with src/genie/data.py manifest() loader
        loaded_rows = load_manifest(cond_manifest)
        assert len(loaded_rows) == len(orig_rows)

        with cond_manifest.open(newline="", encoding="utf-8") as stream:
            m_reader = csv.DictReader(stream)
            assert m_reader.fieldnames == MANIFEST_COLUMNS
            m_rows = list(m_reader)

        with cond_extra.open(newline="", encoding="utf-8") as stream:
            e_reader = csv.DictReader(stream)
            assert e_reader.fieldnames == EXTRA_COLUMNS
            e_rows = list(e_reader)

        assert len(m_rows) == len(orig_rows)
        assert len(e_rows) == len(orig_rows)

        for orig_row, m_row, e_row in zip(orig_rows, m_rows, e_rows):
            perturbed_path = Path(m_row["path"])
            assert perturbed_path.is_absolute()
            assert perturbed_path.is_file()
            assert perturbed_path.parent == cond_dir.resolve()
            assert perturbed_path.suffix == ".png"

            actual_sha = _sha256_file(perturbed_path)
            assert m_row["sha256"] == actual_sha
            assert actual_sha != orig_row["sha256"]

            with Image.open(perturbed_path) as perturbed_img:
                assert perturbed_img.size == (64, 64)
                assert perturbed_img.mode == "RGB"

            assert e_row["path"] == m_row["path"]
            assert int(e_row["payload_bits"]) == orig_row["payload_bits"]
            assert float(e_row["strength"]) == orig_row["strength"]
            assert e_row["cover_id"] == orig_row["cover_id"]
            assert e_row["condition"] == condition
            assert m_row["cover_source"] == orig_row["cover_source"]


def test_perturb_split_filter_and_duplicate_stems(tmp_path: Path) -> None:
    """Verify --split filtering and collision-safe naming on synthetic unit-test fixtures."""
    rng = np.random.default_rng(99)
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()

    path_a = (dir_a / "shared_stem.png").resolve()
    path_b = (dir_b / "shared_stem.png").resolve()
    path_train = (dir_a / "train_only.png").resolve()

    for p in (path_a, path_b, path_train):
        arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(p, format="PNG")

    manifest_path = tmp_path / "manifest.csv"
    rows = [
        {
            "path": str(path_a),
            "label": 0,
            "source_id": "g_test_1",
            "split": "test",
            "family": "",
            "sha256": _sha256_file(path_a),
            "payload_bits": 0,
            "strength": 0.0,
            "cover_id": "shared_a",
        },
        {
            "path": str(path_b),
            "label": 1,
            "source_id": "g_test_1",
            "split": "test",
            "family": "steganogan",
            "sha256": _sha256_file(path_b),
            "payload_bits": 128,
            "strength": 1.0,
            "cover_id": "shared_a",
        },
        {
            "path": str(path_train),
            "label": 0,
            "source_id": "g_train_1",
            "split": "train",
            "family": "",
            "sha256": _sha256_file(path_train),
            "payload_bits": 0,
            "strength": 0.0,
            "cover_id": "train_only",
        },
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    out_dir = tmp_path / "out"
    summaries = perturb_manifest(
        source_manifest=manifest_path,
        conditions=["jpeg75", "resize0.75"],
        output_dir=out_dir,
        seed=1234,
        split="test",
    )

    for cond in ("jpeg75", "resize0.75"):
        assert summaries[cond]["total"] == 2
        with (out_dir / cond / "manifest.csv").open(newline="", encoding="utf-8") as fh:
            out_rows = list(csv.DictReader(fh))
        assert len(out_rows) == 2
        out_paths = [r["path"] for r in out_rows]
        assert len(set(out_paths)) == 2
        assert all(Path(p).is_file() for p in out_paths)


def test_prepare_external_nonexistent_path_blocked() -> None:
    """Verify prepare_external exits 1 and prints BLOCKED: when --data-dir is missing."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.prepare_external",
            "--source",
            "BOSSBase",
            "--data-dir",
            "/nonexistent/path",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "BLOCKED:" in proc.stdout


def test_prepare_external_empty_dir_blocked(tmp_path: Path) -> None:
    """Verify prepare_external exits 1 and prints BLOCKED: when --data-dir has no valid images."""
    empty_dir = tmp_path / "empty_alaska2"
    empty_dir.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.prepare_external",
            "--source",
            "ALASKA2",
            "--data-dir",
            str(empty_dir),
            "--output-dir",
            str(tmp_path / "external_out"),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "BLOCKED:" in proc.stdout
    assert not (tmp_path / "external_out").exists()


def test_prepare_external_bossbase_and_alaska2_loaders(tmp_path: Path) -> None:
    """Verify BOSSBase and ALASKA2 loader pipelines using synthetic unit-test fixtures."""
    rng = np.random.default_rng(7)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"size": 64}), encoding="utf-8")

    # SYNTHETIC UNIT-TEST FIXTURE: 1 grayscale 96x96 PGM for BOSSBase loader check
    boss_in = tmp_path / "bossbase_src"
    boss_in.mkdir()
    gray_arr = rng.integers(0, 256, size=(96, 96), dtype=np.uint8)
    Image.fromarray(gray_arr, mode="L").save(boss_in / "0001.pgm")

    ext_out = tmp_path / "external_out"
    boss_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.prepare_external",
            "--source",
            "BOSSBase",
            "--data-dir",
            str(boss_in),
            "--output-dir",
            str(ext_out),
            "--config",
            str(cfg_path),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert boss_proc.returncode == 0, f"{boss_proc.stdout}\n{boss_proc.stderr}"
    boss_manifest = ext_out / "bossbase" / "manifest.csv"
    boss_extra = ext_out / "bossbase" / "manifest_extra.csv"
    assert len(load_manifest(boss_manifest)) == 3
    with boss_extra.open(newline="", encoding="utf-8") as fh:
        extra_rows = list(csv.DictReader(fh))
    assert [r["condition"] for r in extra_rows] == ["bossbase", "bossbase", "bossbase"]

    # SYNTHETIC UNIT-TEST FIXTURE: 1 cover + 1 stego 96x96 JPG for ALASKA2 loader check
    alaska_in = tmp_path / "alaska2_src"
    (alaska_in / "cover").mkdir(parents=True)
    (alaska_in / "stego").mkdir(parents=True)
    rgb_cover = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    rgb_stego = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    Image.fromarray(rgb_cover, mode="RGB").save(alaska_in / "cover" / "0001.jpg", quality=95)
    Image.fromarray(rgb_stego, mode="RGB").save(alaska_in / "stego" / "0001.jpg", quality=95)

    alaska_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.prepare_external",
            "--source",
            "ALASKA2",
            "--data-dir",
            str(alaska_in),
            "--output-dir",
            str(ext_out),
            "--config",
            str(cfg_path),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert alaska_proc.returncode == 0, f"{alaska_proc.stdout}\n{alaska_proc.stderr}"
    alaska_manifest = ext_out / "alaska2" / "manifest.csv"
    alaska_extra = ext_out / "alaska2" / "manifest_extra.csv"
    loaded_alaska = load_manifest(alaska_manifest)
    assert len(loaded_alaska) == 2
    assert {r["source_id"] for r in loaded_alaska} == {"alaska2_0001"}
    with alaska_extra.open(newline="", encoding="utf-8") as fh:
        alaska_extra_rows = list(csv.DictReader(fh))
    assert [r["condition"] for r in alaska_extra_rows] == ["alaska2", "alaska2"]
