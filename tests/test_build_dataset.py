"""
Tests for tools/build_dataset.py

Uses real covers from data/covers/ with --limit 4 for speed.
All output is written to pytest's tmp_path for isolation.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pytest
from PIL import Image

# Ensure repo root on path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.build_dataset import build_dataset, MANIFEST_COLUMNS  # noqa: E402

COVERS_DIR = _REPO_ROOT / "data" / "covers"
LIMIT = 4
SEED = 1234
SIZE = 64  # small for speed; still real images


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Build once per test session into a shared tmp dir."""
    out = tmp_path_factory.mktemp("v0.3")
    rows = build_dataset(
        covers_dir=COVERS_DIR,
        output_dir=out,
        limit=LIMIT,
        seed=SEED,
        size=SIZE,
        crops_per_cover=1,
    )
    return rows, out


# ---------------------------------------------------------------------------
# Row count
# ---------------------------------------------------------------------------


def test_row_count(dataset):
    rows, _ = dataset
    # 4 covers + 4×2 GAN stego + 4×6 diffusion stego = 4 + 8 + 24 = 36
    assert len(rows) == 36, f"Expected 36 rows, got {len(rows)}"


def test_cover_count(dataset):
    rows, _ = dataset
    covers = [r for r in rows if r["label"] == 0]
    assert len(covers) == LIMIT


def test_gan_stego_count(dataset):
    rows, _ = dataset
    gan = [r for r in rows if r["label"] == 1 and r["family"] == "untrained_gan_encoder"]
    assert len(gan) == LIMIT * 2  # 2 strength levels per cover


def test_fft_spectral_stego_count(dataset):
    rows, _ = dataset
    diff = [r for r in rows if r["label"] == 1 and r["family"] == "fft_spectral"]
    assert len(diff) == LIMIT * 6  # 3 payload × 2 strength per cover


# ---------------------------------------------------------------------------
# Column presence
# ---------------------------------------------------------------------------


def test_manifest_columns(dataset):
    rows, out = dataset
    manifest_path = out / "manifest.csv"
    assert manifest_path.exists(), "manifest.csv not found"
    with manifest_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        actual_cols = set(reader.fieldnames or [])
    expected = set(MANIFEST_COLUMNS)
    assert expected.issubset(actual_cols), (
        f"Missing columns: {expected - actual_cols}"
    )


# ---------------------------------------------------------------------------
# Split integrity: no source_id spans multiple splits
# ---------------------------------------------------------------------------


def test_splits_disjoint(dataset):
    rows, _ = dataset
    sid_to_split: dict[str, str] = {}
    for r in rows:
        sid = r["source_id"]
        sp = r["split"]
        if sid in sid_to_split:
            assert sid_to_split[sid] == sp, (
                f"source_id '{sid}' appears in both '{sid_to_split[sid]}' and '{sp}'"
            )
        else:
            sid_to_split[sid] = sp


def test_splits_are_valid_names(dataset):
    rows, _ = dataset
    valid = {"train", "val", "test"}
    for r in rows:
        assert r["split"] in valid, f"Unexpected split '{r['split']}'"


# ---------------------------------------------------------------------------
# File existence
# ---------------------------------------------------------------------------


def test_all_files_exist(dataset):
    rows, _ = dataset
    missing = [r["path"] for r in rows if not Path(r["path"]).is_file()]
    assert not missing, f"Missing files: {missing[:5]}"


# ---------------------------------------------------------------------------
# SHA-256 integrity
# ---------------------------------------------------------------------------


def test_sha256_matches_files(dataset):
    rows, _ = dataset
    mismatches = []
    for r in rows:
        actual = _sha256_file(Path(r["path"]))
        if actual != r["sha256"]:
            mismatches.append(r["path"])
    assert not mismatches, f"SHA-256 mismatch for: {mismatches[:3]}"


# ---------------------------------------------------------------------------
# Cover-row field constraints
# ---------------------------------------------------------------------------


def test_cover_rows_payload_bits_zero(dataset):
    rows, _ = dataset
    for r in rows:
        if r["label"] == 0:
            assert int(r["payload_bits"]) == 0, (
                f"Cover row has payload_bits={r['payload_bits']}"
            )


def test_cover_rows_strength_zero(dataset):
    rows, _ = dataset
    for r in rows:
        if r["label"] == 0:
            assert float(r["strength"]) == 0.0, (
                f"Cover row has strength={r['strength']}"
            )


def test_cover_rows_label_zero(dataset):
    rows, _ = dataset
    covers = [r for r in rows if r["label"] == 0]
    assert all(int(r["label"]) == 0 for r in covers)


# ---------------------------------------------------------------------------
# GAN stego (untrained_gan_encoder) field constraints
# ---------------------------------------------------------------------------


def test_untrained_gan_encoder_payload_bits_128(dataset):
    rows, _ = dataset
    for r in rows:
        if r["label"] == 1 and r["family"] == "untrained_gan_encoder":
            assert int(r["payload_bits"]) == 128, (
                f"GAN row has payload_bits={r['payload_bits']}"
            )


def test_untrained_gan_encoder_strength_values(dataset):
    rows, _ = dataset
    valid_strengths = {0.5, 1.0}
    for r in rows:
        if r["label"] == 1 and r["family"] == "untrained_gan_encoder":
            s = float(r["strength"])
            assert s in valid_strengths, f"GAN row has unexpected strength={s}"


# ---------------------------------------------------------------------------
# FFT spectral stego (fft_spectral) field constraints
# ---------------------------------------------------------------------------


def test_fft_spectral_payload_bits_valid(dataset):
    rows, _ = dataset
    valid_bits = {32, 128, 512}
    for r in rows:
        if r["label"] == 1 and r["family"] == "fft_spectral":
            pb = int(r["payload_bits"])
            assert pb in valid_bits, f"FFT spectral row has payload_bits={pb}"


def test_fft_spectral_strength_values(dataset):
    rows, _ = dataset
    valid_strengths = {0.5, 1.0}
    for r in rows:
        if r["label"] == 1 and r["family"] == "fft_spectral":
            s = float(r["strength"])
            assert s in valid_strengths, f"FFT spectral row has unexpected strength={s}"


# ---------------------------------------------------------------------------
# cover_id linkage
# ---------------------------------------------------------------------------


def test_cover_id_non_empty(dataset):
    rows, _ = dataset
    for r in rows:
        assert r["cover_id"], f"Empty cover_id in row: {r['path']}"


def test_cover_source_populated(dataset):
    """Every row carries a cover_source matching the single supplied source directory."""
    rows, _ = dataset
    assert all(r["cover_source"] == COVERS_DIR.name for r in rows)


def test_cover_id_consistent(dataset):
    """Every row (cover + stego) for a given source_id shares the same cover_id."""
    rows, _ = dataset
    sid_to_cover_id: dict[str, str] = {}
    for r in rows:
        sid = r["source_id"]
        cid = r["cover_id"]
        if sid in sid_to_cover_id:
            assert sid_to_cover_id[sid] == cid, (
                f"source_id '{sid}' has conflicting cover_ids: "
                f"'{sid_to_cover_id[sid]}' vs '{cid}'"
            )
        else:
            sid_to_cover_id[sid] = cid


# ---------------------------------------------------------------------------
# Crop policy: K native-resolution crops per photo, no downscaling
# ---------------------------------------------------------------------------


def test_crops_per_cover_native_resolution(tmp_path: Path):
    """4 crops per photo at native resolution: distinct, unresampled, one source_id/split."""
    import numpy as np

    crop_size = 64
    rows = build_dataset(
        covers_dir=COVERS_DIR,
        output_dir=tmp_path / "crops",
        limit=2,
        seed=SEED,
        size=crop_size,
        crops_per_cover=4,
    )

    covers = [r for r in rows if r["label"] == 0]
    assert len(covers) == 8  # 2 photos x 4 crops
    assert len({r["cover_id"] for r in covers}) == 8
    assert len({r["sha256"] for r in covers}) == 8  # distinct crops, not duplicates

    for source_stem in {r["cover_id"].rsplit("_c", 1)[0] for r in covers}:
        group = [r for r in rows if r["cover_id"].startswith(f"{source_stem}_c")]
        assert len({r["source_id"] for r in group}) == 1
        assert len({r["split"] for r in group}) == 1

    # Every saved crop is an exact window of the source pixels (no resampling).
    sources = {p.stem: p for p in sorted(COVERS_DIR.glob("*.png"))[:2]}
    for row in covers:
        stem = row["cover_id"].rsplit("_c", 1)[0]
        with Image.open(sources[stem]) as src_img:
            src_arr = np.array(src_img.convert("RGB"))
        with Image.open(row["path"]) as crop_img:
            crop_arr = np.array(crop_img)
        assert crop_arr.shape == (crop_size, crop_size, 3)
        found = any(
            np.array_equal(
                crop_arr,
                src_arr[y : y + crop_size, x : x + crop_size, :],
            )
            for y in range(src_arr.shape[0] - crop_size + 1)
            for x in range(src_arr.shape[1] - crop_size + 1)
        )
        assert found, f"crop is not a native window: {row['path']}"


# ---------------------------------------------------------------------------
# Multiple cover sources
# ---------------------------------------------------------------------------


def test_multi_source_build(tmp_path: Path):
    """Two named cover sources are labelled, namespaced by source_id, and kept in one split each."""
    import shutil

    source_files = sorted(COVERS_DIR.glob("*.png"))[:4]
    dir_a = tmp_path / "div2k"
    dir_b = tmp_path / "coco"
    dir_a.mkdir()
    dir_b.mkdir()
    for path in source_files[:2]:
        shutil.copy(path, dir_a / path.name)
    for path in source_files[2:]:
        shutil.copy(path, dir_b / path.name)

    rows = build_dataset(
        covers=[("div2k", dir_a), ("coco", dir_b)],
        output_dir=tmp_path / "multi",
        limit=None,
        seed=SEED,
        size=SIZE,
        crops_per_cover=1,
    )

    assert {r["cover_source"] for r in rows} == {"div2k", "coco"}
    assert len({(r["cover_source"], r["cover_id"]) for r in rows if r["label"] == 0}) == 4
    for row in rows:
        assert row["source_id"].startswith(f"{row['cover_source']}:")
        assert row["cover_source"] in row["source_id"]

    # A cover and its stego always share split and cover_source.
    by_source_cover: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        by_source_cover.setdefault((row["cover_source"], row["cover_id"]), set()).add(
            row["split"]
        )
    assert all(len(splits) == 1 for splits in by_source_cover.values())


# ---------------------------------------------------------------------------
# Paths are absolute
# ---------------------------------------------------------------------------


def test_paths_are_absolute(dataset):
    rows, _ = dataset
    for r in rows:
        assert Path(r["path"]).is_absolute(), f"Non-absolute path: {r['path']}"


# ---------------------------------------------------------------------------
# Manifest CSV on disk matches in-memory rows
# ---------------------------------------------------------------------------


def test_manifest_csv_row_count(dataset):
    rows, out = dataset
    manifest_path = out / "manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == len(rows), (
        f"manifest.csv has {len(csv_rows)} rows but build returned {len(rows)}"
    )


def test_cross_split_identical_bytes_dropped(tmp_path: Path):
    """Identical pixels in two splits would leak test content, so the later copy is dropped."""
    from genie.data import manifest as load_manifest

    src = tmp_path / "flat_covers"
    src.mkdir()
    flat = Image.new("RGB", (128, 128), (117, 129, 141))
    for index in range(24):
        flat.save(src / f"flat_{index:02d}.png")

    rows = build_dataset(
        covers_dir=src,
        output_dir=tmp_path / "dedup",
        size=64,
        crops_per_cover=1,
        seed=7,
    )

    splits_by_sha: dict[str, set[str]] = {}
    for row in rows:
        splits_by_sha.setdefault(row["sha256"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in splits_by_sha.values())

    cover_ids = {r["cover_id"] for r in rows if r["label"] == 0}
    assert {r["cover_id"] for r in rows if r["label"] == 1} <= cover_ids
    assert len(cover_ids) < 24  # duplicates from other splits dropped, not moved between splits

    load_manifest(tmp_path / "dedup" / "manifest.csv")  # must not raise
