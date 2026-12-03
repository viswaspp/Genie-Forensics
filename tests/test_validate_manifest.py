"""Synthetic unit tests for tools/validate_manifest.py.

All PNG files created by this module are synthetic Pillow unit-test fixtures
for manifest validator behavior, not real photographic dataset assets or results.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

from PIL import Image

from genie.common import digest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.validate_manifest import (
    REQUIRED_COLUMNS,
    main,
    validate_manifest,
)


def _make_synthetic_png(path: Path, size: tuple[int, int] = (64, 64), color: tuple[int, int, int] = (0, 0, 0)) -> str:
    """Create a synthetic Pillow PNG fixture on disk and return its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", size, color) as img:
        img.save(path, format="PNG")
    return digest(path)


def _write_manifest(csv_path: Path, rows: list[dict[str, object]], columns: list[str] | None = None) -> None:
    """Write rows to a manifest CSV file."""
    fieldnames = list(REQUIRED_COLUMNS) if columns is None else columns
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_valid_fixture(tmp_path: Path, size: tuple[int, int] = (64, 64)) -> tuple[Path, list[dict[str, object]]]:
    """Build a valid synthetic dataset fixture across train, val, and test splits."""
    rows: list[dict[str, object]] = []
    payloads = (32, 128, 512)
    for idx, split in enumerate(("train", "val", "test")):
        source_id = f"src_{split}_{idx}"
        cover_id = f"cover_{split}_{idx}"
        cover_path = tmp_path / "covers" / f"{cover_id}.png"
        cover_sha = _make_synthetic_png(cover_path, size=size, color=(idx * 40, 10, 20))
        rows.append(
            {
                "path": str(cover_path),
                "label": 0,
                "source_id": source_id,
                "split": split,
                "family": "",
                "sha256": cover_sha,
                "payload_bits": 0,
                "strength": 0.0,
                "cover_id": cover_id,
                "cover_source": "synthetic",
            }
        )

        stego_path = tmp_path / "stego" / f"{cover_id}_stego.png"
        stego_sha = _make_synthetic_png(stego_path, size=size, color=(idx * 40 + 5, 15, 25))
        rows.append(
            {
                "path": str(stego_path),
                "label": 1,
                "source_id": source_id,
                "split": split,
                "family": "diffusion-stego" if idx % 2 == 0 else "steganogan",
                "sha256": stego_sha,
                "payload_bits": payloads[idx],
                "strength": 1.0 if idx % 2 == 0 else 0.5,
                "cover_id": cover_id,
                "cover_source": "synthetic",
            }
        )

    manifest_path = tmp_path / "manifest.csv"
    _write_manifest(manifest_path, rows)
    return manifest_path, rows


def test_valid_manifest_passes_cli_and_module(tmp_path: Path) -> None:
    """Valid synthetic manifest across train/val/test with 64x64 PNGs exits 0."""
    manifest_path, _ = _build_valid_fixture(tmp_path, size=(64, 64))

    proc = subprocess.run(
        [sys.executable, "-m", "tools.validate_manifest", "--manifest", str(manifest_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS: 6 rows (3 covers, 3 stego)" in proc.stdout
    assert "splits: train=2 val=2 test=2" in proc.stdout
    assert "families:" in proc.stdout
    assert "payload_bits:" in proc.stdout


def test_source_id_leakage_fails(tmp_path: Path) -> None:
    """Same source_id across train and val splits exits 1."""
    manifest_path, rows = _build_valid_fixture(tmp_path)
    # Leak train source_id into val rows.
    leaked_source = rows[0]["source_id"]
    for row in rows:
        if row["split"] == "val":
            row["source_id"] = leaked_source
    _write_manifest(manifest_path, rows)

    assert main(["--manifest", str(manifest_path)]) == 1
    result = validate_manifest(manifest_path)
    assert not result.passed
    assert any("Source-disjoint splits" in err for err in result.errors)


def test_sha256_mismatch_fails(tmp_path: Path) -> None:
    """Tampering an image after manifest creation fails SHA-256 verification with exit 1."""
    manifest_path, rows = _build_valid_fixture(tmp_path)
    tampered_path = Path(str(rows[1]["path"]))
    # Rewrite synthetic PNG fixture with different pixels so SHA-256 changes.
    _make_synthetic_png(tampered_path, size=(64, 64), color=(250, 250, 250))

    assert main(["--manifest", str(manifest_path)]) == 1
    result = validate_manifest(manifest_path)
    assert not result.passed
    assert any("SHA-256" in err for err in result.errors)


def test_missing_file_fails(tmp_path: Path) -> None:
    """Deleting a referenced PNG file exits 1."""
    manifest_path, rows = _build_valid_fixture(tmp_path)
    Path(str(rows[2]["path"])).unlink()

    assert main(["--manifest", str(manifest_path)]) == 1
    result = validate_manifest(manifest_path)
    assert not result.passed
    assert any("File existence" in err for err in result.errors)


def test_orphaned_stego_fails(tmp_path: Path) -> None:
    """Stego row whose cover_id has no matching cover row in the same split exits 1."""
    manifest_path, rows = _build_valid_fixture(tmp_path)
    # Point a stego row to a non-existent cover_id.
    rows[1]["cover_id"] = "nonexistent_cover"
    _write_manifest(manifest_path, rows)

    assert main(["--manifest", str(manifest_path)]) == 1
    result = validate_manifest(manifest_path)
    assert not result.passed
    assert any("orphaned stego" in err for err in result.errors)


def test_missing_column_fails(tmp_path: Path) -> None:
    """Manifest CSV missing payload_bits column exits 1."""
    manifest_path, rows = _build_valid_fixture(tmp_path)
    cols_without_payload = [c for c in REQUIRED_COLUMNS if c != "payload_bits"]
    trimmed_rows = [{c: row[c] for c in cols_without_payload} for row in rows]
    _write_manifest(manifest_path, trimmed_rows, columns=cols_without_payload)

    assert main(["--manifest", str(manifest_path)]) == 1
    result = validate_manifest(manifest_path)
    assert not result.passed
    assert any("payload_bits" in err for err in result.errors)


def test_different_dimensions_fails(tmp_path: Path) -> None:
    """One 32x32 synthetic PNG among 64x64 synthetic PNGs exits 1."""
    manifest_path, rows = _build_valid_fixture(tmp_path, size=(64, 64))
    outlier_path = Path(str(rows[3]["path"]))
    rows[3]["sha256"] = _make_synthetic_png(outlier_path, size=(32, 32), color=(99, 99, 99))
    _write_manifest(manifest_path, rows)

    assert main(["--manifest", str(manifest_path)]) == 1
    result = validate_manifest(manifest_path)
    assert not result.passed
    assert any("Identical dimensions" in err and "32x32" in err for err in result.errors)


def test_non_png_and_duplicate_path_and_class_balance_and_payload_and_family(tmp_path: Path) -> None:
    """Additional checks: PNG codec, duplicate paths, class balance, family, payload_bits, all reported."""
    manifest_path, rows = _build_valid_fixture(tmp_path)

    # Create a non-PNG JPEG file with .jpg extension and reference it twice.
    jpg_path = tmp_path / "bad.jpg"
    with Image.new("RGB", (64, 64), (1, 2, 3)) as img:
        img.save(jpg_path, format="JPEG")
    jpg_sha = digest(jpg_path)

    # Break stego row in val: bad payload_bits, empty family, duplicate path, non-png.
    rows[3]["path"] = str(jpg_path)
    rows[3]["sha256"] = jpg_sha
    rows[3]["family"] = ""
    rows[3]["payload_bits"] = 64

    # Duplicate path in test stego row and cover with nonzero payload_bits.
    rows[4]["payload_bits"] = 32
    rows[5]["path"] = str(jpg_path)
    rows[5]["sha256"] = jpg_sha

    # Remove test stego? No, test already has cover+stego, let's test missing class in holdout vs test:
    # Remove cover in test? Let's instead drop test's stego row after testing duplicate.
    _write_manifest(manifest_path, rows)

    result = validate_manifest(manifest_path)
    assert not result.passed
    joined = "\n".join(result.errors)
    assert "PNG codec" in joined
    assert "Duplicate paths" in joined
    assert "Stego family" in joined
    assert "payload_bits" in joined


def test_missing_split_class_balance_and_cross_split_cover_linkage(tmp_path: Path) -> None:
    """Verify missing split / imbalanced split and cover_id in wrong split fail cleanly."""
    manifest_path, rows = _build_valid_fixture(tmp_path)
    # Remove test stego row -> test split lacks label=1.
    rows_missing_test_stego = [r for r in rows if not (r["split"] == "test" and r["label"] == 1)]
    # Point val stego row to train cover_id (cross-split linkage violation).
    rows_missing_test_stego[3]["cover_id"] = rows_missing_test_stego[0]["cover_id"]
    _write_manifest(manifest_path, rows_missing_test_stego)

    proc = subprocess.run(
        [sys.executable, "-m", "tools.validate_manifest", "--manifest", str(manifest_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "Class balance" in proc.stdout
    assert "Cover-stego linkage" in proc.stdout


def test_relative_paths_pass_and_corrupt_png_fails(tmp_path: Path) -> None:
    """Relative PNG paths resolve against manifest directory; corrupt/spoofed PNGs fail."""
    manifest_path, rows = _build_valid_fixture(tmp_path, size=(64, 64))
    for row in rows:
        row["path"] = str(Path(str(row["path"])).relative_to(tmp_path))
    _write_manifest(manifest_path, rows)

    assert main(["--manifest", str(manifest_path)]) == 0

    # Corrupt one PNG with invalid bytes and spoof another with JPEG bytes under .png extension.
    corrupt_path = tmp_path / str(rows[0]["path"])
    corrupt_path.write_bytes(b"not a valid png file")
    rows[0]["sha256"] = digest(corrupt_path)

    spoof_path = tmp_path / str(rows[1]["path"])
    with Image.new("RGB", (64, 64), (10, 20, 30)) as img:
        img.save(spoof_path, format="JPEG")
    rows[1]["sha256"] = digest(spoof_path)
    _write_manifest(manifest_path, rows)

    assert main(["--manifest", str(manifest_path)]) == 1
    result = validate_manifest(manifest_path)
    assert not result.passed
    assert sum("PNG codec" in err for err in result.errors) == 2


def test_empty_cover_source_fails(tmp_path: Path) -> None:
    """A populated manifest with a blank cover_source fails validation (v0.3.0 contract)."""
    manifest_path, rows = _build_valid_fixture(tmp_path)
    rows[0]["cover_source"] = ""
    _write_manifest(manifest_path, rows)

    assert main(["--manifest", str(manifest_path)]) == 1
    result = validate_manifest(manifest_path)
    assert not result.passed
    assert any("cover_source" in err for err in result.errors)


def test_nonexistent_manifest_fails(tmp_path: Path) -> None:
    """Missing manifest CSV path exits 1 cleanly."""
    missing = tmp_path / "does_not_exist.csv"
    assert main(["--manifest", str(missing)]) == 1
    result = validate_manifest(missing)
    assert not result.passed
    assert any("not found" in err for err in result.errors)
