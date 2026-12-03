"""
GENIE-Forensics v0.3.0 — External Dataset Preparation Tool

Prepares external evaluation datasets (BOSSBase unseen covers with generated
GAN + diffusion stego pairs, and ALASKA2 transfer-only JPEG cover/stego pairs).
Never invents synthetic substitutes if external source data is missing.

Usage:
    py -m tools.prepare_external --source BOSSBase|ALASKA2 --data-dir <PATH> --output-dir data/external --config configs/research.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (str(_SRC_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from genie.common import digest  # noqa: E402
from genie.stego_generator import generate_stego_pair  # noqa: E402

MANIFEST_COLUMNS = [
    "path",
    "label",
    "source_id",
    "split",
    "family",
    "sha256",
    "payload_bits",
    "strength",
    "cover_id",
]

EXTRA_COLUMNS = [
    "path",
    "payload_bits",
    "strength",
    "cover_id",
    "condition",
]

BOSSBASE_EXTENSIONS = {".pgm", ".png"}
ALASKA2_EXTENSIONS = {".jpg", ".jpeg"}


def _normalize_source(value: str) -> str:
    lowered = value.strip().lower()
    if lowered == "bossbase":
        return "BOSSBase"
    if lowered == "alaska2":
        return "ALASKA2"
    raise argparse.ArgumentTypeError(
        f"Invalid --source {value!r}; expected BOSSBase or ALASKA2"
    )


def _blocked(source: str, data_dir: Path, detail: str = "") -> None:
    msg = f"BLOCKED: {source} data not found at {data_dir}."
    if detail:
        msg = f"{msg} {detail}"
    print(msg)
    sys.exit(1)


def _load_config(config_path: Path) -> dict:
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def _center_crop_rgb(img: Image.Image, size: int) -> Image.Image:
    width, height = img.size
    if min(width, height) < size:
        raise ValueError(
            f"Image dimensions {width}x{height} smaller than configured {size}x{size}"
        )
    if img.mode in ("I", "I;16", "I;16B", "I;16L", "I;16N"):
        arr = np.array(img, dtype=np.float32)
        if arr.max() > 255.0:
            arr = arr / 256.0
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    rgb = img.convert("RGB")
    left = (width - size) // 2
    top = (height - size) // 2
    return rgb.crop((left, top, left + size, top + size))


def _unique_stem(stem: str, used_stems: set[str]) -> str:
    if stem not in used_stems:
        used_stems.add(stem)
        return stem
    idx = 1
    while True:
        candidate = f"{stem}_{idx}"
        if candidate not in used_stems:
            used_stems.add(candidate)
            return candidate
        idx += 1


def _collect_valid_images(
    files: list[Path], size: int
) -> list[Path]:
    valid: list[Path] = []
    for path in files:
        try:
            with Image.open(path) as img:
                width, height = img.size
                if min(width, height) < size:
                    continue
                img.load()
            valid.append(path)
        except (OSError, UnidentifiedImageError, ValueError):
            continue
    return valid


def _write_manifests(
    target_dir: Path,
    manifest_rows: list[dict],
    extra_rows: list[dict],
) -> tuple[Path, Path]:
    manifest_path = target_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    extra_path = target_dir / "manifest_extra.csv"
    with extra_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EXTRA_COLUMNS)
        writer.writeheader()
        writer.writerows(extra_rows)

    return manifest_path, extra_path


def prepare_bossbase(
    data_dir: Path,
    output_dir: Path,
    size: int,
    seed: int = 1234,
    split: str = "test",
    limit: int | None = None,
) -> dict:
    """Prepare BOSSBase covers (PNG center-crops) plus GAN and diffusion stego pairs."""
    candidates = sorted(
        (
            p
            for p in data_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in BOSSBASE_EXTENSIONS
        ),
        key=lambda p: p.as_posix(),
    )
    valid_files = _collect_valid_images(candidates, size=size)
    if not valid_files:
        _blocked(
            "BOSSBase",
            data_dir,
            f"No valid .pgm/.png images (>= {size}x{size}) found.",
        )

    if limit is not None:
        valid_files = valid_files[:limit]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    target_dir = output_dir.resolve() / "bossbase"
    covers_dir = target_dir / "covers"
    gan_dir = target_dir / "stego" / "gan"
    diff_dir = target_dir / "stego" / "diffusion"
    for directory in (covers_dir, gan_dir, diff_dir):
        directory.mkdir(parents=True, exist_ok=True)

    used_stems: set[str] = set()
    manifest_rows: list[dict] = []
    extra_rows: list[dict] = []

    for idx, src_path in enumerate(valid_files):
        stem = _unique_stem(src_path.stem, used_stems)
        cover_id = stem
        source_id = f"bossbase_{stem}"

        with Image.open(src_path) as raw_img:
            cropped = _center_crop_rgb(raw_img, size)

        cover_out = (covers_dir / f"{stem}_cover.png").resolve()
        cropped.save(cover_out, format="PNG")
        cover_sha = digest(cover_out)

        manifest_rows.append(
            {
                "path": str(cover_out),
                "label": 0,
                "source_id": source_id,
                "split": split,
                "family": "",
                "sha256": cover_sha,
                "payload_bits": 0,
                "strength": 0.0,
                "cover_id": cover_id,
            }
        )
        extra_rows.append(
            {
                "path": str(cover_out),
                "payload_bits": 0,
                "strength": 0.0,
                "cover_id": cover_id,
                "condition": "bossbase",
            }
        )

        gan_info = generate_stego_pair(
            output_dir=gan_dir,
            technique="gan",
            message=f"GENIE-BOSSBASE-{stem}-GAN",
            cover_path=cover_out,
            size=size,
            strength=1.0,
            seed_val=seed + idx * 2,
        )
        gan_stego = Path(gan_info["files"]["stego"]).resolve()
        manifest_rows.append(
            {
                "path": str(gan_stego),
                "label": 1,
                "source_id": source_id,
                "split": split,
                "family": "steganogan",
                "sha256": digest(gan_stego),
                "payload_bits": 128,
                "strength": 1.0,
                "cover_id": cover_id,
            }
        )
        extra_rows.append(
            {
                "path": str(gan_stego),
                "payload_bits": 128,
                "strength": 1.0,
                "cover_id": cover_id,
                "condition": "bossbase",
            }
        )

        diff_info = generate_stego_pair(
            output_dir=diff_dir,
            technique="diffusion",
            message=f"GENIE-BOSSBASE-{stem}-DIFF",
            cover_path=cover_out,
            size=size,
            strength=1.0,
            seed_val=seed + idx * 2 + 1,
        )
        diff_stego = Path(diff_info["files"]["stego"]).resolve()
        manifest_rows.append(
            {
                "path": str(diff_stego),
                "label": 1,
                "source_id": source_id,
                "split": split,
                "family": "diffusion-stego",
                "sha256": digest(diff_stego),
                "payload_bits": 128,
                "strength": 1.0,
                "cover_id": cover_id,
            }
        )
        extra_rows.append(
            {
                "path": str(diff_stego),
                "payload_bits": 128,
                "strength": 1.0,
                "cover_id": cover_id,
                "condition": "bossbase",
            }
        )

    manifest_path, extra_path = _write_manifests(target_dir, manifest_rows, extra_rows)
    return {
        "source": "BOSSBase",
        "condition": "bossbase",
        "total": len(manifest_rows),
        "covers": len(valid_files),
        "stego": len(manifest_rows) - len(valid_files),
        "manifest": str(manifest_path),
        "manifest_extra": str(extra_path),
    }


def _find_subdir(parent: Path, name: str) -> Path | None:
    target = name.lower()
    for entry in sorted(parent.iterdir()):
        if entry.is_dir() and entry.name.lower() == target:
            return entry
    return None


def prepare_alaska2(
    data_dir: Path,
    output_dir: Path,
    size: int,
    seed: int = 1234,
    split: str = "test",
    limit: int | None = None,
) -> dict:
    """Prepare transfer-only ALASKA2 cover and stego JPEGs as center-cropped PNGs."""
    cover_subdir = _find_subdir(data_dir, "cover")
    stego_subdir = _find_subdir(data_dir, "stego")
    if cover_subdir is None or stego_subdir is None:
        _blocked(
            "ALASKA2",
            data_dir,
            "Expected 'cover' and 'stego' subdirectories.",
        )

    cover_candidates = sorted(
        (
            p
            for p in cover_subdir.rglob("*")
            if p.is_file() and p.suffix.lower() in ALASKA2_EXTENSIONS
        ),
        key=lambda p: p.as_posix(),
    )
    stego_candidates = sorted(
        (
            p
            for p in stego_subdir.rglob("*")
            if p.is_file() and p.suffix.lower() in ALASKA2_EXTENSIONS
        ),
        key=lambda p: p.as_posix(),
    )

    valid_covers = _collect_valid_images(cover_candidates, size=size)
    valid_stegos = _collect_valid_images(stego_candidates, size=size)
    if not valid_covers or not valid_stegos:
        _blocked(
            "ALASKA2",
            data_dir,
            f"No valid .jpg/.jpeg images (>= {size}x{size}) found in both 'cover' and 'stego' subdirs.",
        )

    if limit is not None:
        valid_covers = valid_covers[:limit]
        valid_stegos = valid_stegos[:limit]

    random.seed(seed)
    np.random.seed(seed)

    target_dir = output_dir.resolve() / "alaska2"
    cover_out_dir = target_dir / "cover"
    stego_out_dir = target_dir / "stego"
    for directory in (cover_out_dir, stego_out_dir):
        directory.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict] = []
    extra_rows: list[dict] = []
    used_cover_stems: set[str] = set()
    cover_source_by_stem: dict[str, str] = {}

    for src_path in valid_covers:
        raw_stem = src_path.stem
        out_stem = _unique_stem(raw_stem, used_cover_stems)
        source_id = f"alaska2_{out_stem}"
        cover_source_by_stem.setdefault(raw_stem, source_id)

        with Image.open(src_path) as raw_img:
            cropped = _center_crop_rgb(raw_img, size)

        cover_out = (cover_out_dir / f"{out_stem}.png").resolve()
        cropped.save(cover_out, format="PNG")
        manifest_rows.append(
            {
                "path": str(cover_out),
                "label": 0,
                "source_id": source_id,
                "split": split,
                "family": "",
                "sha256": digest(cover_out),
                "payload_bits": 0,
                "strength": 0.0,
                "cover_id": out_stem,
            }
        )
        extra_rows.append(
            {
                "path": str(cover_out),
                "payload_bits": 0,
                "strength": 0.0,
                "cover_id": out_stem,
                "condition": "alaska2",
            }
        )

    used_stego_stems: set[str] = set()
    for src_path in valid_stegos:
        raw_stem = src_path.stem
        out_stem = _unique_stem(raw_stem, used_stego_stems)
        rel_parts = src_path.relative_to(stego_subdir).parts
        family = rel_parts[0] if len(rel_parts) > 1 else "alaska2-stego"
        if raw_stem in cover_source_by_stem:
            source_id = cover_source_by_stem[raw_stem]
            cover_id = raw_stem
        else:
            source_id = f"alaska2_stego_{out_stem}"
            cover_id = out_stem

        with Image.open(src_path) as raw_img:
            cropped = _center_crop_rgb(raw_img, size)

        stego_out = (stego_out_dir / f"{out_stem}.png").resolve()
        cropped.save(stego_out, format="PNG")
        manifest_rows.append(
            {
                "path": str(stego_out),
                "label": 1,
                "source_id": source_id,
                "split": split,
                "family": family,
                "sha256": digest(stego_out),
                "payload_bits": 0,
                "strength": 0.0,
                "cover_id": cover_id,
            }
        )
        extra_rows.append(
            {
                "path": str(stego_out),
                "payload_bits": 0,
                "strength": 0.0,
                "cover_id": cover_id,
                "condition": "alaska2",
            }
        )

    manifest_path, extra_path = _write_manifests(target_dir, manifest_rows, extra_rows)
    return {
        "source": "ALASKA2",
        "condition": "alaska2",
        "total": len(manifest_rows),
        "covers": len(valid_covers),
        "stego": len(valid_stegos),
        "manifest": str(manifest_path),
        "manifest_extra": str(extra_path),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="tools.prepare_external",
        description="Prepare BOSSBase or ALASKA2 external evaluation manifests",
    )
    parser.add_argument(
        "--source",
        type=_normalize_source,
        required=True,
        help="External dataset source: BOSSBase or ALASKA2",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Path to local BOSSBase or ALASKA2 directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/external"),
        help="Output root directory (default: data/external)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/research.json"),
        help="JSON config containing crop size (default: configs/research.json)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed (default: 1234)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test", "holdout"],
        help="Assigned split label for prepared rows (default: test)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of source images",
    )

    args = parser.parse_args(argv)
    data_dir = args.data_dir
    if not data_dir.exists() or not data_dir.is_dir():
        _blocked(
            args.source,
            data_dir,
            f"Provide a valid {args.source} dataset directory via --data-dir.",
        )

    try:
        config = _load_config(args.config)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"ERROR: Failed to read config {args.config}: {exc}", file=sys.stderr)
        sys.exit(1)

    size = int(config.get("size", 128))
    if args.source == "BOSSBase":
        summary = prepare_bossbase(
            data_dir=data_dir.resolve(),
            output_dir=args.output_dir,
            size=size,
            seed=args.seed,
            split=args.split,
            limit=args.limit,
        )
    else:
        summary = prepare_alaska2(
            data_dir=data_dir.resolve(),
            output_dir=args.output_dir,
            size=size,
            seed=args.seed,
            split=args.split,
            limit=args.limit,
        )

    print(
        f"Prepared {summary['source']} ({summary['condition']}): "
        f"total={summary['total']} (covers={summary['covers']}, stego={summary['stego']}) "
        f"-> {summary['manifest']} | {summary['manifest_extra']}"
    )


if __name__ == "__main__":
    main()
