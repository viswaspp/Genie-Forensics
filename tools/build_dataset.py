"""
GENIE-Forensics v0.3.0 — Dataset Builder
Generates cover + GAN stego + diffusion stego images and writes manifest.csv.

Usage:
    py -m tools.build_dataset [options]

Options:
    --covers-dir DIR    Source directory of PNG covers (default: data/covers)
    --output-dir DIR    Output directory for dataset (default: data/v0.3)
    --limit N           Restrict to first N covers by sorted filename
    --seed INT          Random seed for split shuffling (default: 1234)
    --size INT          Image size in pixels (default: 128)
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

# Ensure repo root is on path so src.genie imports work when run as module
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.genie.common import digest  # noqa: E402
from src.genie.stego_generator import (  # noqa: E402
    GANStegoEncoder,
    embed_diffusion_stego,
    embed_fft_spectral,
    text_to_bits,
    compute_psnr,
    compute_ssim_simple,
)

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
    "cover_source",
    "psnr_db",
    "ssim",
]

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})

GAN_STRENGTHS = [0.5, 1.0]
DIFF_PAYLOAD_BITS = [32, 128, 512]
DIFF_STRENGTHS = [0.5, 1.0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """Convert RGB PIL image to [1, 3, H, W] float32 tensor in [0, 1]."""
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def _tensor_to_arr(t: torch.Tensor) -> np.ndarray:
    """Convert [1, 3, H, W] float32 tensor to uint8 HWC numpy array."""
    return (t.squeeze(0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)


def _init_gan_encoder(message_bits: int = 128) -> GANStegoEncoder:
    """Instantiate encoder with orthogonal init (matches generate_stego_pair)."""
    torch.manual_seed(1337)
    encoder = GANStegoEncoder(message_bits=message_bits)
    for p in encoder.parameters():
        if p.dim() > 1:
            nn.init.orthogonal_(p)
    return encoder


def _keep_unique(path: Path, sha: str, split: str, seen: dict[str, str]) -> bool:
    """Keep an image only if its bytes are not already used by another split.

    Identical pixels in two different splits let the model see test content during
    training, so the later copy (and its file) is dropped instead of being assigned
    a different split, which would break the per-photo split rule.
    """
    prior = seen.get(sha)
    if prior is None:
        seen[sha] = split
        return True
    if prior == split:
        return True
    path.unlink(missing_ok=True)
    return False


def _crop_positions(
    width: int,
    height: int,
    size: int,
    count: int,
    rng: random.Random,
) -> list[tuple[int, int]]:
    """Return up to ``count`` distinct native-resolution crop origins, never resampling."""
    if width < size or height < size:
        raise ValueError(
            f"Image {width}x{height} is smaller than crop size {size}x{size}; "
            "downscaling is not permitted by the crop policy"
        )
    max_x, max_y = width - size, height - size
    total = (max_x + 1) * (max_y + 1)
    if total <= count:
        return [(x, y) for y in range(max_y + 1) for x in range(max_x + 1)]
    positions: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(positions) < count:
        candidate = (rng.randrange(max_x + 1), rng.randrange(max_y + 1))
        if candidate in seen:
            continue
        seen.add(candidate)
        positions.append(candidate)
    return positions


def _split_groups(groups: list[str], seed: int | str) -> dict[str, str]:
    """
    Shuffle groups and assign 70% → train, 15% → val, 15% → test.
    Returns mapping source_id → split.
    """
    rng = random.Random(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    # test gets the remainder so rounding doesn't drop items
    n_test = n - n_train - n_val

    assignment: dict[str, str] = {}
    for i, gid in enumerate(shuffled):
        if i < n_train:
            assignment[gid] = "train"
        elif i < n_train + n_val:
            assignment[gid] = "val"
        else:
            assignment[gid] = "test"

    # Safety: shouldn't happen, but guard against edge cases
    _ = n_test
    return assignment


# ---------------------------------------------------------------------------
# Core builder
# ---------------------------------------------------------------------------


def build_dataset(
    covers_dir: Path | None = None,
    output_dir: Path = Path("data/v0.3"),
    limit: int | None = None,
    seed: int = 1234,
    size: int = 128,
    covers: list[tuple[str, Path]] | None = None,
    crops_per_cover: int = 4,
    limit_per_source: int | None = None,
) -> list[dict]:
    """Build the dataset from named cover sources and return all manifest rows."""

    # 1. Resolve named cover sources and their image files (PNGs sorted first).
    if covers is None:
        if covers_dir is None:
            raise ValueError("Provide covers_dir or covers")
        covers_dir = Path(covers_dir)
        covers = [(covers_dir.resolve().name, covers_dir)]

    sources: list[tuple[str, list[Path]]] = []
    total_files = 0
    for raw_name, raw_path in covers:
        source_name = raw_name.strip()
        if not source_name:
            raise ValueError("Cover source name must be non-empty")
        files = sorted(
            (
                p
                for p in Path(raw_path).iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            ),
            key=lambda p: (p.suffix.lower() != ".png", p.name),
        )
        if limit_per_source is not None:
            files = files[: max(0, limit_per_source)]
        if limit is not None:
            files = files[: max(0, limit - total_files)]
        if not files:
            continue
        sources.append((source_name, files))
        total_files += len(files)
    if not sources:
        raise FileNotFoundError("No cover image files found for the supplied sources")

    # 2. Assign 70/15/15 splits per cover source, keyed by source-qualified source_id.
    if crops_per_cover < 1:
        raise ValueError("crops_per_cover must be >= 1")

    resolved: list[tuple[str, Path, str, int, tuple[int, int]]] = []
    for source_name, files in sources:
        source_ids = [f"{source_name}:{p.stem}" for p in files]
        split_map = _split_groups(source_ids, f"{seed}:{source_name}")
        for cover_path in files:
            with Image.open(cover_path) as raw:
                width, height = raw.size
            rng = random.Random(f"{seed}:{source_name}:{cover_path.stem}")
            for crop_index, box in enumerate(
                _crop_positions(width, height, size, crops_per_cover, rng)
            ):
                resolved.append(
                    (
                        source_name,
                        cover_path,
                        split_map[f"{source_name}:{cover_path.stem}"],
                        crop_index,
                        box,
                    )
                )

    # 3. Create output directories
    covers_out = output_dir / "covers"
    gan_out = output_dir / "stego" / "gan"
    diff_out = output_dir / "stego" / "diffusion"
    for d in (covers_out, gan_out, diff_out):
        d.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    seen_content: dict[str, str] = {}
    dropped = 0

    for cover_source, cover_path, split, crop_index, box in resolved:
        stem = cover_path.stem  # e.g. "photo_0001_cover"
        cover_id = f"{stem}_c{crop_index}"
        source_id = f"{cover_source}:{stem}"
        source_covers_out = covers_out / cover_source
        source_gan_out = gan_out / cover_source
        source_diff_out = diff_out / cover_source
        for d in (source_covers_out, source_gan_out, source_diff_out):
            d.mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------------
        # (a) Load, resize, and save cover
        # ------------------------------------------------------------------
        # Native-resolution crop only: no resampling, so resize cannot leak the label.
        with Image.open(cover_path) as raw:
            img = raw.convert("RGB").crop(
                (box[0], box[1], box[0] + size, box[1] + size)
            )
        if img.size != (size, size):
            raise ValueError(f"Crop size mismatch for {cover_path}")

        cover_out_path = source_covers_out / f"{cover_id}_cover.png"
        img.save(cover_out_path)
        cover_sha = digest(cover_out_path)
        if not _keep_unique(cover_out_path, cover_sha, split, seen_content):
            dropped += 1
            continue

        # (b) Cover manifest row
        rows.append(
            {
                "path": str(cover_out_path.resolve()),
                "label": 0,
                "source_id": source_id,
                "split": split,
                "family": "",
                "sha256": cover_sha,
                "payload_bits": 0,
                "strength": 0.0,
                "cover_id": cover_id,
                "cover_source": cover_source,
                "psnr_db": 0.0,
                "ssim": 0.0,
            }
        )

        cover_arr = np.array(img)  # uint8 HWC
        cover_tensor = _pil_to_tensor(img)

        # ------------------------------------------------------------------
        # (c) GAN stego — 2 variants (strength ∈ {0.5, 1.0})
        # ------------------------------------------------------------------
        for strength_level in GAN_STRENGTHS:
            message = f"GENIE-v03-{cover_id}-gan"
            bits = text_to_bits(message, total_bits=128)

            encoder = _init_gan_encoder(message_bits=128)
            msg_tensor = torch.from_numpy(bits).unsqueeze(0)

            with torch.no_grad():
                stego_tensor, _ = encoder(
                    cover_tensor, msg_tensor, strength=0.5 * strength_level
                )

            stego_arr = _tensor_to_arr(stego_tensor)
            stego_img = Image.fromarray(stego_arr, mode="RGB")

            strength_tag = str(strength_level).replace(".", "")
            # Format tag as short label: 0.5 → "05", 1.0 → "10"
            # Use repr that matches spec: s{strength_level}
            gan_out_path = source_gan_out / f"{cover_id}_gan_s{strength_level}.png"
            stego_img.save(gan_out_path)
            gan_sha = digest(gan_out_path)
            
            # Compute PSNR/SSIM against cover
            psnr_val = compute_psnr(cover_arr, stego_arr)
            ssim_val = compute_ssim_simple(cover_arr, stego_arr)
            
            _ = strength_tag
            if not _keep_unique(gan_out_path, gan_sha, split, seen_content):
                dropped += 1
                continue

            rows.append(
                {
                    "path": str(gan_out_path.resolve()),
                    "label": 1,
                    "source_id": source_id,
                    "split": split,
                    "family": "untrained_gan_encoder",
                    "sha256": gan_sha,
                    "payload_bits": 128,
                    "strength": strength_level,
                    "cover_id": cover_id,
                    "cover_source": cover_source,
                    "psnr_db": round(psnr_val, 2),
                    "ssim": round(ssim_val, 4),
                }
            )

        # ------------------------------------------------------------------
        # (d) FFT spectral stego (fixed embedder) — 6 variants (3 payloads × 2 strengths)
        # ------------------------------------------------------------------
        for payload_bits in DIFF_PAYLOAD_BITS:
            for strength_level in DIFF_STRENGTHS:
                message = f"GENIE-v03-{cover_id}-diff-{payload_bits}"
                bits = text_to_bits(message, total_bits=payload_bits)

                stego_arr, _ = embed_fft_spectral(
                    cover_arr, bits, strength=0.15 * strength_level
                )
                stego_img = Image.fromarray(stego_arr, mode="RGB")

                diff_out_path = (
                    source_diff_out
                    / f"{cover_id}_fft_b{payload_bits}_s{strength_level}.png"
                )
                stego_img.save(diff_out_path)
                diff_sha = digest(diff_out_path)
                
                # Compute PSNR/SSIM against cover
                psnr_val = compute_psnr(cover_arr, stego_arr)
                ssim_val = compute_ssim_simple(cover_arr, stego_arr)
                
                if not _keep_unique(diff_out_path, diff_sha, split, seen_content):
                    dropped += 1
                    continue

                rows.append(
                    {
                        "path": str(diff_out_path.resolve()),
                        "label": 1,
                        "source_id": source_id,
                        "split": split,
                        "family": "fft_spectral",
                        "sha256": diff_sha,
                        "payload_bits": payload_bits,
                        "strength": strength_level,
                        "cover_id": cover_id,
                        "cover_source": cover_source,
                        "psnr_db": round(psnr_val, 2),
                        "ssim": round(ssim_val, 4),
                    }
                )

    # 4. Write manifest.csv
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    if dropped:
        print(f"Dropped {dropped} images whose bytes already existed in another split")
    return rows


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------


def _print_summary(rows: list[dict]) -> None:
    covers = [r for r in rows if r["label"] == 0]
    gan_stego = [r for r in rows if r["label"] == 1 and r["family"] == "steganogan"]
    diff_stego = [r for r in rows if r["label"] == 1 and r["family"] == "diffusion-stego"]

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in rows if r["split"] == "test"]

    cover_sources = sorted({str(r["cover_source"]) for r in rows})

    print(f"Dataset build complete")
    print(f"  Cover sources   : {cover_sources}")
    print(f"  Total rows      : {len(rows)}")
    print(f"  Covers          : {len(covers)}")
    print(f"  GAN stego       : {len(gan_stego)}")
    print(f"  Diffusion stego : {len(diff_stego)}")
    print(f"  Train rows      : {len(train_rows)}")
    print(f"  Val rows        : {len(val_rows)}")
    print(f"  Test rows       : {len(test_rows)}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="tools.build_dataset",
        description="Build GENIE-Forensics v0.3 cover + stego dataset",
    )
    parser.add_argument(
        "--covers-dir",
        action="append",
        metavar="[NAME=]PATH",
        default=None,
        help=(
            "Cover source directory; repeat once per source. Prefix a source name as "
            "NAME=PATH (default: covers=data/covers)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/v0.3"),
        help="Output directory for the generated dataset (default: data/v0.3)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Restrict to first N covers by sorted filename",
    )
    parser.add_argument(
        "--limit-per-source",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Restrict to first N covers per named source (default: no cap). "
            "Applied before --limit so a smoke build can span every source."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed for split shuffling (default: 1234)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=128,
        help="Image size in pixels — covers and stego are size×size (default: 128)",
    )
    parser.add_argument(
        "--crops-per-cover",
        type=int,
        default=4,
        help=(
            "Distinct native-resolution crops per source photo (default: 4). "
            "No downscaling is applied; photos smaller than --size are rejected."
        ),
    )

    args = parser.parse_args(argv)

    raw_specs = args.covers_dir if args.covers_dir else ["covers=data/covers"]
    specs: list[tuple[str, Path]] = []
    for raw_spec in raw_specs:
        if "=" in raw_spec:
            name, _, raw_path = raw_spec.partition("=")
        else:
            name, raw_path = "", raw_spec
        resolved_path = Path(raw_path).resolve()
        source_name = name.strip() or resolved_path.name
        if not resolved_path.is_dir():
            print(f"ERROR: cover source does not exist: {resolved_path}", file=sys.stderr)
            sys.exit(1)
        specs.append((source_name, resolved_path))

    output_dir = args.output_dir.resolve()

    print(f"Cover sources: {[name for name, _ in specs]}")
    print(f"Output dir   : {output_dir}")
    print(f"Limit        : {args.limit if args.limit is not None else 'all'}")
    print(f"Limit/source : {args.limit_per_source if args.limit_per_source is not None else 'all'}")
    print(f"Seed         : {args.seed}")
    print(f"Size         : {args.size}×{args.size}")
    print(f"Crops/cover  : {args.crops_per_cover}")
    print()

    rows = build_dataset(
        covers=specs,
        output_dir=output_dir,
        limit=args.limit,
        seed=args.seed,
        size=args.size,
        crops_per_cover=args.crops_per_cover,
        limit_per_source=args.limit_per_source,
    )

    _print_summary(rows)


if __name__ == "__main__":
    main()
