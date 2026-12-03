#!/usr/bin/env python3
"""
Build subset dataset (~1000 covers, K=2) from data/v0.3 using fixed FFT spectral embedder.

Usage:
    py -m tools.build_subset --covers-dir data/v0.3 --output data/v0.3_subset --limit 1000 --crops-per-cover 2 --seed 1234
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

# Ensure repo root is on path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.genie.common import digest, now
from src.genie.stego_generator import (
    GANStegoEncoder,
    embed_fft_spectral,  # NEW fixed embedder
    text_to_bits,
    compute_psnr,
    compute_ssim_simple,
)

MANIFEST_COLUMNS = [
    "path", "label", "source_id", "split", "family", "sha256",
    "payload_bits", "strength", "cover_id", "cover_source",
    "psnr_db", "ssim",
]

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})

GAN_STRENGTHS = [0.5, 1.0]
FFT_PAYLOAD_BITS = [32, 128]  # 512-bit excluded for subset_d (lower PSNR, per-bit dilution)
FFT_STRENGTHS = [0.5, 1.0, 2.0, 2.2, 3.0, 5.0]  # Calibrated: 0.5≈45 dB, 1.0≈42 dB, 2.0≈39 dB, 2.2≈37 dB, 3.0≈35 dB, 5.0≈33 dB PSNR (energy-normalized)


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def _tensor_to_arr(t: torch.Tensor) -> np.ndarray:
    return (t.squeeze(0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)


def _init_gan_encoder(message_bits: int = 128) -> GANStegoEncoder:
    torch.manual_seed(1337)
    encoder = GANStegoEncoder(message_bits=message_bits)
    for p in encoder.parameters():
        if p.dim() > 1:
            nn.init.orthogonal_(p)
    return encoder


def _split_groups(groups: list[str], seed: int | str) -> dict[str, str]:
    rng = random.Random(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    n_test = n - n_train - n_val
    assignment = {}
    for i, gid in enumerate(shuffled):
        if i < n_train:
            assignment[gid] = "train"
        elif i < n_train + n_val:
            assignment[gid] = "val"
        else:
            assignment[gid] = "test"
    return assignment


def _crop_positions(width: int, height: int, size: int, count: int, rng: random.Random) -> list[tuple[int, int]]:
    if width < size or height < size:
        raise ValueError(f"Image {width}x{height} < crop {size}x{size}")
    max_x, max_y = width - size, height - size
    total = (max_x + 1) * (max_y + 1)
    if total <= count:
        return [(x, y) for y in range(max_y + 1) for x in range(max_x + 1)]
    positions = []
    seen = set()
    while len(positions) < count:
        candidate = (rng.randrange(max_x + 1), rng.randrange(max_y + 1))
        if candidate in seen:
            continue
        seen.add(candidate)
        positions.append(candidate)
    return positions


def build_subset(
    covers_dir: Path,
    output_dir: Path,
    limit: int = 1000,
    seed: int = 1234,
    size: int = 128,
    crops_per_cover: int = 2,
) -> list[dict]:
    """Build subset from existing v0.3 covers directory."""
    covers_dir = Path(covers_dir).resolve()
    output_dir = Path(output_dir).resolve()
    
    # Find cover sources in v0.3 structure
    covers_dir = Path(covers_dir)
    # Check if there's a "covers" subdirectory (v0.3 structure)
    covers_subdir = covers_dir / "covers"
    if covers_subdir.is_dir():
        source_dirs = [d for d in covers_subdir.iterdir() if d.is_dir()]
    else:
        source_dirs = [d for d in covers_dir.iterdir() if d.is_dir() and d.name != "stego"]
    
    if not source_dirs:
        raise ValueError(f"No cover source directories found in {covers_dir}")
    
    print(f"Found cover sources: {[d.name for d in source_dirs]}")
    
    # Collect cover files from all sources
    sources = []
    for src_dir in source_dirs:
        files = sorted(
            (p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda p: (p.suffix.lower() != ".png", p.name),
        )
        if files:
            sources.append((src_dir.name, files))
    
    # Apply limit across all sources proportionally
    total_available = sum(len(files) for _, files in sources)
    if limit is not None and limit < total_available:
        # Distribute limit proportionally across sources
        per_source = max(1, limit // len(sources))
        for i, (name, files) in enumerate(sources):
            sources[i] = (name, files[:per_source])
        # If still over limit, trim from last source
        total = sum(len(files) for _, files in sources)
        if total > limit:
            overage = total - limit
            sources[-1] = (sources[-1][0], sources[-1][1][:-overage])
    
    total_files = sum(len(files) for _, files in sources)
    print(f"Total covers to process: {total_files} (from {len(sources)} sources)")
    
    # Assign splits per cover - group by base photo stem to ensure all crops of same photo get same split
    resolved = []
    for source_name, files in sources:
        # Build photo_stem -> split mapping (all crops of same photo get same split)
        photo_stems = []
        for p in files:
            stem = p.stem
            if "_c" in stem and "_cover" in stem:
                photo_stem = stem.split("_c")[0] + "_cover"
            else:
                photo_stem = stem
            photo_stems.append(photo_stem)
        
        # Deduplicate photo_stems and assign splits
        unique_photo_stems = sorted(set(photo_stems))
        photo_stem_to_split = _split_groups(
            [f"{source_name}:{ps}" for ps in unique_photo_stems], 
            f"{seed}:{source_name}"
        )
        
        for cover_path in files:
            with Image.open(cover_path) as raw:
                width, height = raw.size
            # If already at target size, use as-is (single crop, box=(0,0))
            # Extract any existing crop index from stem (e.g., "0001_c0_cover" -> 0)
            # For v0.3 covers: stem is like "0001_c0_cover" meaning photo=0001, crop=0
            if width == size and height == size:
                stem = cover_path.stem
                existing_crop = 0
                photo_stem = stem
                if "_c" in stem and "_cover" in stem:
                    try:
                        existing_crop = int(stem.split("_c")[1].split("_")[0])
                        # Remove crop suffix to get base photo stem for source_id
                        photo_stem = stem.split("_c")[0] + "_cover"
                    except:
                        pass
                # Use photo_stem (not full stem) for split assignment
                split = photo_stem_to_split[f"{source_name}:{photo_stem}"]
                resolved.append((
                    source_name, cover_path, split,
                    existing_crop, (0, 0), photo_stem
                ))
            else:
                rng = random.Random(f"{seed}:{source_name}:{cover_path.stem}")
                photo_stem = cover_path.stem
                if "_c" in photo_stem and "_cover" in photo_stem:
                    photo_stem = photo_stem.split("_c")[0] + "_cover"
                split = photo_stem_to_split[f"{source_name}:{photo_stem}"]
                for crop_index, box in enumerate(
                    _crop_positions(width, height, size, crops_per_cover, rng)
                ):
                    resolved.append((
                        source_name, cover_path, split,
                        crop_index, box, photo_stem
                    ))
    
    # Output directories
    covers_out = output_dir / "covers"
    gan_out = output_dir / "stego" / "gan"
    fft_out = output_dir / "stego" / "fft_spectral"
    for d in (covers_out, gan_out, fft_out):
        d.mkdir(parents=True, exist_ok=True)
    
    rows = []
    seen_content = {}
    dropped = 0
    
    for entry in resolved:
        cover_source, cover_path, split, crop_index, box, photo_stem = entry
        # Use photo_stem (base photo name) for cover_id and source_id
        cover_id = f"{photo_stem}_c{crop_index}"
        source_id = f"{cover_source}:{photo_stem}"
        
        source_covers_out = covers_out / cover_source
        source_gan_out = gan_out / cover_source
        source_fft_out = fft_out / cover_source
        for d in (source_covers_out, source_gan_out, source_fft_out):
            d.mkdir(parents=True, exist_ok=True)
        
        # Load cover - if already at target size, use as-is; otherwise crop
        with Image.open(cover_path) as raw:
            raw = raw.convert("RGB")
            if raw.size == (size, size):
                img = raw
            else:
                img = raw.crop((box[0], box[1], box[0] + size, box[1] + size))
                if img.size != (size, size):
                    raise ValueError(f"Crop size mismatch for {cover_path}")
        
        cover_out_path = source_covers_out / f"{cover_id}_cover.png"
        # Ensure parent directory exists (Windows safety) - create at multiple levels
        source_covers_out.mkdir(parents=True, exist_ok=True)
        cover_out_path.parent.mkdir(parents=True, exist_ok=True)
        import os
        os.makedirs(source_covers_out, exist_ok=True)
        os.makedirs(cover_out_path.parent, exist_ok=True)
        img.save(cover_out_path)
        cover_sha = digest(cover_out_path)
        
        # Dedup check
        if cover_sha in seen_content and seen_content[cover_sha] != split:
            dropped += 1
            continue
        seen_content[cover_sha] = split
        
        # Cover row - use relative path from output_dir
        rel_cover = cover_out_path.relative_to(output_dir)
        rows.append({
            "path": str(rel_cover),
            "label": 0, "source_id": source_id, "split": split, "family": "",
            "sha256": cover_sha, "payload_bits": 0, "strength": 0.0,
            "cover_id": cover_id, "cover_source": cover_source,
            "psnr_db": 0.0, "ssim": 0.0,
        })
        
        cover_arr = np.array(img)
        cover_tensor = _pil_to_tensor(img)
        
        # GAN stego (untrained_gan_encoder)
        for strength_level in GAN_STRENGTHS:
            message = f"GENIE-v03-{cover_id}-gan"
            bits = text_to_bits(message, total_bits=128)
            encoder = _init_gan_encoder(message_bits=128)
            msg_tensor = torch.from_numpy(bits).unsqueeze(0)
            
            with torch.no_grad():
                stego_tensor, _ = encoder(cover_tensor, msg_tensor, strength=0.5 * strength_level)
            
            stego_arr = _tensor_to_arr(stego_tensor)
            stego_img = Image.fromarray(stego_arr, mode="RGB")
            
            gan_out_path = source_gan_out / f"{cover_id}_gan_s{strength_level}.png"
            # Ensure parent directory exists (Windows safety) - create at multiple levels
            source_gan_out.mkdir(parents=True, exist_ok=True)
            gan_out_path.parent.mkdir(parents=True, exist_ok=True)
            import os
            os.makedirs(source_gan_out, exist_ok=True)
            os.makedirs(gan_out_path.parent, exist_ok=True)
            stego_img.save(gan_out_path)
            gan_sha = digest(gan_out_path)
            
            if gan_sha in seen_content and seen_content[gan_sha] != split:
                dropped += 1
                continue
            seen_content[gan_sha] = split
            
            psnr_val = compute_psnr(cover_arr, stego_arr)
            ssim_val = compute_ssim_simple(cover_arr, stego_arr)
            
            rel_gan = gan_out_path.relative_to(output_dir)
            rows.append({
                "path": str(rel_gan), "label": 1,
                "source_id": source_id, "split": split,
                "family": "untrained_gan_encoder",
                "sha256": gan_sha, "payload_bits": 128, "strength": strength_level,
                "cover_id": cover_id, "cover_source": cover_source,
                "psnr_db": round(psnr_val, 2), "ssim": round(ssim_val, 4),
            })
        
        # FFT spectral stego (fixed embedder) - use 2 bins_per_bit for 32-bit to improve recovery
        for payload_bits in FFT_PAYLOAD_BITS:
            bins_per_bit = 2 if payload_bits == 32 else 1
            for strength_level in FFT_STRENGTHS:
                message = f"GENIE-v03-{cover_id}-fft-{payload_bits}"
                bits = text_to_bits(message, total_bits=payload_bits)
                
                stego_arr, _ = embed_fft_spectral(
                    cover_arr, bits, strength=strength_level, bins_per_bit=bins_per_bit
                )
                stego_img = Image.fromarray(stego_arr, mode="RGB")
                
                fft_out_path = source_fft_out / f"{cover_id}_fft_b{payload_bits}_s{strength_level}.png"
                # Ensure parent directory exists (Windows safety) - create at multiple levels
                source_fft_out.mkdir(parents=True, exist_ok=True)
                fft_out_path.parent.mkdir(parents=True, exist_ok=True)
                # Force creation by touching the directory
                import os
                os.makedirs(source_fft_out, exist_ok=True)
                os.makedirs(fft_out_path.parent, exist_ok=True)
                stego_img.save(fft_out_path)
                fft_sha = digest(fft_out_path)
                
                if fft_sha in seen_content and seen_content[fft_sha] != split:
                    dropped += 1
                    continue
                seen_content[fft_sha] = split
                
                psnr_val = compute_psnr(cover_arr, stego_arr)
                ssim_val = compute_ssim_simple(cover_arr, stego_arr)
                
                rel_fft = fft_out_path.relative_to(output_dir)
                rows.append({
                    "path": str(rel_fft), "label": 1,
                    "source_id": source_id, "split": split,
                    "family": "fft_spectral",
                    "sha256": fft_sha, "payload_bits": payload_bits, "strength": strength_level,
                    "cover_id": cover_id, "cover_source": cover_source,
                    "psnr_db": round(psnr_val, 2), "ssim": round(ssim_val, 4),
                })
    
    # Write manifest
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    
    if dropped:
        print(f"Dropped {dropped} duplicates")
    
    # Summary
    covers = [r for r in rows if r["label"] == 0]
    gan_stego = [r for r in rows if r["label"] == 1 and r["family"] == "untrained_gan_encoder"]
    fft_stego = [r for r in rows if r["label"] == 1 and r["family"] == "fft_spectral"]
    
    print(f"\nSubset build complete:")
    print(f"  Covers: {len(covers)}")
    print(f"  untrained_gan_encoder: {len(gan_stego)}")
    print(f"  fft_spectral: {len(fft_stego)}")
    print(f"  Total rows: {len(rows)}")
    print(f"  Manifest: {manifest_path}")
    
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tools.build_subset",
        description="Build subset dataset from v0.3 covers with fixed FFT spectral embedder",
    )
    parser.add_argument("--covers-dir", type=Path, required=True, help="Path to data/v0.3/covers")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for subset")
    parser.add_argument("--limit", type=int, default=1000, help="Max covers (default: 1000)")
    parser.add_argument("--crops-per-cover", type=int, default=2, help="Crops per cover (default: 2)")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed (default: 1234)")
    parser.add_argument("--size", type=int, default=128, help="Crop size (default: 128)")
    args = parser.parse_args(argv)
    
    if not args.covers_dir.exists():
        print(f"ERROR: Covers dir not found: {args.covers_dir}", file=sys.stderr)
        return 1
    
    rows = build_subset(
        covers_dir=args.covers_dir,
        output_dir=args.output,
        limit=args.limit,
        seed=args.seed,
        size=args.size,
        crops_per_cover=args.crops_per_cover,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())