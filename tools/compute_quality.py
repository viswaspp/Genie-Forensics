#!/usr/bin/env python3
"""
Compute PSNR/SSIM for stego images against their matched covers.

Usage:
    py -m tools.compute_quality --manifest data/v0.3_smoke/manifest.csv --output results/quality_sidecar.csv
    py -m tools.compute_quality --manifest data/v0.3/manifest.csv --output results/v03_quality_sidecar.csv

Reads each stego row from the manifest, finds its matched cover via
(cover_source, cover_id, split), computes PSNR and SSIM, and writes a sidecar
CSV keyed by path: psnr_db, ssim, family, payload_bits, strength, cover_source,
cover_id, split.

Does NOT modify the manifest.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Ensure repo root is on path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two RGB uint8 arrays."""
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(20 * math.log10(255.0 / math.sqrt(mse)))


def compute_ssim_simple(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Compute mean Structural Similarity Index approximation (global, not windowed).

    This matches the implementation in src/genie/stego_generator.py:
    - c1 = (0.01 * 255)^2, c2 = (0.03 * 255)^2
    - Global mean/variance/covariance over all channels and pixels
    - Returns scalar in [0, 1]
    """
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    i1 = img1.astype(np.float64)
    i2 = img2.astype(np.float64)
    mu1 = np.mean(i1)
    mu2 = np.mean(i2)
    sigma1 = np.var(i1)
    sigma2 = np.var(i2)
    sigma12 = np.mean((i1 - mu1) * (i2 - mu2))
    ssim = ((2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (sigma1 + sigma2 + c2))
    return float(max(0.0, min(1.0, ssim)))


def compute_mean_abs_change(img1: np.ndarray, img2: np.ndarray) -> float:
    """Mean absolute pixel change (0-255 scale)."""
    return float(np.mean(np.abs(img1.astype(np.float64) - img2.astype(np.float64))))


def compute_l2_energy(img1: np.ndarray, img2: np.ndarray) -> float:
    """Total L2 perturbation energy."""
    return float(np.sum((img1.astype(np.float64) - img2.astype(np.float64)) ** 2))


def load_manifest_rows(manifest_path: Path) -> list[dict]:
    """Load manifest CSV rows as dicts."""
    with manifest_path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_cover_index(rows: list[dict]) -> dict[tuple[str, str, str], str]:
    """
    Build index: (cover_source, cover_id, split) -> cover path.
    Only label=0 (covers) are indexed.
    """
    idx = {}
    for row in rows:
        if row["label"] == "0":
            key = (row.get("cover_source", ""), row.get("cover_id", ""), row.get("split", ""))
            idx[key] = row["path"]
    return idx


def compute_quality_for_manifest(manifest_path: Path) -> list[dict]:
    """Compute PSNR/SSIM for all stego rows in manifest."""
    rows = load_manifest_rows(manifest_path)
    cover_index = build_cover_index(rows)

    results = []
    for row in rows:
        if row["label"] != "1":
            continue

        key = (row.get("cover_source", ""), row.get("cover_id", ""), row.get("split", ""))
        cover_path_str = cover_index.get(key)
        if not cover_path_str:
            print(f"WARNING: No cover found for key {key} (stego: {row['path']})", file=sys.stderr)
            continue

        cover_path = Path(cover_path_str)
        stego_path = Path(row["path"])

        if not cover_path.exists():
            print(f"WARNING: Cover file not found: {cover_path}", file=sys.stderr)
            continue
        if not stego_path.exists():
            print(f"WARNING: Stego file not found: {stego_path}", file=sys.stderr)
            continue

        with Image.open(cover_path) as cimg, Image.open(stego_path) as simg:
            cover_arr = np.array(cimg.convert("RGB"))
            stego_arr = np.array(simg.convert("RGB"))

            if cover_arr.shape != stego_arr.shape:
                print(f"WARNING: Shape mismatch: cover {cover_arr.shape} vs stego {stego_arr.shape}", file=sys.stderr)
                continue

            psnr_db = compute_psnr(cover_arr, stego_arr)
            ssim = compute_ssim_simple(cover_arr, stego_arr)
            mean_abs_change = compute_mean_abs_change(cover_arr, stego_arr)
            l2_energy = compute_l2_energy(cover_arr, stego_arr)

        results.append({
            "path": str(stego_path.resolve()),
            "psnr_db": round(psnr_db, 2),
            "ssim": round(ssim, 4),
            "mean_abs_change": round(mean_abs_change, 4),
            "l2_energy": round(l2_energy, 2),
            "family": row.get("family", ""),
            "payload_bits": int(row.get("payload_bits", 0)),
            "strength": float(row.get("strength", 0.0)),
            "cover_source": row.get("cover_source", ""),
            "cover_id": row.get("cover_id", ""),
            "split": row.get("split", ""),
        })

    return results


def write_sidecar_csv(results: list[dict], output_path: Path) -> None:
    """Write sidecar CSV with quality metrics."""
    fieldnames = [
        "path", "psnr_db", "ssim", "mean_abs_change", "l2_energy",
        "family", "payload_bits", "strength", "cover_source", "cover_id", "split",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def print_summary(results: list[dict]) -> None:
    """Print summary statistics per family, payload size, and strength."""
    if not results:
        print("No results to summarize.")
        return

    print("\n=== PSNR/SSIM Summary ===")
    print(f"Total stego samples: {len(results)}")

    # Group by family
    families = sorted({r["family"] for r in results})
    for fam in families:
        fam_results = [r for r in results if r["family"] == fam]
        psnrs = [r["psnr_db"] for r in fam_results]
        ssims = [r["ssim"] for r in fam_results]
        macs = [r["mean_abs_change"] for r in fam_results]
        l2s = [r["l2_energy"] for r in fam_results]
        print(f"\n  Family: {fam} (n={len(fam_results)})")
        print(f"    PSNR:        mean={np.mean(psnrs):.2f} dB, std={np.std(psnrs):.2f}, range=[{np.min(psnrs):.2f}, {np.max(psnrs):.2f}]")
        print(f"    SSIM:        mean={np.mean(ssims):.4f}, std={np.std(ssims):.4f}, range=[{np.min(ssims):.4f}, {np.max(ssims):.4f}]")
        print(f"    MeanAbsChg:  mean={np.mean(macs):.4f}, std={np.std(macs):.4f}")
        print(f"    L2 Energy:   mean={np.mean(l2s):.2f}, std={np.std(l2s):.2f}")

    # Group by payload_bits
    payload_sizes = sorted({r["payload_bits"] for r in results if r["payload_bits"] > 0})
    print("\n  By payload_bits:")
    for bits in payload_sizes:
        bit_results = [r for r in results if r["payload_bits"] == bits]
        psnrs = [r["psnr_db"] for r in bit_results]
        ssims = [r["ssim"] for r in bit_results]
        macs = [r["mean_abs_change"] for r in bit_results]
        l2s = [r["l2_energy"] for r in bit_results]
        print(f"    {bits} bits (n={len(bit_results)}): PSNR={np.mean(psnrs):.2f}±{np.std(psnrs):.2f}, SSIM={np.mean(ssims):.4f}±{np.std(ssims):.4f}, MAC={np.mean(macs):.4f}, L2={np.mean(l2s):.2f}")

    # Group by strength
    strengths = sorted({r["strength"] for r in results})
    print("\n  By strength:")
    for s in strengths:
        s_results = [r for r in results if r["strength"] == s]
        psnrs = [r["psnr_db"] for r in s_results]
        ssims = [r["ssim"] for r in s_results]
        macs = [r["mean_abs_change"] for r in s_results]
        l2s = [r["l2_energy"] for r in s_results]
        print(f"    strength={s} (n={len(s_results)}): PSNR={np.mean(psnrs):.2f}±{np.std(psnrs):.2f}, SSIM={np.mean(ssims):.4f}±{np.std(ssims):.4f}, MAC={np.mean(macs):.4f}, L2={np.mean(l2s):.2f}")

    # Group by family + payload_bits
    print("\n  By family × payload_bits:")
    for fam in families:
        fam_results = [r for r in results if r["family"] == fam]
        for bits in payload_sizes:
            bit_results = [r for r in fam_results if r["payload_bits"] == bits]
            if not bit_results:
                continue
            psnrs = [r["psnr_db"] for r in bit_results]
            ssims = [r["ssim"] for r in bit_results]
            macs = [r["mean_abs_change"] for r in bit_results]
            l2s = [r["l2_energy"] for r in bit_results]
            print(f"    {fam} @ {bits} bits (n={len(bit_results)}): PSNR={np.mean(psnrs):.2f}±{np.std(psnrs):.2f}, SSIM={np.mean(ssims):.4f}±{np.std(ssims):.4f}, MAC={np.mean(macs):.4f}, L2={np.mean(l2s):.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tools.compute_quality",
        description="Compute PSNR/SSIM for stego images against matched covers from manifest",
    )
    parser.add_argument("--manifest", required=True, help="Path to manifest CSV")
    parser.add_argument("--output", required=True, help="Output sidecar CSV path")
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    output_path = Path(args.output)

    if not manifest_path.exists():
        print(f"ERROR: Manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    results = compute_quality_for_manifest(manifest_path)
    if not results:
        print("No stego samples processed.", file=sys.stderr)
        return 1

    write_sidecar_csv(results, output_path)
    print(f"Wrote {len(results)} rows to {output_path}")
    print_summary(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())