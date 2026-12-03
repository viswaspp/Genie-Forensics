"""
GENIE-Forensics v0.3.0 — Image Perturbation Stress Tool

Applies controlled JPEG recompression and bicubic downscale-upscale perturbations
to a dataset manifest without modifying original evidence files, emitting per-condition
9-column manifest.csv and 5-column manifest_extra.csv sidecars.

Usage:
    py -m tools.perturb --source-manifest <path> --conditions jpeg90,jpeg75,resize0.5,resize0.75 --output-dir data/v0.3/perturbed --seed 1234
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (str(_SRC_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from genie.common import digest  # noqa: E402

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
]

EXTRA_COLUMNS = [
    "path",
    "payload_bits",
    "strength",
    "cover_id",
    "condition",
]

VALID_CONDITIONS = ("jpeg90", "jpeg75", "resize0.5", "resize0.75")


def apply_perturbation(image: Image.Image, condition: str) -> Image.Image:
    """Apply a deterministic perturbation to an image and return an RGB PIL Image."""
    rgb = image.convert("RGB")
    if condition in ("jpeg90", "jpeg75"):
        quality = 90 if condition == "jpeg90" else 75
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as decoded:
            out = decoded.convert("RGB")
            out.load()
        return out

    if condition in ("resize0.5", "resize0.75"):
        width, height = rgb.size
        if condition == "resize0.5":
            down_w = max(1, width // 2)
            down_h = max(1, height // 2)
        else:
            down_w = max(1, int(round(0.75 * width)))
            down_h = max(1, int(round(0.75 * height)))
        downsampled = rgb.resize((down_w, down_h), Image.BICUBIC)
        return downsampled.resize((width, height), Image.BICUBIC)

    raise ValueError(f"Unsupported perturbation condition: {condition!r}")


def _unique_output_name(stem: str, used_names: set[str]) -> str:
    """Return a unique PNG filename for stem within a condition output directory."""
    candidate = f"{stem}.png"
    if candidate not in used_names:
        used_names.add(candidate)
        return candidate
    suffix = 1
    while True:
        candidate = f"{stem}_{suffix}.png"
        if candidate not in used_names:
            used_names.add(candidate)
            return candidate
        suffix += 1


def _parse_conditions(raw: str) -> list[str]:
    conditions = [part.strip() for part in raw.split(",") if part.strip()]
    if not conditions:
        raise ValueError("No perturbation conditions specified")
    unknown = [c for c in conditions if c not in VALID_CONDITIONS]
    if unknown:
        raise ValueError(
            f"Unknown condition(s): {unknown}. Valid choices: {list(VALID_CONDITIONS)}"
        )
    # Deduplicate while preserving order
    return list(dict.fromkeys(conditions))


def perturb_manifest(
    source_manifest: Path,
    conditions: list[str],
    output_dir: Path,
    seed: int = 1234,
    split: str | None = None,
) -> dict[str, dict]:
    """Perturb manifest images across conditions and write per-condition manifests."""
    random.seed(seed)
    np.random.seed(seed)

    source_manifest = source_manifest.resolve()
    if not source_manifest.is_file():
        raise FileNotFoundError(f"Source manifest not found: {source_manifest}")

    with source_manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"path", "label", "source_id", "split", "family", "sha256"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Source manifest missing required columns: {sorted(required)}"
            )
        rows = list(reader)

    if split is not None:
        rows = [row for row in rows if row["split"] == split]

    if not rows:
        split_msg = f" for split={split!r}" if split is not None else ""
        raise ValueError(f"No rows found in {source_manifest}{split_msg}")

    output_dir = output_dir.resolve()
    summaries: dict[str, dict] = {}

    for condition in conditions:
        if condition not in VALID_CONDITIONS:
            raise ValueError(f"Unsupported condition: {condition!r}")

        cond_dir = output_dir / condition
        cond_dir.mkdir(parents=True, exist_ok=True)
        used_names: set[str] = set()
        manifest_rows: list[dict] = []
        extra_rows: list[dict] = []

        for row in rows:
            src_path = (source_manifest.parent / row["path"]).resolve()
            if not src_path.is_file():
                raise FileNotFoundError(f"Source image not found: {src_path}")

            out_name = _unique_output_name(src_path.stem, used_names)
            out_path = (cond_dir / out_name).resolve()

            with Image.open(src_path) as img:
                perturbed = apply_perturbation(img, condition)
            perturbed.save(out_path, format="PNG")

            out_sha = digest(out_path)
            label = int(row["label"])
            raw_bits = (row.get("payload_bits") or "").strip()
            payload_bits = int(raw_bits) if raw_bits else (0 if label == 0 else 128)
            raw_strength = (row.get("strength") or "").strip()
            strength = float(raw_strength) if raw_strength else (0.0 if label == 0 else 1.0)
            cover_id = (row.get("cover_id") or "").strip() or src_path.stem
            cover_source = (row.get("cover_source") or "").strip()

            manifest_rows.append(
                {
                    "path": str(out_path),
                    "label": label,
                    "source_id": row["source_id"],
                    "split": row["split"],
                    "family": row["family"],
                    "sha256": out_sha,
                    "payload_bits": payload_bits,
                    "strength": strength,
                    "cover_id": cover_id,
                    "cover_source": cover_source,
                }
            )
            extra_rows.append(
                {
                    "path": str(out_path),
                    "payload_bits": payload_bits,
                    "strength": strength,
                    "cover_id": cover_id,
                    "condition": condition,
                }
            )

        manifest_out = cond_dir / "manifest.csv"
        with manifest_out.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()
            writer.writerows(manifest_rows)

        extra_out = cond_dir / "manifest_extra.csv"
        with extra_out.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=EXTRA_COLUMNS)
            writer.writeheader()
            writer.writerows(extra_rows)

        covers_count = sum(1 for r in manifest_rows if r["label"] == 0)
        stego_count = len(manifest_rows) - covers_count
        summaries[condition] = {
            "condition": condition,
            "total": len(manifest_rows),
            "covers": covers_count,
            "stego": stego_count,
            "output_dir": str(cond_dir),
            "manifest": str(manifest_out),
            "manifest_extra": str(extra_out),
        }

    return summaries


def _print_summary(summaries: dict[str, dict], split: str | None) -> None:
    split_note = split if split is not None else "all"
    print(f"Perturbation complete (split={split_note})")
    for cond, info in summaries.items():
        print(
            f"  [{cond}] total={info['total']} "
            f"(covers={info['covers']}, stego={info['stego']}) "
            f"-> {info['manifest']} | {info['manifest_extra']}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="tools.perturb",
        description="Apply controlled image perturbations and emit per-condition manifests",
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        required=True,
        help="Path to source manifest.csv",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default=",".join(VALID_CONDITIONS),
        help="Comma-separated conditions (default: jpeg90,jpeg75,resize0.5,resize0.75)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/v0.3/perturbed"),
        help="Root output directory for perturbed conditions (default: data/v0.3/perturbed)",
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
        default=None,
        choices=["train", "val", "test", "holdout"],
        help="Optional split filter (default: all rows)",
    )

    args = parser.parse_args(argv)
    try:
        conditions = _parse_conditions(args.conditions)
        summaries = perturb_manifest(
            source_manifest=args.source_manifest,
            conditions=conditions,
            output_dir=args.output_dir,
            seed=args.seed,
            split=args.split,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    _print_summary(summaries, args.split)


if __name__ == "__main__":
    main()
