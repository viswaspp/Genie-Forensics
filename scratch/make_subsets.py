"""Derive the v0.3.0 holdout / cross-source / unseen-generator manifests from the full one.

Writes plain CSV subsets that preserve every column:
  ganonly / diffonly      - all covers + one stego family (training manifests for T3/T4)
  div2k / coco            - one cover source (T5 training / cross-source evaluation)
  test_gan / test_diff    - test split, covers + one family (unseen-generator evaluation)
  test_div2k / test_coco  - test split, one cover source (cross-source evaluation)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path


def main() -> None:
    manifest = Path(sys.argv[1] if len(sys.argv) > 1 else "data/v0.3/manifest.csv")
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "scratch")
    out_dir.mkdir(parents=True, exist_ok=True)

    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    subsets = {
        "manifest_ganonly.csv": lambda r: r["label"] == "0" or r["family"] == "steganogan",
        "manifest_diffonly.csv": lambda r: r["label"] == "0" or r["family"] == "diffusion-stego",
        "manifest_div2k.csv": lambda r: r["cover_source"] == "div2k",
        "manifest_coco.csv": lambda r: r["cover_source"] == "coco",
        "manifest_test_gan.csv": lambda r: r["split"] == "test"
        and (r["label"] == "0" or r["family"] == "steganogan"),
        "manifest_test_diff.csv": lambda r: r["split"] == "test"
        and (r["label"] == "0" or r["family"] == "diffusion-stego"),
        "manifest_test_div2k.csv": lambda r: r["split"] == "test" and r["cover_source"] == "div2k",
        "manifest_test_coco.csv": lambda r: r["split"] == "test" and r["cover_source"] == "coco",
    }

    for name, keep in subsets.items():
        subset = [r for r in rows if keep(r)]
        path = out_dir / name
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(subset)
        splits: dict[str, int] = {}
        for row in subset:
            splits[row["split"]] = splits.get(row["split"], 0) + 1
        print(f"{path}: {len(subset)} rows {splits}")


if __name__ == "__main__":
    main()
