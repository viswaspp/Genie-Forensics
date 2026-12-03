"""Link a seeded random subset of a COCO val2017 directory into a new directory.

The build contract for v0.3.0 pins a 1000-image COCO subset with seed 1234. This
keeps the original files untouched: hard links are used when possible, otherwise
the file is copied.

Usage:
    py -m tools.select_coco_subset --source <PATH>/val2017 --dest data/coco_1000
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def select_subset(source: Path, dest: Path, count: int, seed: int) -> list[Path]:
    files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if len(files) < count:
        raise ValueError(f"{source} holds {len(files)} images, fewer than requested {count}")
    chosen = sorted(random.Random(seed).sample(files, count))
    dest.mkdir(parents=True, exist_ok=True)
    for src in chosen:
        target = dest / src.name
        if target.exists():
            continue
        try:
            os.link(src, target)
        except OSError:
            shutil.copy2(src, target)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    chosen = select_subset(args.source, args.dest, args.count, args.seed)
    print(f"Selected {len(chosen)} images from {args.source} (seed {args.seed}) into {args.dest}")
    print(f"First: {chosen[0].name}  Last: {chosen[-1].name}")


if __name__ == "__main__":
    main()
