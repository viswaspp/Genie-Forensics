"""Import reference dataset from GENIE FORENSICS, deduplicate covers, synthesize diffusion pairs, and build manifest.csv."""
import csv
import json
import shutil
from pathlib import Path
from PIL import Image

from genie.common import digest, now
from genie.stego_generator import generate_stego_pair

REF_DIR = Path(r"C:\Users\viswa\Work\GENIE FORENSICS")
DEST_DIR = Path("data")


def import_and_expand_dataset(limit: int = 180, size: int = 128):
    raw_src = REF_DIR / "data" / "raw"
    stego_src = REF_DIR / "data" / "stego"

    if not raw_src.is_dir() or not stego_src.is_dir():
        raise FileNotFoundError(f"Reference data not found at {REF_DIR}")

    dest_covers = DEST_DIR / "covers"
    dest_steganogan = DEST_DIR / "steganogan"
    dest_diffusion = DEST_DIR / "diffusion"

    # Clean existing directories
    if DEST_DIR.exists():
        shutil.rmtree(DEST_DIR)

    dest_covers.mkdir(parents=True, exist_ok=True)
    dest_steganogan.mkdir(parents=True, exist_ok=True)
    dest_diffusion.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    seen_cover_hashes = set()
    unique_items = []

    # First pass: find all unique cover items
    for item in sorted(raw_src.glob("cover_*.jpg")):
        c_hash = digest(item)
        if c_hash in seen_cover_hashes:
            continue
        seen_cover_hashes.add(c_hash)
        stego_file = stego_src / item.name
        if stego_file.is_file():
            unique_items.append((item, stego_file, c_hash))

    unique_items = unique_items[:limit]
    total_unique = len(unique_items)
    print(f"Processing {total_unique} unique photographic cover sets (zero duplicates)...")

    # 70% train, 15% val, 15% test
    train_cutoff = int(total_unique * 0.70)
    val_cutoff = int(total_unique * 0.85)

    for idx, (cover_in, stego_in, _) in enumerate(unique_items, start=1):
        name = f"photo_{idx:04d}"
        source_group = f"group_{name}"

        if idx <= train_cutoff:
            split = "train"
        elif idx <= val_cutoff:
            split = "val"
        else:
            split = "test"

        # 1. Normalized Cover
        cover_out = dest_covers / f"{name}_cover.png"
        with Image.open(cover_in) as img:
            img.convert("RGB").resize((size, size)).save(cover_out)

        manifest_rows.append({
            "path": str(cover_out.resolve()),
            "label": 0,
            "source_id": source_group,
            "split": split,
            "family": "",
            "sha256": digest(cover_out)
        })

        # 2. Normalized SteganoGAN
        steganogan_out = dest_steganogan / f"{name}_steganogan.png"
        with Image.open(stego_in) as img:
            img.convert("RGB").resize((size, size)).save(steganogan_out)

        manifest_rows.append({
            "path": str(steganogan_out.resolve()),
            "label": 1,
            "source_id": source_group,
            "split": split,
            "family": "steganogan",
            "sha256": digest(steganogan_out)
        })

        # 3. Diffusion Stego
        diff_info = generate_stego_pair(
            output_dir=dest_diffusion,
            technique="diffusion",
            message=f"PAYLOAD-DIFFUSION-PHOTO-{idx}",
            cover_path=cover_out,
            size=size,
            strength=1.2,
            seed_val=2000 + idx
        )
        diff_out = Path(diff_info["files"]["stego"])

        manifest_rows.append({
            "path": str(diff_out.resolve()),
            "label": 1,
            "source_id": source_group,
            "split": split,
            "family": "diffusion-stego",
            "sha256": digest(diff_out)
        })

        if idx % 30 == 0 or idx == total_unique:
            print(f"Processed {idx}/{total_unique} photo groups (Cover + SteganoGAN + Diffusion)")

    manifest_csv = DEST_DIR / "manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "label", "source_id", "split", "family", "sha256"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"\nFinished! Total verified unique samples: {len(manifest_rows)}")
    print(f"Manifest written to: {manifest_csv}")
    return manifest_csv


if __name__ == "__main__":
    import_and_expand_dataset(limit=180, size=128)
