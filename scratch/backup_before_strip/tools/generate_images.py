"""Create source-grouped PNG pairs via a user-provisioned isolated embedder."""
import argparse
import csv
import hashlib
import json
import secrets
import subprocess
from pathlib import Path
from PIL import Image
from genie.common import digest, now

parser = argparse.ArgumentParser()
parser.add_argument("--covers", required=True, help="CSV columns: path,source_id,split")
parser.add_argument("--output", required=True)
parser.add_argument("--embedder-python", required=True)
parser.add_argument("--adapter", default="tools/steganogan_adapter.py")
parser.add_argument("--architecture", choices=["dense", "basic"], default="dense")
parser.add_argument("--tool-version", required=True, help="Actual embedder commit/environment identifier")
args = parser.parse_args()
root = Path(args.output).resolve()
root.mkdir(parents=True, exist_ok=False)
cover_csv = Path(args.covers).resolve()
with cover_csv.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
if not rows:
    raise ValueError("No covers")
groups = {}
manifest_rows = []
for row in rows:
    group, split = row["source_id"], row["split"]
    if not group.strip() or split not in {"train", "val", "test", "holdout"}:
        raise ValueError("Invalid source group/split")
    if groups.setdefault(group, split) != split:
        raise ValueError("Source leakage")
    source = (cover_csv.parent / row["path"]).resolve()
    token = hashlib.sha256((str(source) + group).encode()).hexdigest()[:24]
    cover, stego = root / (token + '-cover.png'), root / (token + '-stego.png')
    if cover.exists() or stego.exists():
        raise ValueError("Duplicate cover or identifier collision")
    with Image.open(source) as image:
        image.convert("RGB").save(cover)
    job = {"cover": str(cover), "output": str(stego), "message": secrets.token_hex(16),
           "architecture": args.architecture}
    job_file = root / (token + '-job.json')
    job_file.write_text(json.dumps(job))
    subprocess.run([args.embedder_python, str(Path(args.adapter).resolve()), str(job_file)],
                   check=True, timeout=300)
    if not stego.exists() or digest(cover) == digest(stego):
        raise ValueError("Embedding produced no changed output")
    # Normalize both outputs through the same RGB PNG encoder.
    with Image.open(stego) as image:
        pixels = image.convert("RGB")
        pixels.load()
    pixels.save(stego)
    job["verify_only"] = True
    job_file.write_text(json.dumps(job))
    subprocess.run([args.embedder_python, str(Path(args.adapter).resolve()), str(job_file)],
                   check=True, timeout=300)
    provenance = {"source_sha256": digest(source), "cover_sha256": digest(cover),
                  "stego_sha256": digest(stego), "tool_version": args.tool_version,
                  "architecture": args.architecture, "adapter_sha256": digest(args.adapter),
                  "payload_sha256": hashlib.sha256(job["message"].encode()).hexdigest(),
                  "payload_bytes": len(job["message"].encode()), "generated_at": now(),
                  "round_trip_verified_before_png_normalization": True,
                  "post_normalization_decode_verification": "passed"}
    (root / (token + '-provenance.json')).write_text(json.dumps(provenance, indent=2))
    for label, path in ((0, cover), (1, stego)):
        manifest_rows.append({"path": path.name, "label": label, "source_id": group,
                              "split": split, "family": "steganogan-" + args.architecture if label else "cover",
                              "sha256": digest(path)})
with (root / "manifest.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["path", "label", "source_id", "split", "family", "sha256"])
    writer.writeheader()
    writer.writerows(manifest_rows)
print("Generation finished with post-normalization recovery verified. Inspect dataset controls before training.")
