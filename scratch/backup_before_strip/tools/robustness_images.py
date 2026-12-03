"""Controlled image perturbation evaluation. Never overwrite original evidence."""
import argparse
import json
import tempfile
from pathlib import Path
from PIL import Image
from genie.data import manifest
from genie.model import load_model
from genie.training import evaluate_rows
from genie.media import modality

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--split", choices=["test", "holdout"], default="test")
args = parser.parse_args()
if Path(args.output).exists():
    raise ValueError("Use a new metrics output file")
rows = [r for r in manifest(args.manifest) if r["split"] == args.split and modality(r["path"]) == "image"]
model, state = load_model(args.checkpoint)
if "image" not in state["supported_modalities"]:
    raise ValueError("Checkpoint not trained for images")
results = {"original": evaluate_rows(model, rows, state["config"], state["families"], "cpu")}
with tempfile.TemporaryDirectory() as directory:
    for quality in (95, 75, 50):
        variants = []
        for index, row in enumerate(rows):
            path = Path(directory) / f"{index}-{quality}.jpg"
            with Image.open(row["path"]) as image:
                image.convert("RGB").save(path, quality=quality)
            variants.append({**row, "path": str(path)})
        results[f"jpeg_{quality}"] = evaluate_rows(model, variants, state["config"], state["families"], "cpu")
Path(args.output).write_text(json.dumps({"results": results,
    "interpretation": "Labels describe original embedding history; payload survival after recompression was not verified."}, indent=2))
