"""Run a single training job with clean output dir handling."""
import sys
from pathlib import Path

# Remove stale output dir first
out = Path("runs/v03_t1_spatial")
if out.exists():
    import shutil
    shutil.rmtree(out)

from genie.cli import main as cli_main
# monkeypatch to avoid the mkdir conflict, or just call directly
import genie.cli as cli_mod
import argparse

parser = argparse.ArgumentParser()
sub = parser.add_subparsers(dest="command", required=True)
training = sub.add_parser("training")
training.add_argument("--manifest", required=True)
training.add_argument("--config", default="configs/research.json")
training.add_argument("--output", required=True)
training.add_argument("--device", default="cpu", choices=["cpu", "cuda"])

args = parser.parse_args(["training", "--manifest", "data/v0.3/manifest.csv",
                          "--config", "scratch/t1_spatial.json",
                          "--output", "runs/v03_t1_spatial",
                          "--device", "cpu"])

# Now train directly
from genie.training import train
train(args.manifest, args.config, args.output, args.device)
