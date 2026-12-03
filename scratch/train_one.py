import shutil, sys
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/v03_t1_spatial")
if out.exists():
    shutil.rmtree(out)
    print(f"removed {out}", flush=True)

import os
os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")

import genie.training as t
t.train(
    manifest_path="data/v0.3/manifest.csv",
    config_path="scratch/t1_spatial.json",
    output=str(out),
    device="cpu",
)
print("TRAIN_DONE")
