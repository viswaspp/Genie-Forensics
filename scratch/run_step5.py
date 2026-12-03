"""Step 5: validation-selected thresholds, then test-split evaluation per condition."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"


def evaluate(checkpoint: str, manifest: str, split: str, condition: str, out: str, run: str, threshold: float) -> None:
    cmd = [
        sys.executable,
        "-m",
        "tools.evaluate",
        "--checkpoint",
        checkpoint,
        "--manifest",
        manifest,
        "--split",
        split,
        "--condition",
        condition,
        "--threshold",
        f"{threshold:.10f}",
        "--output",
        f"results/{out}",
        "--run-name",
        run,
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    (LOGS / f"step5_{out}.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    tail = (proc.stdout or proc.stderr).strip().splitlines()[-1:] or ["(no output)"]
    print(f"{out}: exit={proc.returncode} {tail[0]}")
    if proc.returncode != 0:
        raise SystemExit(f"evaluate failed for {out}")


def youden_threshold(val_jsonl: Path) -> float:
    rows = [json.loads(line) for line in val_jsonl.open(encoding="utf-8")]
    labels = np.array([r["label"] for r in rows])
    scores = np.array([r["score"] for r in rows])
    fpr, tpr, thresholds = roc_curve(labels, scores)
    finite = np.isfinite(thresholds)
    j = (tpr - fpr)[finite]
    best = float(thresholds[finite][int(np.argmax(j))])
    print(f"{val_jsonl.name}: Youden threshold={best:.6f} J={float(np.max(j)):.4f}")
    return best


def main() -> None:
    LOGS.mkdir(exist_ok=True)

    # Validation pass: clean val, threshold selected here only.
    val_jobs = [
        ("runs/v03_t1_spatial/best.pt", "data/v0.3/manifest.csv", "t1_spatial", "val"),
        ("runs/v03_t2_fusion/best.pt", "data/v0.3/manifest.csv", "t2_fusion", "val"),
        ("runs/v03_t3_holdout_diffusion/best.pt", "scratch/manifest_ganonly.csv", "t3_ganonly", "val"),
        ("runs/v03_t4_holdout_gan/best.pt", "scratch/manifest_diffonly.csv", "t4_diffonly", "val"),
        ("runs/v03_t5_holdout_source_coco/best.pt", "scratch/manifest_div2k.csv", "t5_div2k", "val"),
    ]
    thresholds: dict[str, float] = {}
    for checkpoint, manifest, name, split in val_jobs:
        out = f"{name}_{split}"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.evaluate",
                "--checkpoint",
                checkpoint,
                "--manifest",
                manifest,
                "--split",
                split,
                "--output",
                f"results/{out}",
                "--run-name",
                name,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        (LOGS / f"step5_{out}.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        print(f"{out}: exit={proc.returncode} {(proc.stdout or proc.stderr).strip().splitlines()[-1]}")
        if proc.returncode != 0:
            raise SystemExit(f"validation evaluation failed for {name}")
        thresholds[name] = youden_threshold(RESULTS / f"{out}.jsonl")

    (ROOT / "scratch" / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    pert = "data/v0.3/perturbed"
    t1, t2, t3, t4, t5 = (
        thresholds["t1_spatial"],
        thresholds["t2_fusion"],
        thresholds["t3_ganonly"],
        thresholds["t4_diffonly"],
        thresholds["t5_div2k"],
    )

    jobs = [
        ("runs/v03_t1_spatial/best.pt", "data/v0.3/manifest.csv", "clean", "t1_clean", "t1_spatial", t1),
        ("runs/v03_t1_spatial/best.pt", f"{pert}/jpeg90/manifest.csv", "jpeg90", "t1_jpeg90", "t1_spatial", t1),
        ("runs/v03_t1_spatial/best.pt", f"{pert}/jpeg75/manifest.csv", "jpeg75", "t1_jpeg75", "t1_spatial", t1),
        ("runs/v03_t1_spatial/best.pt", f"{pert}/resize0.5/manifest.csv", "resize0.5", "t1_resize05", "t1_spatial", t1),
        ("runs/v03_t1_spatial/best.pt", f"{pert}/resize0.75/manifest.csv", "resize0.75", "t1_resize075", "t1_spatial", t1),
        ("runs/v03_t2_fusion/best.pt", "data/v0.3/manifest.csv", "clean", "t2_clean", "t2_fusion", t2),
        ("runs/v03_t2_fusion/best.pt", f"{pert}/jpeg90/manifest.csv", "jpeg90", "t2_jpeg90", "t2_fusion", t2),
        ("runs/v03_t2_fusion/best.pt", f"{pert}/jpeg75/manifest.csv", "jpeg75", "t2_jpeg75", "t2_fusion", t2),
        ("runs/v03_t2_fusion/best.pt", f"{pert}/resize0.5/manifest.csv", "resize0.5", "t2_resize05", "t2_fusion", t2),
        ("runs/v03_t2_fusion/best.pt", f"{pert}/resize0.75/manifest.csv", "resize0.75", "t2_resize075", "t2_fusion", t2),
        ("runs/v03_t3_holdout_diffusion/best.pt", "scratch/manifest_test_diff.csv", "clean", "t3_unseen_diffusion", "t3_ganonly", t3),
        ("runs/v03_t4_holdout_gan/best.pt", "scratch/manifest_test_gan.csv", "clean", "t4_unseen_gan", "t4_diffonly", t4),
        ("runs/v03_t5_holdout_source_coco/best.pt", "scratch/manifest_test_coco.csv", "cross_source", "t5_cross_source", "t5_div2k", t5),
    ]
    for checkpoint, manifest, condition, out, run_name, threshold in jobs:
        evaluate(checkpoint, manifest, "test", condition, out, run_name, threshold)

    print("STEP5 DONE")


if __name__ == "__main__":
    main()
