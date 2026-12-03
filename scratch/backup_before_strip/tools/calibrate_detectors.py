"""
GENIE-Forensics — Option B: ROC / Optimal Threshold Calibration on Data
Optimizes decision boundaries for all statistical detectors and weighted ensemble.
"""

from pathlib import Path
import json
import numpy as np
from PIL import Image
import sys

sys.path.insert(0, "src")
from genie.statistical_detectors import (
    rs_analysis_image,
    spa_analysis_image,
    pvd_detection,
    dct_chi_square,
    calibration_dct_attack,
    blockiness_analysis,
    RAW_DIR,
    STEGO_DIR
)

def run_calibration(max_samples=100):
    print(f"Loading {max_samples} cover and {max_samples} stego images for calibration...")
    covers = sorted(RAW_DIR.glob("*.jpg"))[:max_samples]
    stegos = sorted(STEGO_DIR.glob("*.jpg"))[:max_samples]

    dataset = [(p, 0) for p in covers] + [(p, 1) for p in stegos]
    
    detector_scores = {
        "rs": [],
        "spa": [],
        "pvd": [],
        "dct_chi": [],
        "calib_dct": [],
        "blockiness": [],
    }
    labels = []

    for idx, (path, label) in enumerate(dataset):
        labels.append(label)
        try:
            rs = rs_analysis_image(path).get("confidence", 0.0)
            spa = spa_analysis_image(path).get("confidence", 0.0)
            pvd = pvd_detection(path).get("confidence", 0.0)
            dct = dct_chi_square(path).get("confidence", 0.0)
            cal = calibration_dct_attack(path).get("confidence", 0.0)
            blk = blockiness_analysis(path).get("confidence", 0.0)
        except Exception:
            rs, spa, pvd, dct, cal, blk = 0, 0, 0, 0, 0, 0

        detector_scores["rs"].append(rs)
        detector_scores["spa"].append(spa)
        detector_scores["pvd"].append(pvd)
        detector_scores["dct_chi"].append(dct)
        detector_scores["calib_dct"].append(cal)
        detector_scores["blockiness"].append(blk)

        if (idx + 1) % 20 == 0:
            print(f"Processed {idx + 1}/{len(dataset)} images...")

    y_true = np.array(labels)
    calibrated_thresholds = {}

    print("\n--- INDIVIDUAL DETECTOR OPTIMIZATION (Youden's J) ---")
    for name, raw_scores in detector_scores.items():
        scores = np.array(raw_scores)
        best_j, best_th, best_acc = -1, 0.5, 0.5
        for th in np.linspace(0.01, 0.99, 100):
            preds = (scores >= th).astype(int)
            tp = np.sum((y_true == 1) & (preds == 1))
            tn = np.sum((y_true == 0) & (preds == 0))
            fp = np.sum((y_true == 0) & (preds == 1))
            fn = np.sum((y_true == 1) & (preds == 0))
            tpr = tp / (tp + fn + 1e-9)
            fpr = fp / (fp + tn + 1e-9)
            j = tpr - fpr
            acc = (tp + tn) / len(y_true)
            if j > best_j:
                best_j, best_th, best_acc = j, th, acc

        calibrated_thresholds[name] = {"threshold": round(float(best_th), 4), "accuracy": round(float(best_acc), 4)}
        print(f"[{name.upper()}] Optimal Threshold: {best_th:.4f} | Accuracy: {best_acc:.2%}")

    # Optimize weighted ensemble
    print("\n--- ENSEMBLE VOTING CALIBRATION ---")
    vote_matrix = np.zeros((len(y_true), len(detector_scores)))
    for i, (name, raw_scores) in enumerate(detector_scores.items()):
        th = calibrated_thresholds[name]["threshold"]
        vote_matrix[:, i] = (np.array(raw_scores) >= th).astype(int)

    best_v_acc, best_min_votes = 0, 1
    for min_votes in range(1, len(detector_scores) + 1):
        preds = (np.sum(vote_matrix, axis=1) >= min_votes).astype(int)
        acc = np.mean(preds == y_true)
        tp = np.sum((y_true == 1) & (preds == 1))
        tn = np.sum((y_true == 0) & (preds == 0))
        fp = np.sum((y_true == 0) & (preds == 1))
        fn = np.sum((y_true == 1) & (preds == 0))
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        print(f"Min Votes >= {min_votes}: Accuracy={acc:.2%}, Precision={prec:.2%}, Recall={rec:.2%}, F1={f1:.2%}")
        if acc > best_v_acc:
            best_v_acc = acc
            best_min_votes = min_votes

    results = {
        "calibrated_thresholds": calibrated_thresholds,
        "optimal_min_votes": best_min_votes,
        "best_ensemble_accuracy": round(float(best_v_acc), 4)
    }

    Path("configs/calibrated_statistical_thresholds.json").write_text(json.dumps(results, indent=2))
    print(f"\nCalibrated thresholds saved to configs/calibrated_statistical_thresholds.json")
    print(f"Best Ensemble Accuracy: {best_v_acc:.2%}")
    return results

if __name__ == "__main__":
    run_calibration(max_samples=60)
