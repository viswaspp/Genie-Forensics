"""
GENIE-Forensics — Tier 2 & Tier 3 Statistical Steganography Detectors
======================================================================

Tier 2 — Spatial Domain Detectors (no training data required):
  * RS Analysis  (Regular-Singular): detects LSB replacement at very low embedding rates
  * SPA          (Sample Pair Analysis): robust LSB detection on partial-capacity images
  * Full-image Sequential LSB Scan: recovers payload from any sequential-LSB tool
  * PVD          (Pixel Value Differencing): detects PVD-domain stego

Tier 3 — JPEG / DCT Domain Detectors (no training data required):
  * DCT Coefficient Chi-square: detects JSteg-style DCT LSB substitution
  * Calibration-based DCT attack (Fridrich 2003): recompresses & compares histograms
  * Block-boundary blockiness analysis: detects JPEG stego artefacts

All detectors load images from:
    C:/Users/viswa/Work/GENIE FORENSICS/data
and can also analyse any single image path passed directly.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
from PIL import Image

DATA_ROOT = Path(r"C:\Users\viswa\Work\GENIE FORENSICS\data")
RAW_DIR   = DATA_ROOT / "raw"
STEGO_DIR = DATA_ROOT / "stego"


# ============================================================================
# TIER 2 — SPATIAL DOMAIN DETECTORS
# ============================================================================

def rs_analysis(arr_channel: np.ndarray) -> Dict[str, float]:
    """RS Analysis on a single uint8 channel array."""
    flat = arr_channel.flatten().astype(np.int32)
    n = len(flat)
    pad = (4 - n % 4) % 4
    if pad:
        flat = np.append(flat, flat[-pad:])
    groups = flat.reshape(-1, 4)

    def _disc(g):
        return float(np.sum(np.abs(np.diff(g, axis=1))))

    def _flip_lsb(v):
        return v ^ 1

    def _neg_flip(v):
        out = v.copy()
        odd  = (v % 2 == 1)
        even = ~odd
        out[odd]  -= 1
        out[even] += 1
        return np.clip(out, 0, 255)

    counts = {"Rm": 0, "Sm": 0, "R_m": 0, "S_m": 0}
    for g in groups:
        g = g.reshape(1, -1)
        f_orig    = _disc(g)
        f_flipped = _disc(_flip_lsb(g))
        f_neg     = _disc(_neg_flip(g))
        if f_flipped > f_orig:   counts["Rm"]  += 1
        elif f_flipped < f_orig: counts["Sm"]  += 1
        if f_neg > f_orig:       counts["R_m"] += 1
        elif f_neg < f_orig:     counts["S_m"] += 1

    total = len(groups)
    Rm  = counts["Rm"]  / total
    Sm  = counts["Sm"]  / total
    R_m = counts["R_m"] / total
    S_m = counts["S_m"] / total
    asymmetry = abs(Rm - R_m) + abs(Sm - S_m)
    denom = (Rm - R_m) - (Sm - S_m)
    d_hat = float(np.clip((R_m - Rm) / (2.0 * denom), 0.0, 1.0)) if abs(denom) > 1e-6 else 0.0
    confidence = float(np.clip(asymmetry * 8.0 + d_hat * 0.5, 0.0, 1.0))
    return {
        "Rm": round(Rm, 4), "Sm": round(Sm, 4),
        "R_m": round(R_m, 4), "S_m": round(S_m, 4),
        "asymmetry": round(asymmetry, 4),
        "embedding_rate_estimate": round(d_hat, 4),
        "confidence": round(confidence, 4),
        "detected": confidence > 0.20 or d_hat > 0.10,
    }


def rs_analysis_image(image_path: Path) -> Dict[str, Any]:
    try:
        with Image.open(image_path) as img:
            arr = np.array(img.convert("RGB"))
    except Exception as e:
        return {"error": str(e), "detected": False, "confidence": 0.0}
    ch_res = {name: rs_analysis(arr[:, :, i]) for i, name in enumerate(["R", "G", "B"])}
    confs  = [r["confidence"] for r in ch_res.values()]
    d_hats = [r["embedding_rate_estimate"] for r in ch_res.values()]
    agg_c  = float(np.mean(confs))
    agg_d  = float(np.mean(d_hats))
    return {
        "method": "RS_Analysis",
        "channels": ch_res,
        "aggregate_confidence": round(agg_c, 4),
        "aggregate_embedding_rate": round(agg_d, 4),
        "detected": agg_c > 0.20 or agg_d > 0.10,
        "confidence": round(agg_c, 4),
    }


def spa_analysis(arr_channel: np.ndarray) -> Dict[str, float]:
    """Sample Pair Analysis on a single channel."""
    flat = arr_channel.flatten().astype(np.int32)
    if len(flat) < 2:
        return {"embedding_rate_estimate": 0.0, "confidence": 0.0, "detected": False}
    v1, v2 = flat[:-1], flat[1:]
    W = int(np.sum((v1 % 2) == (v2 % 2)))
    X = int(np.sum(v2 == v1 + 1))
    Y = int(np.sum(v1 == v2))
    Z = int(np.sum(v2 == v1 - 1))
    total = len(v1)
    denom = 2.0 * (X - Z + Y - W / 2.0)
    d_hat = float(np.clip((W / 2.0 - Y) / denom, 0.0, 1.0)) if abs(denom) > 1e-9 else 0.0
    sym_break = abs(X - Z) / (total + 1e-9)
    confidence = float(np.clip(d_hat * 0.8 + sym_break * 5.0, 0.0, 1.0))
    return {
        "W": W, "X": X, "Y": Y, "Z": Z,
        "embedding_rate_estimate": round(d_hat, 4),
        "confidence": round(confidence, 4),
        "detected": d_hat > 0.08 or confidence > 0.25,
    }


def spa_analysis_image(image_path: Path) -> Dict[str, Any]:
    try:
        with Image.open(image_path) as img:
            arr = np.array(img.convert("RGB"))
    except Exception as e:
        return {"error": str(e), "detected": False, "confidence": 0.0}
    ch_res = {name: spa_analysis(arr[:, :, i]) for i, name in enumerate(["R", "G", "B"])}
    confs  = [r["confidence"] for r in ch_res.values()]
    d_hats = [r["embedding_rate_estimate"] for r in ch_res.values()]
    agg_d  = float(np.mean(d_hats))
    agg_c  = float(np.mean(confs))
    return {
        "method": "SPA_Analysis",
        "channels": ch_res,
        "aggregate_confidence": round(agg_c, 4),
        "aggregate_embedding_rate": round(agg_d, 4),
        "detected": agg_d > 0.08,
        "confidence": round(agg_c, 4),
    }


def full_image_lsb_scan(image_path: Path, max_bits: int = 4096) -> Dict[str, Any]:
    """Brute-force all channels and bit-planes across the full image."""
    try:
        from .stego_generator import bits_to_text
        with Image.open(image_path) as img:
            arr = np.array(img.convert("RGB"))
    except Exception as e:
        return {"error": str(e), "recovered_text": None, "detected": False, "confidence": 0.0}
    results = []
    for ch_idx, ch_name in enumerate(["R", "G", "B"]):
        flat = arr[:, :, ch_idx].flatten()
        for plane in range(1, 5):
            mask = 1 << (plane - 1)
            bits = np.array([(int(v) & mask) >> (plane - 1) for v in flat[:max_bits]], dtype=np.float32)
            try:
                text = bits_to_text(bits).strip()
                if text and len(text) >= 4 and all(32 <= ord(c) <= 126 for c in text) and len(set(text)) >= 3:
                    results.append({"channel": ch_name, "bit_plane": plane, "text": text, "length": len(text)})
            except Exception:
                continue
    best = max(results, key=lambda r: r["length"]) if results else None
    return {
        "method": "FullImage_LSB_Scan",
        "candidates_found": len(results),
        "best_candidate": best,
        "recovered_text": best["text"] if best else None,
        "detected": bool(best),
        "confidence": 0.9 if best else 0.0,
    }


def pvd_detection(image_path: Path) -> Dict[str, Any]:
    """Pixel Value Differencing stego detection."""
    try:
        with Image.open(image_path) as img:
            arr = np.array(img.convert("L"), dtype=np.int32)
    except Exception as e:
        return {"error": str(e), "detected": False, "confidence": 0.0}
    diffs = np.abs(arr[:, 1:] - arr[:, :-1]).flatten()
    boundaries = [0, 8, 16, 32, 64, 128, 256]
    freqs = [float(np.sum((diffs >= lo) & (diffs < hi))) / (len(diffs) + 1e-9)
             for lo, hi in zip(boundaries[:-1], boundaries[1:])]
    anomaly = sum(max(0.0, freqs[i-1] + freqs[i+1] - 2*freqs[i])
                  for i in range(1, len(freqs)-1))
    confidence = float(np.clip(anomaly * 3.0, 0.0, 1.0))
    return {
        "method": "PVD_Detection",
        "range_frequencies": [round(f, 4) for f in freqs],
        "anomaly_score": round(anomaly, 4),
        "confidence": round(confidence, 4),
        "detected": confidence > 0.15,
    }


# ============================================================================
# TIER 3 — JPEG / DCT DOMAIN DETECTORS
# ============================================================================

def dct_chi_square(image_path: Path) -> Dict[str, Any]:
    """Chi-square attack on DCT AC coefficients (JSteg detection)."""
    try:
        from scipy.fftpack import dct as scipy_dct
        with Image.open(image_path) as img:
            arr = np.array(img.convert("L"), dtype=np.float32)
    except Exception as e:
        return {"error": str(e), "detected": False, "confidence": 0.0}
    h, w = arr.shape
    all_ac = []
    for row in range(0, h - 7, 8):
        for col in range(0, w - 7, 8):
            block = arr[row:row+8, col:col+8]
            dct_block = scipy_dct(scipy_dct(block.T, norm="ortho").T, norm="ortho")
            ac_int = np.round(dct_block.flatten()[1:] / 8.0).astype(np.int32)
            all_ac.extend(ac_int[ac_int != 0].tolist())
    if len(all_ac) < 64:
        return {"detected": False, "confidence": 0.0, "method": "DCT_ChiSquare"}
    coeffs = np.array(all_ac)
    shifted = (coeffs - int(coeffs.min())).astype(np.int64)
    counts = np.bincount(shifted)
    scores = []
    for k in range(0, len(counts) - 1, 2):
        n0, n1 = counts[k], counts[k+1] if k+1 < len(counts) else 0
        tot = n0 + n1
        if tot < 2: continue
        exp = tot / 2.0
        chi2 = ((n0 - exp)**2 + (n1 - exp)**2) / (exp + 1e-9)
        scores.append(1.0 / (1.0 + chi2))
    confidence = float(np.mean(scores)) if scores else 0.0
    return {
        "method": "DCT_ChiSquare",
        "coefficients_analysed": len(all_ac),
        "confidence": round(confidence, 4),
        "detected": confidence > 0.60,
    }


def calibration_dct_attack(image_path: Path, jpeg_quality: int = 75) -> Dict[str, Any]:
    """Fridrich calibration attack: compare original vs recompressed DCT histograms."""
    try:
        from scipy.fftpack import dct as scipy_dct
        with Image.open(image_path) as img:
            original = img.convert("L")
        w, h = original.size
        if w < 16 or h < 16:
            return {"detected": False, "confidence": 0.0, "method": "Calibration_DCT"}
        cropped = original.crop((4, 4, w-4, h-4))
        buf = io.BytesIO()
        cropped.save(buf, format="JPEG", quality=jpeg_quality)
        buf.seek(0)
        reference = Image.open(buf).convert("L")

        def _hist(pil_img):
            arr = np.array(pil_img, dtype=np.float32)
            rh, rw = arr.shape
            ac_all = []
            for row in range(0, rh-7, 8):
                for col in range(0, rw-7, 8):
                    block = arr[row:row+8, col:col+8]
                    dct_b = scipy_dct(scipy_dct(block.T, norm="ortho").T, norm="ortho")
                    ac = np.round(dct_b.flatten()[1:] / 8.0).astype(np.int32)
                    ac_all.extend(ac[ac != 0].tolist())
            if not ac_all: return np.zeros(512)
            c = np.clip(np.array(ac_all) + 256, 0, 511)
            h = np.bincount(c, minlength=512).astype(np.float64)
            return h / (h.sum() + 1e-9)

        h_orig = _hist(original)
        h_ref  = _hist(reference)
        divergence = float(np.sum(np.abs(h_orig - h_ref)))
        confidence = float(np.clip(divergence * 5.0, 0.0, 1.0))
        return {
            "method": "Calibration_DCT",
            "histogram_l1_divergence": round(divergence, 4),
            "confidence": round(confidence, 4),
            "detected": confidence > 0.30,
        }
    except Exception as e:
        return {"error": str(e), "detected": False, "confidence": 0.0, "method": "Calibration_DCT"}


def blockiness_analysis(image_path: Path) -> Dict[str, Any]:
    """Block-boundary artefact analysis for JPEG stego detection."""
    try:
        with Image.open(image_path) as img:
            arr = np.array(img.convert("L"), dtype=np.float32)
    except Exception as e:
        return {"error": str(e), "detected": False, "confidence": 0.0}
    h, w = arr.shape
    boundary_cols = list(range(7, w-1, 8))
    interior_cols = [c for c in range(w-1) if c not in boundary_cols]
    if not boundary_cols or not interior_cols:
        return {"detected": False, "confidence": 0.0, "method": "Blockiness"}
    bd = float(np.mean(np.abs(arr[:, boundary_cols] - arr[:, [c+1 for c in boundary_cols]])))
    id_ = float(np.mean(np.abs(np.diff(arr, axis=1)[:, interior_cols])))
    ratio = bd / (id_ + 1e-9)
    anomaly = abs(ratio - 1.5) / 1.5
    confidence = float(np.clip(anomaly, 0.0, 1.0))
    return {
        "method": "Blockiness_Analysis",
        "blockiness_ratio": round(ratio, 4),
        "confidence": round(confidence, 4),
        "detected": confidence > 0.35,
    }


# ============================================================================
# UNIFIED ENTRY POINT
# ============================================================================

def load_calibrated_config() -> Optional[Dict[str, Any]]:
    p = Path("configs/calibrated_statistical_thresholds.json")
    if p.is_file():
        try:
            import json
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return None


def run_full_statistical_analysis(image_path) -> Dict[str, Any]:
    """Run all Tier 2 + Tier 3 detectors on one image using calibrated thresholds. Returns unified verdict."""
    p = Path(image_path)
    if not p.is_file():
        return {"error": f"File not found: {p}", "detected": False}

    cfg = load_calibrated_config()
    calib_th = cfg.get("calibrated_thresholds", {}) if cfg else {}
    min_votes_needed = cfg.get("optimal_min_votes", 3) if cfg else 3

    t2 = {
        "rs_analysis":   rs_analysis_image(p),
        "spa_analysis":  spa_analysis_image(p),
        "lsb_full_scan": full_image_lsb_scan(p),
        "pvd_detection": pvd_detection(p),
    }
    t3 = {
        "dct_chi_square":  dct_chi_square(p),
        "calibration_dct": calibration_dct_attack(p),
        "blockiness":      blockiness_analysis(p),
    }

    # Apply calibrated thresholds if available
    if "rs" in calib_th:
        t2["rs_analysis"]["detected"] = t2["rs_analysis"].get("confidence", 0.0) >= calib_th["rs"]["threshold"]
    if "spa" in calib_th:
        t2["spa_analysis"]["detected"] = t2["spa_analysis"].get("confidence", 0.0) >= calib_th["spa"]["threshold"]
    if "pvd" in calib_th:
        t2["pvd_detection"]["detected"] = t2["pvd_detection"].get("confidence", 0.0) >= calib_th["pvd"]["threshold"]
    if "dct_chi" in calib_th:
        t3["dct_chi_square"]["detected"] = t3["dct_chi_square"].get("confidence", 0.0) >= calib_th["dct_chi"]["threshold"]
    if "calib_dct" in calib_th:
        t3["calibration_dct"]["detected"] = t3["calibration_dct"].get("confidence", 0.0) >= calib_th["calib_dct"]["threshold"]
    if "blockiness" in calib_th:
        t3["blockiness"]["detected"] = t3["blockiness"].get("confidence", 0.0) >= calib_th["blockiness"]["threshold"]

    all_detectors = list(t2.values()) + list(t3.values())
    votes = [int(d.get("detected", False)) for d in all_detectors]
    confs = [float(d.get("confidence", 0.0)) for d in all_detectors]
    recovered = t2["lsb_full_scan"].get("recovered_text")
    votes_sum = sum(votes)
    agg_conf  = round(float(np.mean(confs)), 4)

    is_detected = votes_sum >= min_votes_needed

    return {
        "image_path": str(p),
        "tier2_spatial": t2,
        "tier3_jpeg":    t3,
        "calibration": {
            "applied": cfg is not None,
            "min_votes_required": min_votes_needed,
            "expected_accuracy": cfg.get("best_ensemble_accuracy", 0.8083) if cfg else 0.725
        },
        "verdict": {
            "detected":             is_detected,
            "detectors_triggered":  votes_sum,
            "detectors_total":      len(votes),
            "aggregate_confidence": agg_conf,
            "recovered_payload":    recovered,
            "summary": (
                f"{votes_sum}/{len(votes)} detectors flagged this image "
                f"(confidence {agg_conf:.1%}, threshold >= {min_votes_needed} votes)."
                + (f" Recovered: '{recovered}'" if recovered else "")
            ),
        },
    }


def evaluate_dataset(max_images: int = 50, verbose: bool = False) -> Dict[str, Any]:
    """
    Batch-evaluate all detectors against the data directory.
    Covers: C:\\Users\\viswa\\Work\\GENIE FORENSICS\\data\\raw   (label=0)
    Stegos: C:\\Users\\viswa\\Work\\GENIE FORENSICS\\data\\stego (label=1)
    """
    covers = sorted(RAW_DIR.glob("*.jpg"))[:max_images]
    stegos = sorted(STEGO_DIR.glob("*.jpg"))[:max_images]
    records = []
    for path, label in [(p, 0) for p in covers] + [(p, 1) for p in stegos]:
        res  = run_full_statistical_analysis(path)
        pred = int(res.get("verdict", {}).get("detected", False))
        conf = res.get("verdict", {}).get("aggregate_confidence", 0.0)
        if verbose:
            tag = "OK" if pred == label else "WRONG"
            print(f"  [{tag}] {path.name} true={label} pred={pred} conf={conf:.2f}")
        records.append({"path": str(path), "true": label, "pred": pred, "conf": conf})
    if not records:
        return {"error": "No images found"}
    TP = sum(1 for r in records if r["true"]==1 and r["pred"]==1)
    TN = sum(1 for r in records if r["true"]==0 and r["pred"]==0)
    FP = sum(1 for r in records if r["true"]==0 and r["pred"]==1)
    FN = sum(1 for r in records if r["true"]==1 and r["pred"]==0)
    acc  = (TP+TN)/len(records)
    prec = TP/(TP+FP+1e-9)
    rec  = TP/(TP+FN+1e-9)
    f1   = 2*prec*rec/(prec+rec+1e-9)
    return {
        "total_images": len(records), "cover_images": len(covers), "stego_images": len(stegos),
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
        "accuracy":  round(acc, 4), "precision": round(prec, 4),
        "recall":    round(rec, 4), "f1_score":  round(f1, 4),
    }
