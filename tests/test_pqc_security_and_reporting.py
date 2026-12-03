"""
Tests for Step 5: Post-Quantum Cryptography, Chain-of-Custody, and Forensic Reporting
"""

from pathlib import Path
import pytest
from PIL import Image
import torch

from genie.security import (
    dual_digest,
    keygen,
    sign,
    verify,
    PythonSLHDSA
)
from genie.inference import analyze
from genie.common import digest, write_json
from genie.model import Detector


def test_slh_dsa_pure_python_keygen_sign_verify():
    sk, pk = PythonSLHDSA.keygen()
    assert len(sk) == 64
    assert len(pk) == 64

    message = b"GENIE-FORENSICS-COURT-ADMISSIBLE-EVIDENCE-MANIFEST-HASH"
    sig = PythonSLHDSA.sign(message, sk)
    assert len(sig) == PythonSLHDSA.LEN * 32

    assert PythonSLHDSA.verify(message, sig, pk) is True

    assert PythonSLHDSA.verify(message + b"TAMPERED", sig, pk) is False


def test_dual_digest(tmp_path):
    file_path = tmp_path / "sample.bin"
    file_path.write_bytes(b"FORENSIC_EVIDENCE_SAMPLE_BYTES")

    digests = dual_digest(file_path)
    assert "sha256" in digests
    assert "sha3_256" in digests
    assert len(digests["sha256"]) == 64
    assert len(digests["sha3_256"]) == 64


def test_keygen_sign_verify_bundle(tmp_path):
    keys_dir = tmp_path / "pqc_keys"
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()

    key_info = keygen(keys_dir)
    assert (keys_dir / "private.key").exists()
    assert (keys_dir / "public.key").exists()
    assert "standard" in key_info

    report_file = bundle_dir / "report.json"
    write_json(report_file, {"test": "data"})
    manifest = {
        "schema": "genie-bundle-v1",
        "evidence_sha256": "0123456789abcdef" * 4,
        "files": {"report.json": digest(report_file)}
    }
    write_json(bundle_dir / "manifest.json", manifest)

    sig_record = sign(bundle_dir, keys_dir)
    assert sig_record["status"] == "pqc_signed_verified"
    assert (bundle_dir / "signature.json").exists()

    verify_result = verify(bundle_dir, keys_dir / "public.key")
    assert verify_result["signature_valid"] is True
    assert verify_result["bundle_hashes_valid"] is True
    assert verify_result["chain_of_custody_intact"] is True


def test_end_to_end_forensic_analysis_with_pqc(tmp_path):
    img_path = tmp_path / "test_evidence.png"
    Image.new("RGB", (128, 128), (50, 100, 150)).save(img_path)

    ckpt_path = tmp_path / "checkpoint.pt"
    model = Detector(branch="dual", families=["steganogan", "diffusion-stego"])
    state = {
        "format": "genie-v2",
        "weights": model.state_dict(),
        "families": ["steganogan", "diffusion-stego"],
        "supported_modalities": ["image"],
        "dataset_manifest_sha256": "a" * 64,
        "config": {
            "branch": "dual",
            "threshold": 0.50,
            "dataset_version": "v1.0-steganogan",
            "size": 128
        }
    }
    torch.save(state, ckpt_path)

    output_dir = tmp_path / "output"

    report = analyze(
        path=img_path,
        checkpoint=ckpt_path,
        output_root=output_dir,
        analyst="Special-Agent-Analyst",
        case_id="CASE-2026-X99"
    )

    assert "evidence_sha256" in report
    assert "evidence_sha3_256" in report
    assert "post_quantum_payload" in report
    assert "standards_compliance" in report
    assert "pqc_signature_record" in report
    assert report["chain_of_custody_verified"] is True

    case_bundle = output_dir / report["id"]
    assert (case_bundle / "report.json").exists()
    assert (case_bundle / "report.pdf").exists()
    assert (case_bundle / "manifest.json").exists()
    assert (case_bundle / "signature.json").exists()


def test_analyze_detects_sha3_256_tampering(tmp_path, monkeypatch):
    import sqlite3
    import genie.inference as inf_mod

    img_path = tmp_path / "tamper_test.png"
    Image.new("RGB", (128, 128), (80, 90, 100)).save(img_path)

    ckpt_path = tmp_path / "checkpoint.pt"
    model = Detector(branch="dual", families=["steganogan", "diffusion-stego"])
    state = {
        "format": "genie-v2",
        "weights": model.state_dict(),
        "families": ["steganogan", "diffusion-stego"],
        "supported_modalities": ["image"],
        "dataset_manifest_sha256": "a" * 64,
        "config": {
            "branch": "dual",
            "threshold": 0.50,
            "dataset_version": "v1.0-steganogan",
            "size": 128
        }
    }
    torch.save(state, ckpt_path)

    real_dual_digest = inf_mod.dual_digest
    call_count = {"n": 0}

    def fake_dual_digest(p):
        call_count["n"] += 1
        d = real_dual_digest(p)
        if call_count["n"] >= 2:
            return {"sha256": d["sha256"], "sha3_256": "f" * 64}
        return d

    monkeypatch.setattr(inf_mod, "dual_digest", fake_dual_digest)
    output_dir = tmp_path / "output"

    with pytest.raises(ValueError, match="Evidence changed during analysis"):
        analyze(path=img_path, checkpoint=ckpt_path, output_root=output_dir)

    with sqlite3.connect(output_dir / "audit.sqlite3") as conn:
        actions = [row[0] for row in conn.execute("SELECT body FROM audit ORDER BY id").fetchall()]
    assert any('"analysis_failed"' in row and '"ValueError"' in row for row in actions)
