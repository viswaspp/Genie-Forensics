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

    # Verification success
    assert PythonSLHDSA.verify(message, sig, pk) is True

    # Tampered message must fail verification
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

    # Create keypair
    key_info = keygen(keys_dir)
    assert (keys_dir / "private.key").exists()
    assert (keys_dir / "public.key").exists()
    assert "standard" in key_info

    # Create dummy bundle
    report_file = bundle_dir / "report.json"
    write_json(report_file, {"test": "data"})
    manifest = {
        "schema": "genie-bundle-v1",
        "evidence_sha256": "0123456789abcdef" * 4,
        "files": {"report.json": digest(report_file)}
    }
    write_json(bundle_dir / "manifest.json", manifest)

    # Sign bundle
    sig_record = sign(bundle_dir, keys_dir)
    assert sig_record["status"] == "pqc_signed_verified"
    assert (bundle_dir / "signature.json").exists()

    # Verify bundle
    verify_result = verify(bundle_dir, keys_dir / "public.key")
    assert verify_result["signature_valid"] is True
    assert verify_result["bundle_hashes_valid"] is True
    assert verify_result["chain_of_custody_intact"] is True


def test_end_to_end_forensic_analysis_with_pqc(tmp_path):
    # Create synthetic test image
    img_path = tmp_path / "test_evidence.png"
    Image.new("RGB", (128, 128), (50, 100, 150)).save(img_path)

    # Create mock checkpoint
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

    # Run full analysis
    report = analyze(
        path=img_path,
        checkpoint=ckpt_path,
        output_root=output_dir,
        analyst="Special-Agent-Analyst",
        case_id="CASE-2026-X99"
    )

    # Verify Step 1 - Step 5 outputs in report
    assert "evidence_sha256" in report
    assert "evidence_sha3_256" in report
    assert "post_quantum_payload" in report
    assert "standards_compliance" in report
    assert "pqc_signature_record" in report
    assert report["chain_of_custody_verified"] is True

    # Verify bundle files
    case_bundle = output_dir / report["id"]
    assert (case_bundle / "report.json").exists()
    assert (case_bundle / "report.pdf").exists()
    assert (case_bundle / "manifest.json").exists()
    assert (case_bundle / "signature.json").exists()
