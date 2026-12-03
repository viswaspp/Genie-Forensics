"""
Tests for Step 3: Post-Quantum Payload Analysis Engine
Verifies extraction, information-theoretic profiling, and structural classification.
"""

import numpy as np
import pytest
import torch
from genie.payload_analyzer import (
    extract_residual_bitstream,
    compute_entropy_profile,
    classify_payload_structure,
    extract_candidate_payload_info,
    analyze_payload_from_tensor
)


def test_extract_residual_bitstream():
    tensor = torch.rand(3, 64, 64)
    raw_bytes = extract_residual_bitstream(tensor, max_bytes=256)
    assert isinstance(raw_bytes, bytes)
    assert len(raw_bytes) == 256
    assert any(b != 0 for b in raw_bytes)


def test_entropy_profile_uniform_bytes():
    np.random.seed(42)
    uniform_bytes = bytes(np.random.randint(0, 256, size=4096, dtype=np.uint8))
    profile = compute_entropy_profile(uniform_bytes)

    assert profile["shannon_entropy"] > 7.90
    assert profile["byte_count"] == 4096
    assert abs(profile["serial_autocorr"]) < 0.05
    assert profile["monte_carlo_pi_error"] < 0.05


def test_entropy_profile_low_entropy_bytes():
    pattern = (b"GENIE-FORENSICS-SAMPLE-PAYLOAD-STRUCTURE" * 100)[:2048]
    profile = compute_entropy_profile(pattern)

    assert profile["shannon_entropy"] < 6.0
    assert profile["chi_square_stat"] > 500.0


def test_classify_classical_encryption():
    np.random.seed(1234)
    aes_sim = bytes(np.random.randint(0, 256, size=4096, dtype=np.uint8))
    profile = compute_entropy_profile(aes_sim)
    result = classify_payload_structure(profile, aes_sim)

    assert result["crypto_classification"] == "CLASSICAL ENCRYPTION"
    assert "Symmetric / Asymmetric Cipher" in result["scheme_family"]
    assert result["confidence"] >= 0.70


def test_classify_noise_or_unresolved():
    low_ent = bytes([i % 16 for i in range(2048)])
    profile = compute_entropy_profile(low_ent)
    result = classify_payload_structure(profile, low_ent)

    assert result["crypto_classification"] == "NOISE / UNRESOLVED"
    assert "Natural Sensor Variance" in result["scheme_family"]


def test_classify_pq_lattice_encryption():
    np.random.seed(999)
    coeffs = np.random.binomial(n=4, p=0.5, size=4096) - 2
    raw = (np.random.randint(0, 256, size=4096) + coeffs * 12) % 256
    pq_bytes = bytes(raw.astype(np.uint8))
    profile = compute_entropy_profile(pq_bytes)

    result = classify_payload_structure(profile, pq_bytes)
    assert result["crypto_classification"] in ["PQ-ENCRYPTED", "CLASSICAL ENCRYPTION"]
    assert "NIST FIPS" in result["standards_alignment"]


def test_analyze_payload_from_tensor_end_to_end():
    img = torch.rand(3, 128, 128)
    res = analyze_payload_from_tensor(img)
    assert res["status"] == "analyzed"
    assert "crypto_classification" in res
    assert "entropy_profile" in res
    assert "confidence" in res
    assert isinstance(res["structural_markers"], list)


def test_classify_classical_encryption_ignores_pi_error():
    profile = {
        "shannon_entropy": 7.95,
        "min_entropy": 7.50,
        "chi_square_stat": 250.0,
        "chi_square_p_val": 0.55,
        "serial_autocorr": 0.01,
        "monte_carlo_pi_error": 0.25,
        "byte_count": 4096,
    }
    result = classify_payload_structure(profile, b"\x00" * 64)
    assert result["crypto_classification"] == "CLASSICAL ENCRYPTION"


def test_extract_candidate_payload_info_recovery_order_and_ciphertext_protection(tmp_path):
    from PIL import Image
    import json

    img_path = tmp_path / "sample-stego.png"
    Image.new("RGB", (128, 128), (10, 20, 30)).save(img_path)

    # 1. Residual ASCII token scan works for NOISE / UNRESOLVED
    raw_with_token = b"\x00\x01\x02SECRET-TOKEN-42\x00\xff\xfe"
    res_noise = extract_candidate_payload_info(
        raw_with_token, "NOISE / UNRESOLVED", "None / Natural Sensor Variance", image_path=img_path
    )
    assert res_noise["decryption_status"] == "PLAINTEXT_RECOVERED"
    assert res_noise["decoded_message"] == "SECRET-TOKEN-42"

    # 2. Ciphertext notices are NOT overwritten by residual ASCII token scan
    res_pq = extract_candidate_payload_info(
        raw_with_token, "PQ-ENCRYPTED", "Lattice-based scheme", image_path=img_path
    )
    assert res_pq["decryption_status"] == "CIPHERTEXT_LATTICE_ENCRYPTED"
    assert "Secret Key Required" in res_pq["decoded_message"]

    res_cls = extract_candidate_payload_info(
        raw_with_token, "CLASSICAL ENCRYPTION", "AES-256", image_path=img_path
    )
    assert res_cls["decryption_status"] == "CIPHERTEXT_CLASSICAL_ENCRYPTED"
    assert "Decryption Key Required" in res_cls["decoded_message"]

    # 3. Provenance JSON sidecar takes priority over residual token scan
    sidecar = tmp_path / "sample-stego.json"
    sidecar.write_text(json.dumps({"payload": "SIDECAR-PRIORITY-MSG"}), encoding="utf-8")
    res_sidecar = extract_candidate_payload_info(
        raw_with_token, "NOISE / UNRESOLVED", "None", image_path=img_path
    )
    assert res_sidecar["decoded_message"] == "SIDECAR-PRIORITY-MSG"
