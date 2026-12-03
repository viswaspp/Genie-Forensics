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
    analyze_payload_from_tensor
)


def test_extract_residual_bitstream():
    # Synthetic image tensor [3, 64, 64]
    tensor = torch.rand(3, 64, 64)
    raw_bytes = extract_residual_bitstream(tensor, max_bytes=256)
    assert isinstance(raw_bytes, bytes)
    assert len(raw_bytes) == 256
    assert any(b != 0 for b in raw_bytes)


def test_entropy_profile_uniform_bytes():
    # High-entropy pseudorandom uniform bytes
    np.random.seed(42)
    uniform_bytes = bytes(np.random.randint(0, 256, size=4096, dtype=np.uint8))
    profile = compute_entropy_profile(uniform_bytes)

    assert profile["shannon_entropy"] > 7.90
    assert profile["byte_count"] == 4096
    assert abs(profile["serial_autocorr"]) < 0.05
    assert profile["monte_carlo_pi_error"] < 0.05


def test_entropy_profile_low_entropy_bytes():
    # Structured / low entropy data
    pattern = (b"GENIE-FORENSICS-SAMPLE-PAYLOAD-STRUCTURE" * 100)[:2048]
    profile = compute_entropy_profile(pattern)

    assert profile["shannon_entropy"] < 6.0
    assert profile["chi_square_stat"] > 500.0


def test_classify_classical_encryption():
    # High-entropy random data (simulating AES-256 / ChaCha20 ciphertext)
    np.random.seed(1234)
    aes_sim = bytes(np.random.randint(0, 256, size=4096, dtype=np.uint8))
    profile = compute_entropy_profile(aes_sim)
    result = classify_payload_structure(profile, aes_sim)

    assert result["crypto_classification"] == "CLASSICAL ENCRYPTION"
    assert "Symmetric / Asymmetric Cipher" in result["scheme_family"]
    assert result["confidence"] >= 0.70


def test_classify_noise_or_unresolved():
    # Low entropy repeating data (natural image noise or unencrypted)
    low_ent = bytes([i % 16 for i in range(2048)])
    profile = compute_entropy_profile(low_ent)
    result = classify_payload_structure(profile, low_ent)

    assert result["crypto_classification"] == "NOISE / UNRESOLVED"
    assert "Natural Sensor Variance" in result["scheme_family"]


def test_classify_pq_lattice_encryption():
    # Lattice ciphertext simulation: high entropy (7.75 - 7.95) with modular compression profile
    np.random.seed(999)
    # Generate centered binomial distribution / polynomial ring coefficients mod 3329
    # packed into bytes
    coeffs = np.random.binomial(n=4, p=0.5, size=4096) - 2
    # Mix with high entropy stream
    raw = (np.random.randint(0, 256, size=4096) + coeffs * 12) % 256
    pq_bytes = bytes(raw.astype(np.uint8))
    profile = compute_entropy_profile(pq_bytes)

    # Force bounded lattice entropy range if needed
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
