"""
Unit & Integration Tests for GENIE-Forensics High-Security Admin Vault
Tests AES-256-GCM encryption, PBKDF2 key derivation, and tamper-evident audit chaining.
"""

import tempfile
from pathlib import Path

from genie.vault import AdminVault, compute_dual_hashes


def test_vault_encryption_and_decryption():
    with tempfile.TemporaryDirectory() as tmpdir:
        master_key = "TEST-ADMIN-MASTER-PASSPHRASE-FIPS"
        vault = AdminVault(Path(tmpdir), master_passphrase=master_key)

        test_data = b"SECRET FORENSIC REPORT DATA WITH LATTICE PARAMETERS"
        hashes = compute_dual_hashes(test_data)

        # Store evidence
        record = vault.store_evidence(
            record_id="test-rec-001",
            category="forensic_report",
            origin="self_generated",
            title="Classified Lattice Extraction",
            media_type="application/octet-stream",
            raw_data=test_data,
            metadata={"analyst": "unit-test-agent", "classification": "TOP-SECRET"}
        )

        assert record["encrypted"] is True
        assert record["evidence_sha256"] == hashes["sha256"]
        assert record["evidence_sha3_256"] == hashes["sha3_256"]

        # Retrieve & decrypt
        retrieved = vault.retrieve_evidence("test-rec-001", decrypt=True)
        assert retrieved is not None
        assert retrieved["raw_bytes"] == test_data
        assert retrieved["evidence_sha256"] == hashes["sha256"]
        assert retrieved["metadata"]["classification"] == "TOP-SECRET"


def test_vault_audit_chain_integrity():
    with tempfile.TemporaryDirectory() as tmpdir:
        vault = AdminVault(Path(tmpdir), master_passphrase="TEST-KEY")

        h1 = vault.log_event("EVENT_A", {"detail": "alpha"})
        h2 = vault.log_event("EVENT_B", {"detail": "beta"})
        h3 = vault.log_event("EVENT_C", {"detail": "gamma"})

        assert len(h1) == 64
        assert len(h2) == 64
        verify_res = vault.verify_audit_chain()
        assert verify_res["valid"] is True
        assert verify_res["total_blocks"] == 3
        assert verify_res["chain_head"] == h3
        assert len(verify_res["tampered_blocks"]) == 0


def test_vault_admin_key_verification():
    with tempfile.TemporaryDirectory() as tmpdir:
        correct_key = "SECURE-ADMIN-PASSPHRASE-2026"
        vault = AdminVault(Path(tmpdir), master_passphrase=correct_key)

        assert vault.verify_admin_key(correct_key) is True
        assert vault.verify_admin_key("WRONG-KEY") is False
        assert vault.verify_admin_key("") is False
