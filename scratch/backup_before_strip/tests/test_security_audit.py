import json
import sqlite3
from pathlib import Path
import pytest
from PIL import Image

from genie.reporting import Audit, report_bundle
from genie.security import check_bundle


def test_audit_deletion_detection(tmp_path):
    audit_file = tmp_path / "audit.sqlite3"
    audit = Audit(audit_file)
    audit.append({"action": "entry_1"})
    audit.append({"action": "entry_2"})
    audit.append({"action": "entry_3"})

    status = audit.verify()
    assert status["valid"] is True
    assert status["verified_records"] == 3

    # Delete middle record
    with sqlite3.connect(audit_file) as conn:
        conn.execute("DELETE FROM audit WHERE id=2")
        conn.commit()

    tampered = audit.verify()
    assert tampered["valid"] is False
    assert tampered["verified_records"] == 1


def test_report_bundle_multi_explanations(tmp_path):
    # Create mock explanation image
    exp1 = tmp_path / "exp1.png"
    Image.new("RGB", (64, 64), (200, 100, 50)).save(exp1)

    report = {
        "evidence_sha256": "abcdef1234567890" * 4,
        "explanation_files": ["exp1.png"],
        "summary": "Forensic test bundle"
    }
    manifest = report_bundle(tmp_path, report)
    assert manifest["schema"] == "genie-bundle-v1"
    assert "exp1.png" in manifest["files"]
    assert "report.pdf" in manifest["files"]
    assert "report.json" in manifest["files"]

    # Verify bundle matches
    verified_manifest = check_bundle(tmp_path)
    assert verified_manifest["files"] == manifest["files"]

    # Tamper with exp1.png
    exp1.write_bytes(b"tampered_bytes")
    with pytest.raises(ValueError, match="Bundle digest mismatch"):
        check_bundle(tmp_path)
