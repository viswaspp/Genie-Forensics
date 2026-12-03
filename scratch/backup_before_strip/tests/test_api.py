import os
import io
import json
from pathlib import Path
import pytest
import torch
from PIL import Image
from starlette.testclient import TestClient

from genie.model import Detector


@pytest.fixture
def api_environment(tmp_path, monkeypatch):
    token = "a" * 32
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    checkpoint_dir = tmp_path / "ckpt"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "model.pt"

    # Save mock checkpoint
    model = Detector(branch="spatial", families=["MockFamily"])
    state = {
        "format": "genie-v2",
        "weights": model.state_dict(),
        "config": {
            "size": 32,
            "max_video_frames": 2,
            "max_audio_seconds": 2,
            "sample_rate": 16000,
            "batch_size": 2,
            "epochs": 1,
            "learning_rate": 0.001,
            "seed": 42,
            "threshold": 0.5,
            "branch": "spatial",
            "dataset_version": "api-fixture-v1"
        },
        "families": ["MockFamily"],
        "supported_modalities": ["image"],
        "dataset_manifest_sha256": "0" * 64,
        "epoch": 1,
        "torch_version": str(torch.__version__)
    }
    torch.save(state, checkpoint_path)

    monkeypatch.setenv("GENIE_API_TOKEN", token)
    monkeypatch.setenv("GENIE_WORK", str(work_dir))
    monkeypatch.setenv("GENIE_CHECKPOINT", str(checkpoint_path))

    # Re-import or patch module globals
    from genie import api
    api.TOKEN = token
    api.ROOT = work_dir
    api.CHECKPOINT = str(checkpoint_path)

    client = TestClient(api.app)
    return client, token, work_dir, checkpoint_path


def test_health_endpoint(api_environment):
    client, token, _, _ = api_environment
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "research_service"
    assert data["model_configured"] is True


def test_unauthorized_analysis(api_environment):
    client, _, _, _ = api_environment
    # Request without token
    response = client.get("/analyses")
    assert response.status_code == 401


def test_unsupported_media_upload(api_environment):
    client, token, _, _ = api_environment
    headers = {"Authorization": f"Bearer {token}"}
    files = {"file": ("document.pdf", io.BytesIO(b"%PDF-1.4 test"), "application/pdf")}
    response = client.post("/analyses", headers=headers, files=files)
    assert response.status_code == 415


def test_analysis_submission_and_retrieval(api_environment):
    client, token, work_dir, _ = api_environment
    headers = {"Authorization": f"Bearer {token}"}

    # Generate synthetic image in memory
    buf = io.BytesIO()
    Image.new("RGB", (48, 48), (200, 50, 50)).save(buf, format="PNG")
    buf.seek(0)

    files = {"file": ("test_evidence.png", buf, "image/png")}
    response = client.post("/analyses", headers=headers, files=files)
    assert response.status_code == 200
    result = response.json()

    assert "id" in result
    assert result["modality"] == "image"
    assert "prediction" in result
    assert "stego_score_uncalibrated" in result
    analysis_id = result["id"]

    # Verify listing analyses
    list_resp = client.get("/analyses", headers=headers)
    assert list_resp.status_code == 200
    analyses = list_resp.json()
    assert len(analyses) >= 1
    assert any(a["id"] == analysis_id for a in analyses)

    # Verify downloading report.json artifact
    art_resp = client.get(f"/analyses/{analysis_id}/report.json", headers=headers)
    assert art_resp.status_code == 200
    report_data = art_resp.json()
    assert report_data["id"] == analysis_id


def test_stego_generation_endpoint(api_environment):
    client, token, _, _ = api_environment
    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "technique": "gan",
        "message": "SECRET-TEST",
        "size": 32,
        "strength": 1.0,
        "auto_analyze": True
    }
    response = client.post("/stego/generate", headers=headers, json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "provenance" in data
    assert data["provenance"]["technique"] == "gan"
    assert "analysis" in data
    assert data["analysis"]["prediction"] in {"stego", "cover"}

    # Test preview endpoint
    token_id = data["provenance"]["id"]
    prev_resp = client.get(f"/stego/preview/{token_id}/stego", headers=headers)
    assert prev_resp.status_code == 200
    assert prev_resp.headers["content-type"] == "image/png"


def test_stego_import_endpoint(api_environment):
    client, token, _, _ = api_environment
    headers = {"Authorization": f"Bearer {token}"}

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (100, 150, 200)).save(buf, format="PNG")
    buf.seek(0)

    files = {"file": ("external_diffusion.png", buf, "image/png")}
    data = {
        "claimed_technique": "diffusion",
        "claimed_family": "StableDiffusion-v1.5",
        "notes": "Imported benchmark sample"
    }
    response = client.post("/stego/import", headers=headers, files=files, data=data)
    assert response.status_code == 200
    result = response.json()
    assert result["modality"] == "image"
    assert "import_metadata" in result
    assert result["import_metadata"]["claimed_technique"] == "diffusion"


def test_admin_vault_endpoints(api_environment):
    client, token, _, _ = api_environment
    from genie.api import ADMIN_KEY

    # Unauthorized access check
    unauth_resp = client.get("/admin/vault/status")
    assert unauth_resp.status_code == 403

    # Authenticate via admin login
    auth_resp = client.post("/admin/auth", json={"admin_key": ADMIN_KEY})
    assert auth_resp.status_code == 200
    assert auth_resp.json()["authenticated"] is True

    admin_headers = {"Authorization": f"Bearer {ADMIN_KEY}"}

    # Query vault status
    status_resp = client.get("/admin/vault/status", headers=admin_headers)
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["status"] == "OPERATIONAL_SEALED"
    assert "security_specification" in status_data
    assert "AES-256-GCM" in status_data["security_specification"]["cipher"]

    # Verify audit chain
    verify_resp = client.post("/admin/vault/verify-chain", headers=admin_headers)
    assert verify_resp.status_code == 200
    assert verify_resp.json()["valid"] is True

    # List encrypted records
    records_resp = client.get("/admin/vault/records", headers=admin_headers)
    assert records_resp.status_code == 200
    records = records_resp.json()
    assert isinstance(records, list)

    # View logs
    logs_resp = client.get("/admin/vault/logs", headers=admin_headers)
    assert logs_resp.status_code == 200
    logs = logs_resp.json()
    assert len(logs) >= 1


