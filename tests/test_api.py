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

    from genie import api
    api.TOKEN = token
    api.ROOT = work_dir
    api.CHECKPOINT = str(checkpoint_path)
    api.admin_vault = None

    with TestClient(api.app) as client:
        yield client, token, work_dir, checkpoint_path

    api.admin_vault = None


def test_health_endpoint(api_environment):
    client, token, _, _ = api_environment
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "research_service"
    assert data["model_configured"] is True


def test_unauthorized_analysis(api_environment):
    client, _, _, _ = api_environment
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

    list_resp = client.get("/analyses", headers=headers)
    assert list_resp.status_code == 200
    analyses = list_resp.json()
    assert len(analyses) >= 1
    assert any(a["id"] == analysis_id for a in analyses)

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

    unauth_resp = client.get("/admin/vault/status")
    assert unauth_resp.status_code == 403

    auth_resp = client.post("/admin/auth", json={"admin_key": ADMIN_KEY})
    assert auth_resp.status_code == 200
    assert auth_resp.json()["authenticated"] is True
    assert "session_token" not in auth_resp.json()

    admin_headers = {"Authorization": f"Bearer {ADMIN_KEY}"}

    status_resp = client.get("/admin/vault/status", headers=admin_headers)
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["status"] == "OPERATIONAL_SEALED"
    assert "security_specification" in status_data
    assert "AES-256-GCM" in status_data["security_specification"]["cipher"]

    verify_resp = client.post("/admin/vault/verify-chain", headers=admin_headers)
    assert verify_resp.status_code == 200
    assert verify_resp.json()["valid"] is True

    records_resp = client.get("/admin/vault/records", headers=admin_headers)
    assert records_resp.status_code == 200
    records = records_resp.json()
    assert isinstance(records, list)

    logs_resp = client.get("/admin/vault/logs", headers=admin_headers)
    assert logs_resp.status_code == 200
    logs = logs_resp.json()
    assert len(logs) >= 1


def test_stego_generate_json_contract_and_validation(api_environment):
    client, token, _, _ = api_environment
    headers = {"Authorization": f"Bearer {token}"}

    # Valid JSON request with auto_analyze=False
    resp = client.post(
        "/stego/generate",
        headers=headers,
        json={
            "technique": "diffusion",
            "message": "JSON-CONTRACT",
            "size": 32,
            "strength": 0.8,
            "auto_analyze": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["provenance"]["technique"] == "diffusion"
    assert data["analysis"] is None

    # Invalid JSON / validation error returns 422
    bad_resp = client.post(
        "/stego/generate",
        headers=headers,
        json={"technique": "gan", "size": 9999},
    )
    assert bad_resp.status_code == 422

    # Invalid raw JSON body returns 422
    malformed = client.post(
        "/stego/generate",
        headers={**headers, "Content-Type": "application/json"},
        content=b"{not-valid-json",
    )
    assert malformed.status_code == 422


def test_stego_import_oversized_upload_returns_413(api_environment, monkeypatch):
    client, token, _, _ = api_environment
    from genie import api

    monkeypatch.setattr(api, "LIMIT", 64)
    headers = {"Authorization": f"Bearer {token}"}

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(buf, format="PNG")
    buf.seek(0)
    assert len(buf.getvalue()) > 64

    files = {"file": ("oversized.png", buf, "image/png")}
    resp = client.post("/stego/import", headers=headers, files=files)
    assert resp.status_code == 413


def test_concurrency_lock_returns_429(api_environment, monkeypatch):
    client, token, _, _ = api_environment
    from genie import api

    monkeypatch.setattr(api.lock, "locked", lambda: True)
    headers = {"Authorization": f"Bearer {token}"}

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    resp_analyses = client.post(
        "/analyses",
        headers=headers,
        files={"file": ("busy.png", io.BytesIO(png_bytes), "image/png")},
    )
    assert resp_analyses.status_code == 429

    resp_import = client.post(
        "/stego/import",
        headers=headers,
        files={"file": ("busy.png", io.BytesIO(png_bytes), "image/png")},
    )
    assert resp_import.status_code == 429

    resp_gen = client.post(
        "/stego/generate",
        headers=headers,
        json={"technique": "gan", "size": 32, "auto_analyze": True},
    )
    assert resp_gen.status_code == 429


def test_generic_500_hides_raw_exception(api_environment, monkeypatch):
    client, token, _, _ = api_environment
    from genie import api

    secret_err = "INTERNAL-SENSITIVE-TRACEBACK-PATH-XYZ"

    def _boom(*args, **kwargs):
        raise RuntimeError(secret_err)

    monkeypatch.setattr(api, "analyze", _boom)
    headers = {"Authorization": f"Bearer {token}"}

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    r1 = client.post(
        "/analyses",
        headers=headers,
        files={"file": ("err.png", io.BytesIO(png_bytes), "image/png")},
    )
    assert r1.status_code == 500
    assert secret_err not in r1.text
    assert "Traceback" not in r1.text

    r2 = client.post(
        "/stego/import",
        headers=headers,
        files={"file": ("err.png", io.BytesIO(png_bytes), "image/png")},
    )
    assert r2.status_code == 500
    assert secret_err not in r2.text
    assert "Traceback" not in r2.text

    r3 = client.post(
        "/stego/generate",
        headers=headers,
        json={"technique": "gan", "size": 32, "auto_analyze": True},
    )
    assert r3.status_code == 500
    assert secret_err not in r3.text
    assert "Traceback" not in r3.text


