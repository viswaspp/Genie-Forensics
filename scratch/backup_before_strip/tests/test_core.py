import json
import sqlite3
import torch
import pytest
from PIL import Image
from genie.model import Detector, load_model
from genie.media import image_units
from genie.reporting import Audit, report_bundle
from genie.security import check_bundle
from genie.training import metrics
from genie.explain import gradcam


@pytest.mark.parametrize("branch", ["spatial", "dual"])
def test_model_shapes_and_gradient(branch):
    model = Detector(branch, ["test-family"])
    output = model(torch.rand(2, 3, 32, 32))
    assert output["logit"].shape == (2,)
    assert output["family"].shape == (2, 1)
    output["logit"].sum().backward()
    assert model.detection.weight.grad is not None


def test_checkpoint_roundtrip(tmp_path):
    model = Detector()
    path = tmp_path / "model.pt"
    torch.save({"format": "genie-v2", "config": {"branch": "dual"},
                "families": [], "weights": model.state_dict()}, path)
    restored, _ = load_model(path)
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(model(x)["logit"], restored(x)["logit"])


def test_audit_detects_mutation(tmp_path):
    path = tmp_path / "audit.sqlite3"
    audit = Audit(path)
    audit.append({"action": "first"})
    audit.append({"action": "second"})
    assert audit.verify()["verified_records"] == 2
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE audit SET body='changed' WHERE id=1")
    assert not audit.verify()["valid"]


def test_image_input_and_cam(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (48, 48), (20, 90, 120)).save(path)
    original = path.read_bytes()
    units, regions = image_units(path, {"size": 32})
    assert units.shape == (1, 3, 32, 32)
    assert regions[0]["region"] == "center_crop"
    assert path.read_bytes() == original
    result = gradcam(Detector(), units[0], tmp_path / "heat.png")
    assert result["interpretation"] == "model_influence_not_payload_location"
    assert (tmp_path / "heat.png").is_file()


def test_report_integrity(tmp_path):
    report = {"evidence_sha256": "0" * 64, "explanation_files": []}
    report_bundle(tmp_path, report)
    assert check_bundle(tmp_path)["schema"] == "genie-bundle-v1"
    (tmp_path / "report.json").write_text(json.dumps({"changed": True}))
    with pytest.raises(ValueError, match="mismatch"):
        check_bundle(tmp_path)


def test_metrics():
    result = metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
    assert result["accuracy"] == 1
    assert result["n"] == 4
    assert result["roc_auc"] == 1
