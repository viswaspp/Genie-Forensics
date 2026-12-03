from pathlib import Path
import pytest
import torch
from PIL import Image

from genie.explain import gradcam
from genie.model import Detector


@pytest.mark.parametrize("branch", ["spatial", "dual"])
def test_gradcam_both_branches(tmp_path, branch):
    model = Detector(branch=branch)
    unit = torch.rand(3, 48, 48)
    out_file = tmp_path / f"heatmap_{branch}.png"

    info = gradcam(model, unit, out_file)
    assert out_file.is_file()
    assert info["method"] == "spatial_branch_GradCAM"
    assert info["interpretation"] == "model_influence_not_payload_location"

    # Verify saved image dimensions match unit dimensions
    with Image.open(out_file) as img:
        assert img.size == (48, 48)


def test_gradcam_zero_signal(tmp_path):
    model = Detector(branch="spatial")
    # All zeros unit
    unit = torch.zeros(3, 32, 32)
    out_file = tmp_path / "zero_heatmap.png"

    info = gradcam(model, unit, out_file)
    assert out_file.is_file()
    assert "flat_map" in info
