"""
GENIE-Forensics — Step 2: Dual-Branch Neural Detection Core
Defines the spatial/frequency Branch, Detector network with SRNet high-pass filtering, and checkpoint loader.
"""

import torch
from torch import nn


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1), nn.ReLU()
        )

    def forward(self, x):
        return self.layers(x)


class Detector(nn.Module):
    """
    Dual-branch neural detection core fusing spatial and frequency domains.
    Supports both standard 3x3 Laplacian and reference SRNet 5x5 high-pass filters.
    """
    SRNET_5X5 = torch.tensor([
        [-1.,  2., -2.,  2., -1.],
        [ 2., -6.,  8., -6.,  2.],
        [-2.,  8.,-12.,  8., -2.],
        [ 2., -6.,  8., -6.,  2.],
        [-1.,  2., -2.,  2., -1.]
    ], dtype=torch.float32) / 12.0

    LAPLACIAN_3X3 = torch.tensor([
        [ 0., -1.,  0.],
        [-1.,  4., -1.],
        [ 0., -1.,  0.]
    ], dtype=torch.float32)

    def __init__(self, branch="dual", families=None, filter_type="laplacian_3x3"):
        super().__init__()
        if branch not in {"spatial", "dual"}:
            raise ValueError("Unknown branch")
        self.branch = branch
        self.families = families or []
        self.spatial = Branch()
        self.frequency = Branch() if branch == "dual" else None
        self.pool = nn.AdaptiveAvgPool2d(1)
        dimensions = 192 if self.frequency is not None else 96
        self.detection = nn.Linear(dimensions, 1)
        self.attribution = nn.Linear(dimensions, len(self.families)) if self.families else None
        
        if filter_type == "srnet_5x5":
            kernel = self.SRNET_5X5
            self.filter_padding = 2
        else:
            kernel = self.LAPLACIAN_3X3
            self.filter_padding = 1
            
        self.register_buffer("kernel", kernel[None, None].repeat(3, 1, 1, 1))

    def forward(self, x):
        padding = self.kernel.shape[-1] // 2
        residual = nn.functional.conv2d(x, self.kernel, padding=padding, groups=3)
        spatial = self.spatial(residual)
        features = [self.pool(spatial).flatten(1)]
        if self.frequency is not None:
            spectrum = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))
            spectrum = torch.log1p(torch.abs(spectrum))
            features.append(self.pool(self.frequency(spectrum)).flatten(1))
        fused = torch.cat(features, dim=1)
        return {
            "logit": self.detection(fused).squeeze(1),
            "family": self.attribution(fused) if self.attribution is not None else None,
            "spatial_features": spatial
        }


def load_model(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != "genie-v2":
        raise ValueError("Unsupported checkpoint; v0.1 checkpoints are not compatible")
    
    k_weights = state["weights"].get("kernel")
    filter_type = "srnet_5x5" if (k_weights is not None and k_weights.shape[-1] == 5) else "laplacian_3x3"
    
    model = Detector(state["config"]["branch"], state["families"], filter_type=filter_type)
    model.load_state_dict(state["weights"], strict=True)
    return model.to(device).eval(), state
