from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from arc_depth.mono import image_texture
from arc_depth.photo_features import luma, ulap_proxy
from arc_depth.water_prior import icad_matrix


class StereoEvidenceCritic(nn.Module):
    def __init__(self, hidden_channels: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(7, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ELU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                3,
                padding=2,
                dilation=2,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ELU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        final = self.net[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, image: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        log_depth = torch.log(depth.clamp_min(1e-6))
        normalized_depth = (
            2.0
            * (
                log_depth - math.log(0.3)
            )
            / (math.log(13.0) - math.log(0.3))
            - 1.0
        ).clamp(-1.0, 1.0)
        gray = luma(image)
        texture = image_texture(image)
        ulap = ulap_proxy(image)
        ulap_scale = torch.quantile(
            ulap.float().flatten(1),
            0.95,
            dim=1,
        ).reshape(-1, 1, 1, 1).clamp_min(1e-6)
        ulap = (ulap / ulap_scale).clamp(0.0, 1.0)
        icad = icad_matrix(image).max(dim=1, keepdim=True).values
        icad_scale = torch.quantile(
            icad.float().flatten(1),
            0.95,
            dim=1,
        ).reshape(-1, 1, 1, 1).clamp_min(1e-6)
        icad = (icad / icad_scale).clamp(0.0, 1.0)
        inputs = torch.cat(
            [
                image,
                normalized_depth,
                texture.clamp(0.0, 1.0),
                ulap,
                icad,
            ],
            dim=1,
        )
        return self.net(inputs)

