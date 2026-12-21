from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from arc_depth.dual_depth import DualDepthNet
from arc_depth.mono import DepthNet, disparity_to_depth
from arc_depth.photo_features import luma, ulap_proxy


MAX_DEPTH = 13.0
MIN_DEPTH = 0.3


def depth_to_disparity(
    depth: torch.Tensor,
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
) -> torch.Tensor:
    a = 1.0 / min_depth - 1.0 / max_depth
    b = 1.0 / max_depth
    return (1.0 / depth.clamp(min_depth, max_depth) - b) / a


def _normalise_map(
    value: torch.Tensor,
    lower: float = 0.95,
    eps: float = 1e-6,
) -> torch.Tensor:
    scale = torch.quantile(
        value.float().flatten(1),
        lower,
        dim=1,
    ).reshape(-1, 1, 1, 1)
    return (value / scale.clamp_min(eps)).clamp(0.0, 1.0)


def variance_features(image: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    gray = luma(image)
    local_mean = F.avg_pool2d(
        gray,
        7,
        stride=1,
        padding=3,
        count_include_pad=False,
    )
    local_var = F.avg_pool2d(
        (gray - local_mean).square(),
        7,
        stride=1,
        padding=3,
        count_include_pad=False,
    )
    texture = (local_var / 0.02).clamp(0.0, 1.0)
    log_depth = torch.log(depth.clamp_min(1e-4)) / torch.log(
        depth.new_tensor(MAX_DEPTH)
    )
    depth_dx = F.pad(
        depth[:, :, :, 1:] - depth[:, :, :, :-1],
        (0, 1, 0, 0),
    )
    depth_dy = F.pad(
        depth[:, :, 1:, :] - depth[:, :, :-1, :],
        (0, 0, 0, 1),
    )
    depth_grad = torch.sqrt(depth_dx.square() + depth_dy.square() + 1e-8)
    depth_grad = _normalise_map(depth_grad)
    ulap = _normalise_map(ulap_proxy(image))
    valid = torch.ones_like(depth)
    return torch.cat(
        [
            image,
            log_depth.clamp(0.0, 1.0),
            texture,
            depth_grad,
            ulap,
            valid,
        ],
        dim=1,
    )


class DepthVarianceHead(nn.Module):
    """Predict log depth variance from image, depth and water-prior features."""

    def __init__(
        self,
        input_channels: int = 8,
        hidden_channels: int = 16,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 3, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                3,
                padding=2,
                dilation=2,
            ),
            nn.ELU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        final = self.net[-1]
        nn.init.zeros_(final.weight)
        nn.init.constant_(final.bias, -4.0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class ProbabilisticDepthNet(nn.Module):
    def __init__(
        self,
        hidden_channels: int = 16,
        var_min: float = 1e-4,
        var_max: float = 1.0,
    ) -> None:
        super().__init__()
        self.base = DepthNet()
        self.variance_head = DepthVarianceHead(
            input_channels=8,
            hidden_channels=hidden_channels,
        )
        self.var_min = float(var_min)
        self.var_max = float(var_max)
        self.last_log_var: torch.Tensor | None = None
        self.last_variance: torch.Tensor | None = None

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        outputs = self.base(image)
        depth = disparity_to_depth(outputs[0]).clamp(MIN_DEPTH, MAX_DEPTH)
        self.last_log_var = self.variance_head(
            variance_features(image, depth)
        )
        self.last_variance = torch.exp(self.last_log_var).clamp(
            self.var_min,
            self.var_max,
        )
        return outputs

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.variance_head.parameters())

    def freeze_base(self) -> None:
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def load_hupf_depth_state(self, state: Dict[str, torch.Tensor]) -> None:
        self.base.load_state_dict(state)


class ProbabilisticFusionDepthNet(nn.Module):
    """Frozen HUPF/AGDD branches with a learned uncertainty-weighted fusion."""

    def __init__(
        self,
        zero_init_gate: bool = True,
        physical_geometry: bool = False,
        fusion_scales: tuple[int, ...] = (0, 1, 2, 3),
        style_gate: bool = False,
        hidden_channels: int = 16,
        var_min: float = 1e-4,
        var_max: float = 1.0,
    ) -> None:
        super().__init__()
        self.hupf = DepthNet()
        self.agdd = DualDepthNet(
            zero_init_gate=zero_init_gate,
            physical_geometry=physical_geometry,
            fusion_scales=fusion_scales,
            style_gate=style_gate,
        )
        self.var_hupf = DepthVarianceHead(8, hidden_channels)
        self.var_agdd = DepthVarianceHead(8, hidden_channels)
        self.gate = nn.Sequential(
            nn.Conv2d(7, hidden_channels, 3, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -4.0)
        self.var_min = float(var_min)
        self.var_max = float(var_max)
        self.last_log_var: torch.Tensor | None = None
        self.last_variance: torch.Tensor | None = None
        self.last_gate: torch.Tensor | None = None
        self.last_hupf_depth: torch.Tensor | None = None
        self.last_agdd_depth: torch.Tensor | None = None

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        hupf_outputs = self.hupf(image)
        agdd_outputs = self.agdd(image)
        depth_h = disparity_to_depth(hupf_outputs[0]).clamp(
            MIN_DEPTH,
            MAX_DEPTH,
        )
        depth_a = disparity_to_depth(agdd_outputs[0]).clamp(
            MIN_DEPTH,
            MAX_DEPTH,
        )
        log_var_h = self.var_hupf(variance_features(image, depth_h))
        log_var_a = self.var_agdd(variance_features(image, depth_a))
        var_h = torch.exp(log_var_h).clamp(self.var_min, self.var_max)
        var_a = torch.exp(log_var_a).clamp(self.var_min, self.var_max)
        gate_input = torch.cat(
            [
                image,
                torch.log(depth_h.clamp_min(1e-6)) / torch.log(
                    image.new_tensor(MAX_DEPTH)
                ),
                torch.log(depth_a.clamp_min(1e-6)) / torch.log(
                    image.new_tensor(MAX_DEPTH)
                ),
                _normalise_map(torch.abs(depth_h - depth_a)),
                _normalise_map(ulap_proxy(image)),
            ],
            dim=1,
        )
        gate = torch.sigmoid(self.gate(gate_input))
        log_depth = (
            (1.0 - gate) * torch.log(depth_h.clamp_min(1e-6))
            + gate * torch.log(depth_a.clamp_min(1e-6))
        )
        depth = torch.exp(log_depth).clamp(MIN_DEPTH, MAX_DEPTH)
        variance = (
            (1.0 - gate).square() * var_h
            + gate.square() * var_a
        ).clamp(self.var_min, self.var_max)
        self.last_log_var = torch.log(variance.clamp_min(1e-8))
        self.last_variance = variance
        self.last_gate = gate
        self.last_hupf_depth = depth_h
        self.last_agdd_depth = depth_a
        return [depth_to_disparity(depth), *hupf_outputs[1:]]

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [
            *self.var_hupf.parameters(),
            *self.var_agdd.parameters(),
            *self.gate.parameters(),
        ]

    def freeze_branches(self) -> None:
        for parameter in self.hupf.parameters():
            parameter.requires_grad_(False)
        for parameter in self.agdd.parameters():
            parameter.requires_grad_(False)

    def load_hupf_depth_state(self, state: Dict[str, torch.Tensor]) -> None:
        self.hupf.load_state_dict(state)

    def load_agdd_depth_state(self, state: Dict[str, torch.Tensor]) -> None:
        self.agdd.load_state_dict(state)
