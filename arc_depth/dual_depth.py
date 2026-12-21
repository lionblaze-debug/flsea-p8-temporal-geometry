from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from arc_depth.mono import (
    DepthDecoder,
    DepthNet,
    ResNetEncoder,
    disparity_to_depth,
)
from arc_depth.photo_features import luma, ulap_proxy
from arc_depth.water_prior import icad_matrix


def geometry_channels(
    image: torch.Tensor,
    physical: bool = False,
    preprocess_mode: str = "legacy",
) -> torch.Tensor:
    gray = image.mean(dim=1, keepdim=True)
    mean = F.avg_pool2d(gray, 5, stride=1, padding=2, count_include_pad=False)
    variance = F.avg_pool2d(
        (gray - mean).square(),
        5,
        stride=1,
        padding=2,
        count_include_pad=False,
    )
    standardized = (gray - mean) / torch.sqrt(variance + 1e-6)
    if preprocess_mode == "robust":
        local_contrast = (
            torch.tanh(standardized)
            * (gray > 0.02).to(gray.dtype)
            * (gray < 0.98).to(gray.dtype)
        ).detach()
    else:
        local_contrast = torch.sigmoid(standardized).detach()

    ulap = ulap_proxy(image)
    if preprocess_mode == "robust":
        ulap = torch.log1p(ulap)
    u_scale = torch.quantile(
        ulap.float().flatten(1), 0.95, dim=1
    ).reshape(-1, 1, 1, 1).clamp_min(1e-6)
    ulap_norm = (ulap / u_scale).clamp(0.0, 1.0).detach()

    icad = icad_matrix(image).max(dim=1, keepdim=True).values
    if preprocess_mode == "robust":
        icad = torch.log1p(icad)
        saturation = (image.max(dim=1, keepdim=True).values >= 0.995)
        icad = icad * (1.0 - saturation.to(icad.dtype))
    icad_scale = torch.quantile(
        icad.float().flatten(1), 0.95, dim=1
    ).reshape(-1, 1, 1, 1).clamp_min(1e-6)
    icad_norm = (icad / icad_scale).clamp(0.0, 1.0).detach()
    if physical:
        combo = torch.sqrt((ulap_norm * icad_norm).clamp_min(0.0))
        return torch.cat([ulap_norm, icad_norm, combo], dim=1)
    return torch.cat([local_contrast, ulap_norm, icad_norm], dim=1)


class GatedFusion(nn.Module):
    def __init__(
        self,
        channels: int,
        zero_init: bool = False,
        style_gate: bool = False,
        style_dim: int = 6,
    ) -> None:
        super().__init__()
        self.zero_init = zero_init
        self.style_gate = style_gate
        self.gate = nn.Conv2d(channels * 2, channels, 1)
        if zero_init:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        if style_gate:
            self.style = nn.Linear(style_dim, channels)
            nn.init.zeros_(self.style.weight)
            nn.init.zeros_(self.style.bias)

    def forward(
        self,
        appearance: torch.Tensor,
        geometry: torch.Tensor,
        style: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gate_input = torch.cat([appearance, geometry], dim=1)
        gate_value = self.gate(gate_input)
        if self.style_gate and style is not None:
            gate_value = gate_value + self.style(style)[..., None, None]
        if self.zero_init:
            return appearance + torch.tanh(gate_value) * geometry
        return appearance + torch.sigmoid(gate_value) * geometry


class DualDepthNet(nn.Module):
    """Appearance-geometry dual encoder with gated multi-scale fusion."""

    def __init__(
        self,
        zero_init_gate: bool = False,
        physical_geometry: bool = False,
        fusion_scales: tuple[int, ...] = (0, 1, 2, 3),
        style_gate: bool = False,
        geometry_preprocess_mode: str = "legacy",
        geometry_channel_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.physical_geometry = physical_geometry
        self.style_gate = style_gate
        self.geometry_preprocess_mode = geometry_preprocess_mode
        self.geometry_channel_dropout = float(geometry_channel_dropout)
        self.fusion_scales = tuple(sorted(set(fusion_scales)))
        self.appearance = ResNetEncoder()
        self.geometry = ResNetEncoder()
        self.fusion = nn.ModuleList(
            [
                GatedFusion(64, zero_init_gate, style_gate),
                GatedFusion(128, zero_init_gate, style_gate),
                GatedFusion(256, zero_init_gate, style_gate),
                GatedFusion(512, zero_init_gate, style_gate),
            ]
        )
        self.decoder = DepthDecoder()

    def forward(self, image: torch.Tensor) -> List[torch.Tensor]:
        appearance = self.appearance(image)
        geometry_image = geometry_channels(
            image,
            physical=self.physical_geometry,
            preprocess_mode=self.geometry_preprocess_mode,
        )
        if self.training and self.geometry_channel_dropout > 0:
            keep = (
                torch.rand(
                    image.shape[0],
                    geometry_image.shape[1],
                    1,
                    1,
                    device=image.device,
                )
                >= self.geometry_channel_dropout
            ).to(image.dtype)
            geometry_image = geometry_image * keep
        geometry = self.geometry(geometry_image)
        style = None
        if self.style_gate:
            style_mean = geometry_image.mean(dim=(2, 3))
            style_var = (
                geometry_image.square().mean(dim=(2, 3))
                - style_mean.square()
            )
            style = torch.cat([style_mean, style_var], dim=1)
        fused = [
            fusion(a, g, style) if scale in self.fusion_scales else a
            for scale, (fusion, a, g) in enumerate(
                zip(self.fusion, appearance, geometry)
            )
        ]
        return self.decoder(fused)

    def load_hupf_depth_state(self, state: dict[str, torch.Tensor]) -> None:
        appearance = {
            key[len("encoder.") :]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
        geometry = {
            key[len("encoder.") :]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
        decoder = {
            key[len("decoder.") :]: value
            for key, value in state.items()
            if key.startswith("decoder.")
        }
        self.appearance.load_state_dict(appearance)
        self.geometry.load_state_dict(geometry)
        self.decoder.load_state_dict(decoder)


class ResidualDepthNet(nn.Module):
    """Frozen HUPF depth base with a bounded geometry residual head."""

    def __init__(
        self,
        physical_geometry: bool = False,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.physical_geometry = physical_geometry
        self.residual_scale = float(residual_scale)
        self.base = DepthNet()
        self.geometry = ResNetEncoder()
        self.geometry_decoder = DepthDecoder()
        self.residual_gate = nn.Parameter(torch.zeros(4))
        for parameter in self.base.parameters():
            parameter.requires_grad = False

    def forward(self, image: torch.Tensor) -> List[torch.Tensor]:
        base_outputs = self.base(image)
        geometry_outputs = self.geometry_decoder(
            self.geometry(
                geometry_channels(image, physical=self.physical_geometry)
            )
        )
        residuals = []
        for scale, (base, geometry) in enumerate(
            zip(base_outputs, geometry_outputs)
        ):
            delta = geometry - base
            residuals.append(base + self.residual_scale * torch.tanh(
                self.residual_gate[scale]
            ) * delta)
        return residuals

    def train(self, mode: bool = True) -> "ResidualDepthNet":
        super().train(mode)
        self.base.eval()
        return self

    def load_hupf_depth_state(self, state: dict[str, torch.Tensor]) -> None:
        base_encoder = {
            key[len("encoder.") :]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
        base_decoder = {
            key[len("decoder.") :]: value
            for key, value in state.items()
            if key.startswith("decoder.")
        }
        self.base.encoder.load_state_dict(base_encoder)
        self.base.decoder.load_state_dict(base_decoder)
        self.geometry.load_state_dict(base_encoder)
        self.geometry_decoder.load_state_dict(base_decoder)


class LowFrequencyResidualDepthNet(nn.Module):
    """Frozen depth base with a smooth, bounded log-depth correction."""

    def __init__(
        self,
        residual_bound: float = 0.2,
        hidden_channels: int = 16,
    ) -> None:
        super().__init__()
        self.residual_bound = float(residual_bound)
        self.base = DepthNet()
        self.residual_head = nn.Sequential(
            nn.Conv2d(4, hidden_channels, 3, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        final = self.residual_head[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _depth_to_disparity(
        depth: torch.Tensor,
        min_depth: float = 0.3,
        max_depth: float = 13.0,
    ) -> torch.Tensor:
        scale = 1.0 / min_depth - 1.0 / max_depth
        offset = 1.0 / max_depth
        return (
            1.0 / depth.clamp(min_depth, max_depth) - offset
        ) / scale

    def forward(self, image: torch.Tensor) -> List[torch.Tensor]:
        base_outputs = self.base(image)
        depth = disparity_to_depth(base_outputs[0]).clamp(0.3, 13.0)
        target_size = (
            max(image.shape[-2] // 8, 1),
            max(image.shape[-1] // 8, 1),
        )
        low_image = F.adaptive_avg_pool2d(image, target_size)
        low_features = torch.cat(
            [
                geometry_channels(low_image, physical=True),
                luma(low_image),
            ],
            dim=1,
        )
        residual = torch.tanh(self.residual_head(low_features))
        residual = F.interpolate(
            residual,
            size=depth.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        residual = F.avg_pool2d(
            residual,
            7,
            stride=1,
            padding=3,
            count_include_pad=False,
        )
        corrected = depth * torch.exp(self.residual_bound * residual)
        return [self._depth_to_disparity(corrected), *base_outputs[1:]]

    def train(self, mode: bool = True) -> "LowFrequencyResidualDepthNet":
        super().train(mode)
        self.base.eval()
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.residual_head.parameters())

    def load_base_depth_state(self, state: dict[str, torch.Tensor]) -> None:
        self.base.load_state_dict(state)


class DynamicRangeDepthNet(nn.Module):
    """Frozen HUPF with a zero-initialized image-conditioned disparity shift."""

    def __init__(self) -> None:
        super().__init__()
        self.base = DepthNet()
        self.style_head = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.style_head[-1].weight)
        nn.init.zeros_(self.style_head[-1].bias)
        for parameter in self.base.parameters():
            parameter.requires_grad = False

    def forward(self, image: torch.Tensor) -> List[torch.Tensor]:
        base_outputs = self.base(image)
        geometry_image = geometry_channels(image)
        style_mean = geometry_image.mean(dim=(2, 3))
        style_var = (
            geometry_image.square().mean(dim=(2, 3))
            - style_mean.square()
        )
        offset = self.style_head(torch.cat([style_mean, style_var], dim=1))
        adjusted = []
        for base_output in base_outputs:
            logit = torch.logit(base_output.clamp(1e-6, 1.0 - 1e-6))
            adjusted.append(
                torch.sigmoid(logit + offset.reshape(-1, 1, 1, 1))
            )
        return adjusted

    def load_hupf_depth_state(self, state: dict[str, torch.Tensor]) -> None:
        self.base.load_state_dict(state)


class PhysicsAdaptiveFusionDepthNet(nn.Module):
    """Frozen HUPF with conditional AGDD and local physics residuals."""

    def __init__(
        self,
        physical_geometry: bool = True,
        fusion_scales: tuple[int, ...] = (0, 1, 2, 3),
    ) -> None:
        super().__init__()
        self.physical_geometry = physical_geometry
        self.fusion_scales = tuple(sorted(set(fusion_scales)))
        self.base = DepthNet()
        self.geometry = ResNetEncoder()
        self.geometry_decoder = DepthDecoder()
        self.fusion = nn.ModuleList(
            [
                GatedFusion(64, zero_init=True, style_gate=False),
                GatedFusion(128, zero_init=True, style_gate=False),
                GatedFusion(256, zero_init=True, style_gate=False),
                GatedFusion(512, zero_init=True, style_gate=False),
            ]
        )
        self.local_head = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.zeros_(self.local_head[-1].weight)
        nn.init.zeros_(self.local_head[-1].bias)
        self.style_head = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(self.style_head[-1].weight)
        nn.init.constant_(self.style_head[-1].bias, -5.0)
        self.anchor_head = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )
        nn.init.zeros_(self.anchor_head[-1].weight)
        nn.init.zeros_(self.anchor_head[-1].bias)
        for parameter in self.base.parameters():
            parameter.requires_grad = False

    def train(self, mode: bool = True) -> "PhysicsAdaptiveFusionDepthNet":
        super().train(mode)
        self.base.eval()
        return self

    @staticmethod
    def _depth_to_disparity(
        depth: torch.Tensor,
        min_depth: float = 0.3,
        max_depth: float = 13.0,
    ) -> torch.Tensor:
        a = 1.0 / min_depth - 1.0 / max_depth
        b = 1.0 / max_depth
        return (1.0 / depth.clamp(min_depth, max_depth) - b) / a

    def _branch_gates_from_physics(self, physics: torch.Tensor) -> torch.Tensor:
        style_mean = physics.mean(dim=(2, 3))
        style_var = physics.square().mean(dim=(2, 3)) - style_mean.square()
        style = torch.cat([style_mean, style_var], dim=1)
        return torch.sigmoid(self.style_head(style))

    def branch_gates(self, image: torch.Tensor) -> torch.Tensor:
        physics = geometry_channels(image, physical=self.physical_geometry)
        return self._branch_gates_from_physics(physics)

    def forward(self, image: torch.Tensor) -> List[torch.Tensor]:
        with torch.no_grad():
            appearance = self.base.encoder(image)
            base_outputs = self.base.decoder(appearance)

        physics = geometry_channels(image, physical=self.physical_geometry)
        geometry = self.geometry(physics)
        branch_gates = self._branch_gates_from_physics(physics)
        g_agdd = branch_gates[:, 0].reshape(-1, 1, 1, 1)
        g_local = branch_gates[:, 1].reshape(-1, 1, 1, 1)

        fused = [
            fusion(a, g)
            if scale in self.fusion_scales
            else a
            for scale, (fusion, a, g) in enumerate(
                zip(self.fusion, appearance, geometry)
            )
        ]
        agdd_outputs = self.geometry_decoder(fused)
        base_depth = disparity_to_depth(base_outputs[0])
        agdd_depth = disparity_to_depth(agdd_outputs[0])
        local_residual = 0.5 * torch.tanh(self.local_head(physics))
        log_depth = (
            torch.log(base_depth.clamp_min(1e-6))
            + g_agdd * (
                torch.log(agdd_depth.clamp_min(1e-6))
                - torch.log(base_depth.clamp_min(1e-6))
            )
            + g_local * local_residual
        )
        final_disparity = self._depth_to_disparity(torch.exp(log_depth))
        return [final_disparity, *base_outputs[1:]]

    def anchor_loss(self, image: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        physics = geometry_channels(image, physical=True)
        ulap = physics[:, 0:1].clamp_min(1e-6)
        style_mean = physics.mean(dim=(2, 3))
        style_var = physics.square().mean(dim=(2, 3)) - style_mean.square()
        coefficients = self.anchor_head(torch.cat([style_mean, style_var], dim=1))
        alpha = torch.nn.functional.softplus(coefficients[:, 0]).reshape(
            -1, 1, 1, 1
        )
        beta = coefficients[:, 1].reshape(-1, 1, 1, 1)
        anchor = alpha * torch.log(ulap) + beta
        gray = image.mean(dim=1, keepdim=True)
        mask = (
            (physics[:, 0:1] > 0.01)
            & (gray > 0.03)
            & (image.max(dim=1, keepdim=True).values < 0.98)
        ).float()
        log_depth = torch.log(depth.clamp_min(1e-6))
        valid_count = mask.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1.0)
        centered_depth = (
            log_depth
            - (log_depth * mask).sum(dim=(1, 2, 3), keepdim=True) / valid_count
        )
        centered_anchor = (
            anchor
            - (anchor * mask).sum(dim=(1, 2, 3), keepdim=True) / valid_count
        )
        return (
            torch.abs(centered_depth - centered_anchor) * mask
        ).sum() / valid_count.sum()

    def load_hupf_depth_state(self, state: dict[str, torch.Tensor]) -> None:
        encoder = {
            key[len("encoder.") :]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
        decoder = {
            key[len("decoder.") :]: value
            for key, value in state.items()
            if key.startswith("decoder.")
        }
        self.base.encoder.load_state_dict(encoder)
        self.base.decoder.load_state_dict(decoder)
        self.geometry.load_state_dict(encoder)
        self.geometry_decoder.load_state_dict(decoder)


class PhysicsResidualDepthNet(nn.Module):
    """Frozen HUPF with a local physics-guided log-depth residual."""

    def __init__(self) -> None:
        super().__init__()
        self.base = DepthNet()
        self.residual_head = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        self.anchor_head = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )
        nn.init.zeros_(self.anchor_head[-1].weight)
        nn.init.zeros_(self.anchor_head[-1].bias)
        for parameter in self.base.parameters():
            parameter.requires_grad = False

    def forward(self, image: torch.Tensor) -> List[torch.Tensor]:
        base_outputs = self.base(image)
        physics = geometry_channels(image, physical=True)
        residual = 0.5 * torch.tanh(self.residual_head(physics))
        base_depth = disparity_to_depth(base_outputs[0])
        adjusted_depth = base_depth * torch.exp(residual)
        min_depth = 0.3
        max_depth = 13.0
        a = 1.0 / min_depth - 1.0 / max_depth
        b = 1.0 / max_depth
        adjusted_disp = (1.0 / adjusted_depth - b) / a
        return [adjusted_disp, *base_outputs[1:]]

    def anchor_loss(self, image: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        physics = geometry_channels(image, physical=True)
        ulap = physics[:, 0:1].clamp_min(1e-6)
        style_mean = physics.mean(dim=(2, 3))
        style_var = physics.square().mean(dim=(2, 3)) - style_mean.square()
        coefficients = self.anchor_head(torch.cat([style_mean, style_var], dim=1))
        alpha = torch.nn.functional.softplus(coefficients[:, 0]).reshape(
            -1, 1, 1, 1
        )
        beta = coefficients[:, 1].reshape(-1, 1, 1, 1)
        anchor = alpha * torch.log(ulap) + beta
        gray = image.mean(dim=1, keepdim=True)
        mask = (
            (physics[:, 0:1] > 0.01)
            & (gray > 0.03)
            & (image.max(dim=1, keepdim=True).values < 0.98)
        ).float()
        log_depth = torch.log(depth.clamp_min(1e-6))
        valid_count = mask.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1.0)
        centered_depth = (log_depth - (log_depth * mask).sum(
            dim=(1, 2, 3), keepdim=True
        ) / valid_count)
        centered_anchor = (anchor - (anchor * mask).sum(
            dim=(1, 2, 3), keepdim=True
        ) / valid_count)
        return (
            torch.abs(centered_depth - centered_anchor) * mask
        ).sum() / valid_count.sum()

    def load_hupf_depth_state(self, state: dict[str, torch.Tensor]) -> None:
        self.base.load_state_dict(state)
