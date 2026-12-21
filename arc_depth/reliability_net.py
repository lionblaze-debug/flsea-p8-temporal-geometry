from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReliabilityNet(nn.Module):
    def __init__(self, in_channels: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            nn.Conv2d(32, 3, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class PatchTransformerReliabilityNet(nn.Module):
    """Window-local patch transformer with a convolutional boundary refinement."""

    def __init__(
        self,
        in_channels: int = 9,
        embed_dim: int = 64,
        patch_size: int = 8,
        window_size: int = 64,
        depth: int = 2,
        heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if window_size % patch_size:
            raise ValueError("window_size must be divisible by patch_size")
        self.patch_size = patch_size
        self.window_size = window_size
        self.tokens_per_side = window_size // patch_size
        token_count = self.tokens_per_side**2
        self.patch_embed = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.position = nn.Parameter(
            torch.zeros(1, token_count, embed_dim)
        )
        nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.output_norm = nn.LayerNorm(embed_dim)
        patch_pixels = patch_size * patch_size * 3
        self.to_patch = nn.Linear(embed_dim, patch_pixels)
        self.refine = nn.Sequential(
            nn.Conv2d(in_channels + 3, 32, 3, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(32, 3, 1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def _to_windows(self, value: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = value.shape
        size = self.window_size
        return (
            value.reshape(
                batch,
                channels,
                height // size,
                size,
                width // size,
                size,
            )
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(-1, channels, size, size)
        )

    def _from_windows(
        self,
        value: torch.Tensor,
        batch: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        size = self.window_size
        return (
            value.reshape(
                batch,
                height // size,
                width // size,
                3,
                size,
                size,
            )
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(batch, 3, height, width)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, _, height, width = inputs.shape
        size = self.window_size
        pad_h = (-height) % size
        pad_w = (-width) % size
        padded = F.pad(inputs, (0, pad_w, 0, pad_h))
        windows = self._to_windows(padded)
        tokens = self.patch_embed(windows)
        tokens = tokens.flatten(2).transpose(1, 2)
        tokens = tokens + self.position
        tokens = self.encoder(tokens)
        tokens = self.output_norm(tokens)
        patch_size = self.patch_size
        patch_values = self.to_patch(tokens)
        patch_values = patch_values.reshape(
            -1,
            self.tokens_per_side,
            self.tokens_per_side,
            3,
            patch_size,
            patch_size,
        )
        patch_values = patch_values.permute(0, 3, 1, 4, 2, 5)
        patch_values = patch_values.reshape(
            -1,
            3,
            size,
            size,
        )
        patch_values = self._from_windows(
            patch_values,
            inputs.shape[0],
            padded.shape[2],
            padded.shape[3],
        )
        refined = patch_values + self.refine(
            torch.cat([padded, patch_values], dim=1)
        )
        return refined[:, :, :height, :width]


class TemporalStateReliabilityNet(nn.Module):
    """Lightweight gated diagonal state-space screen over source observations."""

    def __init__(
        self,
        in_channels: int = 9,
        hidden_channels: int = 24,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.ELU(inplace=True),
        )
        self.update_gate = nn.Conv2d(
            hidden_channels * 2, hidden_channels, 3, padding=1
        )
        self.reset_gate = nn.Conv2d(
            hidden_channels * 2, hidden_channels, 3, padding=1
        )
        self.candidate = nn.Conv2d(
            hidden_channels * 2, hidden_channels, 3, padding=1
        )
        self.output = nn.Sequential(
            nn.Conv2d(hidden_channels * 2, hidden_channels, 3, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(hidden_channels, 3, 1),
        )

    def forward(self, sequence_inputs: torch.Tensor) -> torch.Tensor:
        batch, steps, _, height, width = sequence_inputs.shape
        state = sequence_inputs.new_zeros(
            batch,
            self.update_gate.out_channels,
            height,
            width,
        )
        encoded = []
        for step in range(steps):
            value = self.input_projection(sequence_inputs[:, step])
            joined = torch.cat([value, state], dim=1)
            update = torch.sigmoid(self.update_gate(joined))
            reset = torch.sigmoid(self.reset_gate(joined))
            proposal = torch.tanh(
                self.candidate(torch.cat([value, reset * state], dim=1))
            )
            state = update * state + (1.0 - update) * proposal
            encoded.append(state)
        summary = torch.stack(encoded, dim=1).mean(dim=1)
        return self.output(torch.cat([state, summary], dim=1))


def build_reliability_head(
    arch: str,
    in_channels: int = 9,
    transformer_embed_dim: int = 64,
    patch_size: int = 8,
    window_size: int = 64,
    transformer_depth: int = 2,
    transformer_heads: int = 4,
    temporal_hidden_channels: int = 24,
) -> nn.Module:
    if arch == "mlp":
        return ReliabilityNet(in_channels)
    if arch == "block_transformer":
        return PatchTransformerReliabilityNet(
            in_channels=in_channels,
            embed_dim=transformer_embed_dim,
            patch_size=patch_size,
            window_size=window_size,
            depth=transformer_depth,
            heads=transformer_heads,
        )
    if arch == "temporal_state":
        return TemporalStateReliabilityNet(
            in_channels=in_channels,
            hidden_channels=temporal_hidden_channels,
        )
    raise ValueError(f"unknown reliability head architecture: {arch}")
