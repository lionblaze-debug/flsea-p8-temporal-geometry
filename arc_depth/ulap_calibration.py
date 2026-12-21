from __future__ import annotations

import torch

from arc_depth.photo_features import ulap_proxy
from arc_depth.water_prior import icad_matrix


def quantile_normalize(
    value: torch.Tensor,
    percentile: float = 0.95,
    floor: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = torch.quantile(
        value.float().flatten(1),
        percentile,
        dim=1,
    ).reshape(-1, 1, 1, 1)
    scale = scale.clamp_min(floor).to(value.dtype)
    return (value / scale).clamp(0.0, 1.0), scale


def rank_normalize(value: torch.Tensor) -> torch.Tensor:
    flat = value.flatten(1)
    order = torch.argsort(flat, dim=1)
    ranks = torch.empty_like(flat)
    positions = torch.arange(
        flat.shape[1],
        device=value.device,
        dtype=value.dtype,
    ).reshape(1, -1).expand(flat.shape[0], -1)
    ranks.scatter_(1, order, positions)
    denominator = max(flat.shape[1] - 1, 1)
    return (ranks / denominator).reshape_as(value)


def physical_prior_risk(
    image: torch.Tensor,
    rank_mode: bool = False,
) -> dict[str, torch.Tensor]:
    """Estimate self-supervised ULAP prior risk without depth supervision."""
    ulap = ulap_proxy(image)
    u_norm, u_scale = quantile_normalize(ulap)

    icad_score = icad_matrix(image).max(dim=1, keepdim=True).values
    icad_norm, icad_scale = quantile_normalize(icad_score)

    if rank_mode:
        score = 0.5 * (rank_normalize(u_norm) + rank_normalize(icad_norm))
    else:
        score = 0.5 * (u_norm + icad_norm)
    return {
        "ulap": ulap,
        "u_norm": u_norm,
        "u_scale": u_scale,
        "icad": icad_score,
        "icad_norm": icad_norm,
        "icad_scale": icad_scale,
        "score": score.clamp(0.0, 1.0),
    }
