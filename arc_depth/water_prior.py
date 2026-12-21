from __future__ import annotations

import torch
import torch.nn.functional as F

from arc_depth.mono import _ssim


def icad_matrix(
    image: torch.Tensor,
    percentile: float = 0.95,
    clamp_max: float = 4.0,
) -> torch.Tensor:
    """Estimate per-channel inter-channel attenuation differences.

    The blue/green channel with the larger spatial mean is used as the
    reference channel. Positive differences indicate stronger attenuation.
    """
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("image must have shape (B, 3, H, W)")
    blue_mean = image[:, 2].mean(dim=(1, 2), keepdim=True)
    green_mean = image[:, 1].mean(dim=(1, 2), keepdim=True)
    use_green = (green_mean >= blue_mean).to(image.dtype).reshape(
        image.shape[0], 1, 1, 1
    )
    reference = use_green * image[:, 1:2] + (1.0 - use_green) * image[:, 2:3]
    icad = torch.relu(reference - image)
    flat = icad.flatten(2)
    scale = torch.quantile(flat, percentile, dim=2).reshape(
        image.shape[0], image.shape[1], 1, 1
    )
    icad = icad / scale.clamp_min(1e-6)
    return icad.clamp(0.0, clamp_max)


def icad_channel_weights(
    image: torch.Tensor,
    tau: float = 0.2,
    percentile: float = 0.95,
) -> torch.Tensor:
    icad = icad_matrix(image, percentile=percentile)
    weights = 1.0 / (1.0 + icad / max(tau, 1e-6))
    return weights * 3.0 / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)


def icad_photometric_error(
    target: torch.Tensor,
    source: torch.Tensor,
    tau: float = 0.2,
    alpha: float = 0.85,
) -> torch.Tensor:
    weights = icad_channel_weights(target, tau=tau)
    l1 = (weights * torch.abs(target - source)).sum(dim=1, keepdim=True)
    l1 = l1 / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    ssim = _ssim(target, source).mean(dim=1, keepdim=True)
    return alpha * (1.0 - ssim) / 2.0 + (1.0 - alpha) * l1


def dark_channel_matrix(image: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("image must have shape (B, 3, H, W)")
    patch = min(kernel_size, image.shape[-2], image.shape[-1])
    padding = patch // 2
    channel_min = image.min(dim=1, keepdim=True).values
    if patch == 1:
        return channel_min
    return -F.max_pool2d(
        -channel_min,
        kernel_size=patch,
        stride=1,
        padding=padding,
    )


def dark_reliability(
    dark: torch.Tensor,
    low_signal: float = 0.02,
    veil_scale: float = 0.15,
    floor: float = 0.1,
) -> torch.Tensor:
    signal_gate = (dark / (dark + max(low_signal, 1e-6))).clamp(floor, 1.0)
    veil_gate = (1.0 / (1.0 + dark / max(veil_scale, 1e-6))).clamp(floor, 1.0)
    return signal_gate * veil_gate


def unit_mean_reliability(
    reliability: torch.Tensor,
    valid: torch.Tensor,
    max_weight: float = 3.0,
) -> torch.Tensor:
    valid = valid.to(reliability.dtype)
    normalization = (reliability * valid).sum() / valid.sum().clamp_min(1.0)
    return (reliability / normalization.clamp_min(1e-6)).clamp(0.0, max_weight) * valid


def error_reliability(
    error: torch.Tensor,
    valid: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    return torch.exp(-error.detach() / max(tau, 1e-6)) * valid.to(error.dtype)
