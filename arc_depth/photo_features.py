from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def luma(image: torch.Tensor) -> torch.Tensor:
    """Return a single-channel luma map from an (B, 3, H, W) image."""
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("image must have shape (B, 3, H, W)")
    return (
        0.299 * image[:, 0:1]
        + 0.587 * image[:, 1:2]
        + 0.114 * image[:, 2:3]
    )


def local_variation_weight(
    image: torch.Tensor,
    tau: float = 0.05,
    kernel_size: int = 5,
    normalize: bool = False,
) -> torch.Tensor:
    gray = luma(image)
    padding = kernel_size // 2
    local_mean = F.avg_pool2d(
        gray, kernel_size, stride=1, padding=padding, count_include_pad=False
    )
    variation = F.avg_pool2d(
        (gray - local_mean).square(),
        kernel_size,
        stride=1,
        padding=padding,
        count_include_pad=False,
    )
    if normalize:
        flat = variation.flatten(1)
        low = flat.min(dim=1).values.reshape(-1, 1, 1, 1)
        high = flat.max(dim=1).values.reshape(-1, 1, 1, 1)
        return ((variation - low) / (high - low).clamp_min(1e-8)).clamp(
            0.05,
            1.0,
        )
    return (1.0 + variation / max(tau, 1e-6)).clamp(0.1, 4.0)


def gray_world(image: torch.Tensor) -> torch.Tensor:
    channel_mean = image.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    gray_mean = channel_mean.mean(dim=1, keepdim=True)
    return (image * gray_mean / channel_mean).clamp(0.0, 1.0)


def rayleigh_stretch(
    image: torch.Tensor,
    low: float = 0.005,
    high: float = 0.995,
) -> torch.Tensor:
    flat = image.flatten(2)
    low_q = torch.quantile(flat, low, dim=2).reshape(image.shape[0], 3, 1, 1)
    high_q = torch.quantile(flat, high, dim=2).reshape(image.shape[0], 3, 1, 1)
    return ((image - low_q) / (high_q - low_q).clamp_min(1e-6)).clamp(0.0, 1.0)


def clahe_rgb(image: torch.Tensor, clip_limit: float = 2.0) -> torch.Tensor:
    """Apply CLAHE to the LAB lightness channel, preserving color channels."""
    array = (image.detach().clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()
    out = np.empty_like(array)
    for index in range(array.shape[0]):
        rgb = array[index].transpose(1, 2, 0)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        out[index] = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).transpose(2, 0, 1)
    return torch.from_numpy(out.astype(np.float32) / 255.0).to(image.device)


def _fixed_conv(
    image: torch.Tensor,
    kernel: torch.Tensor,
) -> torch.Tensor:
    kernel = kernel.to(image.dtype).to(image.device)
    padding = kernel.shape[-1] // 2
    return F.conv2d(
        image,
        kernel.expand(image.shape[1], 1, kernel.shape[-2], kernel.shape[-1]),
        padding=padding,
        groups=image.shape[1],
    )


def gradient_magnitude(image: torch.Tensor) -> torch.Tensor:
    gray = luma(image)
    sobel_x = torch.tensor(
        [[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]
    ).reshape(1, 1, 3, 3) / 8.0
    sobel_y = sobel_x.transpose(-1, -2)
    gx = _fixed_conv(gray, sobel_x)
    gy = _fixed_conv(gray, sobel_y)
    magnitude = torch.sqrt(gx.square() + gy.square() + 1e-8)
    return magnitude / (magnitude.mean(dim=(2, 3), keepdim=True) + 1e-6)


def laplacian_magnitude(image: torch.Tensor) -> torch.Tensor:
    gray = luma(image)
    laplacian = torch.tensor(
        [[0.5, 1.0, 0.5], [1.0, -6.0, 1.0], [0.5, 1.0, 0.5]]
    ).reshape(1, 1, 3, 3)
    magnitude = _fixed_conv(gray, laplacian).abs()
    return magnitude / (magnitude.mean(dim=(2, 3), keepdim=True) + 1e-6)


def _gaussian_kernel(sigma: float) -> torch.Tensor:
    radius = max(1, int(np.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-(coords.square()) / (2.0 * sigma * sigma))
    return (kernel / kernel.sum()).reshape(1, 1, 1, -1)


def _gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    kernel = _gaussian_kernel(sigma).to(image.dtype).to(image.device)
    padding = kernel.shape[-1] // 2
    padded = F.pad(image, (padding, padding, padding, padding), mode="reflect")
    channels = image.shape[1]
    horizontal = F.conv2d(padded, kernel.expand(channels, 1, 1, -1), groups=channels)
    vertical_kernel = kernel.transpose(-1, -2)
    vertical = F.conv2d(
        horizontal,
        vertical_kernel.expand(channels, 1, -1, 1),
        groups=channels,
    )
    return vertical


def low_pass_luma(image: torch.Tensor, sigma: float = 2.5) -> torch.Tensor:
    """Return a smooth structural luma component for low-frequency matching."""
    return _gaussian_blur(luma(image), sigma=max(float(sigma), 1e-3))


def dog_magnitude(
    image: torch.Tensor,
    sigma1: float = 0.8,
    sigma2: float = 2.0,
) -> torch.Tensor:
    gray = luma(image)
    difference = (_gaussian_blur(gray, sigma1) - _gaussian_blur(gray, sigma2)).abs()
    return difference / (difference.mean(dim=(2, 3), keepdim=True) + 1e-6)


def frequency_band_features(
    image: torch.Tensor,
    cutoffs: tuple[float, float] = (0.04, 0.16),
) -> dict[str, torch.Tensor]:
    """Return spatial band-pass magnitude maps for low/band/high frequencies."""
    batch, _, height, width = image.shape
    spectrum = torch.fft.rfft2(image, dim=(-2, -1), norm="ortho")
    fy = torch.fft.fftfreq(height, device=image.device, dtype=image.dtype)
    fx = torch.fft.rfftfreq(width, device=image.device, dtype=image.dtype)
    radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
    masks = {
        "low": (radius <= cutoffs[0]).to(image.dtype),
        "band": ((radius > cutoffs[0]) & (radius <= cutoffs[1])).to(image.dtype),
        "high": (radius > cutoffs[1]).to(image.dtype),
    }
    features: dict[str, torch.Tensor] = {}
    for name, mask in masks.items():
        band = torch.fft.irfft2(
            spectrum * mask,
            s=(height, width),
            dim=(-2, -1),
            norm="ortho",
        )
        magnitude = band.abs().mean(dim=1, keepdim=True)
        features[name] = magnitude / (
            magnitude.mean(dim=(2, 3), keepdim=True) + 1e-6
        )
    return features


def ulap_proxy(image: torch.Tensor) -> torch.Tensor:
    """Underwater Light Attenuation Prior, clipped to positive values."""
    return torch.clamp(
        torch.maximum(image[:, 2:3], image[:, 1:2]) - image[:, 0:1],
        min=1e-6,
    )


def color_standardized(image: torch.Tensor) -> torch.Tensor:
    """Remove per-image, per-channel color scale and offset."""
    mean = image.mean(dim=(2, 3), keepdim=True)
    std = image.std(dim=(2, 3), keepdim=True).clamp_min(1e-5)
    return (image - mean) / std


def lowfreq_removed(
    image: torch.Tensor,
    kernel_size: int = 31,
) -> torch.Tensor:
    """Suppress smooth veiling light and nonuniform illumination."""
    kernel = max(3, int(kernel_size) | 1)
    padding = kernel // 2
    low = F.avg_pool2d(
        image,
        kernel_size=kernel,
        stride=1,
        padding=padding,
        count_include_pad=False,
    )
    high = image - low
    scale = high.std(dim=(2, 3), keepdim=True).clamp_min(1e-5)
    return high / scale


def appearance_feature(
    image: torch.Tensor,
    mode: str,
    kernel_size: int = 31,
) -> torch.Tensor:
    if mode == "raw":
        return image
    if mode == "color_norm":
        return color_standardized(image)
    if mode == "deveil":
        return lowfreq_removed(image, kernel_size=kernel_size)
    if mode == "color_norm_deveil":
        return color_standardized(
            lowfreq_removed(image, kernel_size=kernel_size)
        )
    raise ValueError(f"unknown appearance feature mode: {mode}")
