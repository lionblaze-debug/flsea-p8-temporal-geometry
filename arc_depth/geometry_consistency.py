from __future__ import annotations

import torch
import torch.nn.functional as F


def backproject_depth(depth: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    batch, _, height, width = depth.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=depth.dtype),
        torch.arange(width, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    pixels = torch.stack([x, y, torch.ones_like(x)], dim=0)
    pixels = pixels.reshape(1, 3, -1).repeat(batch, 1, 1)
    rays = torch.bmm(torch.inverse(k), pixels)
    return rays.reshape(batch, 3, height, width) * depth


def ray_consistency_loss(
    depth: torch.Tensor,
    warped_depth: torch.Tensor,
    valid: torch.Tensor,
    max_relative_error: float = 0.2,
) -> torch.Tensor:
    mask = (
        valid
        * (warped_depth > 0).to(valid.dtype)
        * torch.isfinite(warped_depth).to(valid.dtype)
    )
    error = torch.abs(depth - warped_depth) / (
        depth + warped_depth + 1e-6
    )
    error = error.clamp(max=max_relative_error)
    return (error * mask).sum() / mask.sum().clamp_min(1.0)


def surface_normal_consistency_loss(
    depth: torch.Tensor,
    image: torch.Tensor,
    k: torch.Tensor,
    valid: torch.Tensor,
    depth_tolerance: float = 0.05,
    texture_quantile: float = 0.8,
) -> torch.Tensor:
    points = backproject_depth(depth, k)
    dx = points[:, :, :, 1:] - points[:, :, :, :-1]
    dy = points[:, :, 1:, :] - points[:, :, :-1, :]
    height, width = depth.shape[-2:]
    normal = torch.zeros_like(points)
    cross = torch.cross(
        dx[:, :, : height - 1, : width - 1],
        dy[:, :, : height - 1, : width - 1],
        dim=1,
    )
    normal[:, :, : height - 1, : width - 1] = F.normalize(
        cross, dim=1, eps=1e-6
    )

    right_cos = (
        normal[:, :, :, : width - 1] * normal[:, :, :, 1:]
    ).sum(dim=1, keepdim=True)
    down_cos = (
        normal[:, :, : height - 1, :] * normal[:, :, 1:, :]
    ).sum(dim=1, keepdim=True)

    depth_right = depth[:, :, :, 1:]
    depth_down = depth[:, :, 1:, :]
    right_depth_ok = (
        torch.abs(depth_right - depth[:, :, :, :-1])
        / (depth_right + depth[:, :, :, :-1] + 1e-6)
        < depth_tolerance
    ).to(valid.dtype)
    down_depth_ok = (
        torch.abs(depth_down - depth[:, :, 1:, :])
        / (depth_down + depth[:, :, :-1, :] + 1e-6)
        < depth_tolerance
    ).to(valid.dtype)

    gray = image.mean(dim=1, keepdim=True)
    gray_dx = F.pad(
        torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1]),
        (0, 1, 0, 0),
    )
    gray_dy = F.pad(
        torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :]),
        (0, 0, 0, 1),
    )
    texture = torch.maximum(gray_dx, gray_dy)
    thresholds = torch.quantile(
        texture.float().flatten(1), texture_quantile, dim=1
    ).reshape(-1, 1, 1, 1).to(texture.dtype)
    texture_ok = (texture <= thresholds).to(valid.dtype)

    right_valid = (
        valid[:, :, :, :-1]
        * valid[:, :, :, 1:]
        * right_depth_ok
        * texture_ok[:, :, :, :-1]
        * texture_ok[:, :, :, 1:]
    )
    down_valid = (
        valid[:, :, :-1, :]
        * valid[:, :, 1:, :]
        * down_depth_ok
        * texture_ok[:, :, :-1, :]
        * texture_ok[:, :, 1:, :]
    )
    right_loss = (1.0 - right_cos.clamp(-1.0, 1.0)) * right_valid
    down_loss = (1.0 - down_cos.clamp(-1.0, 1.0)) * down_valid
    count = right_valid.sum() + down_valid.sum()
    return (right_loss.sum() + down_loss.sum()) / count.clamp_min(1.0)
