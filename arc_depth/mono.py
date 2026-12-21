from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


def disparity_to_depth(disp: torch.Tensor, min_depth: float = 0.3, max_depth: float = 13.0) -> torch.Tensor:
    a = 1.0 / min_depth - 1.0 / max_depth
    b = 1.0 / max_depth
    return 1.0 / (a * disp + b + 1e-8)


def _axisangle_to_matrix(axisangle: torch.Tensor) -> torch.Tensor:
    theta = torch.norm(axisangle, dim=1, keepdim=True).clamp(min=1e-8)
    axis = axisangle / theta
    zero = torch.zeros_like(theta[:, 0])
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    skew = torch.stack(
        [
            torch.stack([zero, -z, y], dim=1),
            torch.stack([z, zero, -x], dim=1),
            torch.stack([-y, x, zero], dim=1),
        ],
        dim=1,
    )
    eye = torch.eye(3, device=axisangle.device, dtype=axisangle.dtype)[None]
    sin_t = torch.sin(theta)[:, :, None]
    cos_t = torch.cos(theta)[:, :, None]
    return eye + sin_t * skew + (1.0 - cos_t) * torch.bmm(skew, skew)


def pose_to_matrix(axisangle: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    rotation = _axisangle_to_matrix(axisangle)
    transform = torch.eye(4, device=axisangle.device, dtype=axisangle.dtype)[None].repeat(
        axisangle.shape[0], 1, 1
    )
    transform[:, :3, :3] = rotation
    transform[:, :3, 3] = translation
    return transform


class ResNetEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        body = resnet18(weights=None)
        body.fc = nn.Identity()
        self.body = body

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        b = self.body
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        f1 = b.layer1(x)
        f2 = b.layer2(f1)
        f3 = b.layer3(f2)
        f4 = b.layer4(f3)
        return [f1, f2, f3, f4]


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ELU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ELU(inplace=True),
        )


class DepthDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.iconv4 = ConvBlock(512 + 256, 256)
        self.iconv3 = ConvBlock(256 + 128, 128)
        self.iconv2 = ConvBlock(128 + 64, 64)
        self.iconv1 = ConvBlock(64, 32)
        self.iconv0 = ConvBlock(32, 16)
        self.head3 = nn.Conv2d(256, 1, 3, padding=1)
        self.head2 = nn.Conv2d(128, 1, 3, padding=1)
        self.head1 = nn.Conv2d(64, 1, 3, padding=1)
        self.head0 = nn.Conv2d(16, 1, 3, padding=1)

    @staticmethod
    def _upsample(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=True)

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        f1, f2, f3, f4 = features
        x = self._upsample(f4, f3)
        x = self.iconv4(torch.cat([x, f3], dim=1))
        out3 = torch.sigmoid(self.head3(x))
        x = self._upsample(x, f2)
        x = self.iconv3(torch.cat([x, f2], dim=1))
        out2 = torch.sigmoid(self.head2(x))
        x = self._upsample(x, f1)
        x = self.iconv2(torch.cat([x, f1], dim=1))
        out1 = torch.sigmoid(self.head1(x))
        x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=True)
        x = self.iconv1(x)
        x = self.iconv0(x)
        out0 = torch.sigmoid(self.head0(x))
        return [out0, out1, out2, out3]


class DepthNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = ResNetEncoder()
        self.decoder = DepthDecoder()

    def forward(self, image: torch.Tensor) -> List[torch.Tensor]:
        return self.decoder(self.encoder(image))


class PoseNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        body = resnet18(weights=None)
        body.conv1 = nn.Conv2d(6, 64, 7, stride=2, padding=3, bias=False)
        body.fc = nn.Identity()
        self.body = body
        self.head = nn.Linear(512, 6)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        x = self.body(torch.cat([target, source], dim=1))
        return self.head(x)


def _ssim(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(x, 3, stride=1, padding=1)
    mu_y = F.avg_pool2d(y, 3, stride=1, padding=1)
    var_x = F.avg_pool2d(x * x, 3, stride=1, padding=1) - mu_x * mu_x
    var_y = F.avg_pool2d(y * y, 3, stride=1, padding=1) - mu_y * mu_y
    cov_xy = F.avg_pool2d(x * y, 3, stride=1, padding=1) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (
        var_x + var_y + c2
    )
    return numerator / (denominator + 1e-8)


def photometric_error(
    target: torch.Tensor, source: torch.Tensor, alpha: float = 0.85
) -> torch.Tensor:
    l1 = torch.abs(target - source).mean(dim=1, keepdim=True)
    ssim = _ssim(target, source).mean(dim=1, keepdim=True)
    return alpha * (1.0 - ssim) / 2.0 + (1.0 - alpha) * l1


def soft_census(image: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    padded = F.pad(image, (1, 1, 1, 1), mode="reflect")
    height, width = image.shape[-2:]
    center = image
    bits = []
    for dy in range(3):
        for dx in range(3):
            if dx == 1 and dy == 1:
                continue
            neighbor = padded[:, :, dy : dy + height, dx : dx + width]
            bits.append(torch.sigmoid((neighbor - center) / temperature))
    return torch.cat(bits, dim=1)


def census_error(
    target: torch.Tensor, source: torch.Tensor, temperature: float = 0.1
) -> torch.Tensor:
    return torch.abs(soft_census(target, temperature) - soft_census(source, temperature)).mean(
        dim=1, keepdim=True
    )


def image_texture(image: torch.Tensor) -> torch.Tensor:
    gray = image.mean(dim=1, keepdim=True)
    dx = torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1])
    dy = torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :])
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    return F.avg_pool2d(dx + dy, 3, stride=1, padding=1)


def reliability_weight(
    error: torch.Tensor, valid: torch.Tensor, tau: float
) -> torch.Tensor:
    return (valid * torch.exp(-error.detach() / max(tau, 1e-6))).clamp(0.0, 1.0)


def warp_with_transform(
    source: torch.Tensor, depth: torch.Tensor, k: torch.Tensor, transform: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch, _, height, width = source.shape
    device = source.device
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=source.dtype),
        torch.arange(width, device=device, dtype=source.dtype),
        indexing="ij",
    )
    ones = torch.ones_like(x)
    pixels = torch.stack([x, y, ones], dim=0).reshape(1, 3, -1).repeat(batch, 1, 1)
    k_inv = torch.inverse(k)
    rays = torch.bmm(k_inv, pixels)
    cam = rays * depth.reshape(batch, 1, -1)
    cam_h = torch.cat([cam, torch.ones_like(cam[:, :1])], dim=1)
    source_cam = torch.bmm(transform, cam_h)[:, :3]
    projected = torch.bmm(k, source_cam)
    z = projected[:, 2:3]
    uv = projected[:, :2] / z.clamp(min=1e-6)
    u = uv[:, 0].reshape(batch, height, width)
    v = uv[:, 1].reshape(batch, height, width)
    valid = (
        (z[:, 0].reshape(batch, height, width) > 1e-4)
        & (u >= 0)
        & (u <= width - 1)
        & (v >= 0)
        & (v <= height - 1)
    )
    grid = torch.stack(
        [2.0 * u / max(width - 1, 1) - 1.0, 2.0 * v / max(height - 1, 1) - 1.0],
        dim=-1,
    )
    warped = F.grid_sample(
        source, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return warped, valid.unsqueeze(1).to(source.dtype)


def smoothness_loss(
    depth: torch.Tensor,
    image: torch.Tensor,
    protect_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    dx_depth = torch.abs(depth[:, :, :, :-1] - depth[:, :, :, 1:])
    dy_depth = torch.abs(depth[:, :, :-1, :] - depth[:, :, 1:, :])
    dx_image = torch.abs(image[:, :, :, :-1] - image[:, :, :, 1:]).mean(dim=1, keepdim=True)
    dy_image = torch.abs(image[:, :, :-1, :] - image[:, :, 1:, :]).mean(dim=1, keepdim=True)
    dx_term = dx_depth * torch.exp(-dx_image)
    dy_term = dy_depth * torch.exp(-dy_image)
    if protect_mask is None:
        return dx_term.mean() + dy_term.mean()
    dx_weight = (1.0 - protect_mask[:, :, :, :-1]).clamp(0.0, 1.0)
    dy_weight = (1.0 - protect_mask[:, :, :-1, :]).clamp(0.0, 1.0)
    return (
        (dx_term * dx_weight).sum() / dx_weight.sum().clamp_min(1.0)
        + (dy_term * dy_weight).sum() / dy_weight.sum().clamp_min(1.0)
    )

