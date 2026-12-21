from __future__ import annotations

import torch


def _materialize(
    gradients: tuple[torch.Tensor | None, ...],
    parameters: list[torch.nn.Parameter],
) -> list[torch.Tensor]:
    return [
        gradient
        if gradient is not None
        else torch.zeros_like(parameter)
        for gradient, parameter in zip(gradients, parameters)
    ]


def _norm(gradients: list[torch.Tensor]) -> float:
    return float(
        torch.sqrt(
            sum(gradient.detach().square().sum() for gradient in gradients)
        )
    )


def projected_backward(
    base_loss: torch.Tensor,
    geometry_loss: torch.Tensor,
    parameters: list[torch.nn.Parameter],
    target_geometry_ratio: float,
) -> dict[str, float]:
    """Assign a norm-balanced, conflict-free gradient to parameters.

    Geometry is scaled to ``target_geometry_ratio * ||base_gradient||``.
    If the dot product is negative, the base gradient is projected away
    from geometry before the two gradients are added.
    """
    if not base_loss.requires_grad:
        raise RuntimeError("base loss does not require gradients")
    if not geometry_loss.requires_grad:
        raise RuntimeError("geometry loss does not require gradients")

    base_grads = _materialize(
        torch.autograd.grad(
            base_loss,
            parameters,
            retain_graph=True,
            allow_unused=True,
        ),
        parameters,
    )
    geometry_grads = _materialize(
        torch.autograd.grad(
            geometry_loss,
            parameters,
            retain_graph=False,
            allow_unused=True,
        ),
        parameters,
    )
    base_norm = _norm(base_grads)
    geometry_norm = _norm(geometry_grads)
    target_geometry_norm = max(
        base_norm * target_geometry_ratio,
        1e-12,
    )
    geometry_scale = target_geometry_norm / max(geometry_norm, 1e-12)
    scaled_geometry = [
        gradient * geometry_scale for gradient in geometry_grads
    ]

    base_flat = torch.cat([gradient.reshape(-1) for gradient in base_grads])
    geometry_flat = torch.cat(
        [gradient.reshape(-1) for gradient in scaled_geometry]
    )
    dot_before = torch.sum(base_flat * geometry_flat)
    geometry_sq = torch.sum(geometry_flat.square()).clamp_min(1e-12)
    projection_coefficient = torch.where(
        dot_before < 0,
        dot_before / geometry_sq,
        torch.zeros_like(dot_before),
    )
    projected_base = [
        base_gradient
        - projection_coefficient * geometry_gradient
        for base_gradient, geometry_gradient in zip(
            base_grads,
            scaled_geometry,
        )
    ]
    projected_base_flat = torch.cat(
        [gradient.reshape(-1) for gradient in projected_base]
    )
    cosine_before = float(
        (
            dot_before
            / (
                torch.linalg.vector_norm(base_flat)
                * torch.linalg.vector_norm(geometry_flat)
            ).clamp_min(1e-12)
        ).detach()
    )
    cosine_after = float(
        (
            torch.sum(projected_base_flat * geometry_flat)
            / (
                torch.linalg.vector_norm(projected_base_flat)
                * torch.linalg.vector_norm(geometry_flat)
            ).clamp_min(1e-12)
        ).detach()
    )

    for parameter, base_gradient, geometry_gradient in zip(
        parameters,
        projected_base,
        scaled_geometry,
    ):
        parameter.grad = base_gradient + geometry_gradient

    projected_base_norm = _norm(projected_base)
    return {
        "base_norm": base_norm,
        "geometry_norm": geometry_norm,
        "target_geometry_norm": target_geometry_norm,
        "geometry_scale": geometry_scale,
        "base_norm_retention": projected_base_norm
        / max(base_norm, 1e-12),
        "cosine_before": cosine_before,
        "cosine_after": cosine_after,
        "projection_coefficient": float(
            projection_coefficient.detach()
        ),
        "final_geometry_ratio": target_geometry_norm
        / max(projected_base_norm, 1e-12),
    }
