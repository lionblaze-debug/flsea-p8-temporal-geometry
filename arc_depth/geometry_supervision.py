from __future__ import annotations

import torch
import torch.nn.functional as F


def _weighted_quantile(
    values: torch.Tensor,
    weights: torch.Tensor,
    quantiles: torch.Tensor,
) -> torch.Tensor:
    if len(values) == 1:
        return values.expand(len(quantiles))
    order = torch.argsort(values)
    values = values[order]
    weights = weights[order].clamp_min(1e-6)
    cumulative = torch.cumsum(weights, dim=0)
    positions = (cumulative - 0.5 * weights) / cumulative[-1]
    zero = positions.new_zeros(1)
    one = positions.new_ones(1)
    positions = torch.cat([zero, positions[1:-1], one])
    upper = torch.searchsorted(positions, quantiles).clamp(
        1,
        len(values) - 1,
    )
    lower = upper - 1
    lower_position = positions[lower]
    upper_position = positions[upper]
    fraction = (
        (quantiles - lower_position)
        / (upper_position - lower_position).clamp_min(1e-8)
    ).clamp(0.0, 1.0)
    return values[lower] + fraction * (values[upper] - values[lower])


def quantile_log_depth_loss(
    depth: torch.Tensor,
    sparse_depth: torch.Tensor,
    confidence: torch.Tensor,
    min_points: int = 16,
    weighted: bool = False,
    quantiles: tuple[float, ...] = (
        0.10,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
    ),
) -> torch.Tensor:
    """Align scale-free predicted and independent-stereo depth quantiles."""
    values = []
    for index in range(depth.shape[0]):
        mask = confidence[index, 0] > 0
        if int(mask.sum()) < min_points:
            continue
        predicted = torch.log(
            depth[index, 0][mask].clamp_min(1e-6)
        )
        target = torch.log(
            sparse_depth[index, 0][mask].clamp_min(1e-6)
        )
        predicted = predicted - predicted.median()
        target = target - target.median()
        quantile_tensor = predicted.new_tensor(quantiles)
        if weighted:
            sample_weights = confidence[index, 0][mask]
            predicted_quantiles = _weighted_quantile(
                predicted,
                sample_weights,
                quantile_tensor,
            )
            target_quantiles = _weighted_quantile(
                target,
                sample_weights,
                quantile_tensor,
            )
        else:
            predicted_quantiles = torch.quantile(
                predicted,
                quantile_tensor,
            )
            target_quantiles = torch.quantile(
                target,
                quantile_tensor,
            )
        values.append(
            F.smooth_l1_loss(
                predicted_quantiles,
                target_quantiles,
                beta=0.05,
            )
        )
    if not values:
        return depth.new_zeros(())
    return torch.stack(values).mean()


def stratified_quantile_log_depth_loss(
    depth: torch.Tensor,
    sparse_depth: torch.Tensor,
    confidence: torch.Tensor,
    grid_rows: int = 3,
    grid_cols: int = 3,
    min_points: int = 8,
    weighted: bool = False,
    quantiles: tuple[float, ...] = (0.25, 0.50, 0.75),
) -> torch.Tensor:
    """Match scale-free depth quantiles independently in image cells."""
    height = depth.shape[-2]
    width = depth.shape[-1]
    values = []
    for index in range(depth.shape[0]):
        coords = torch.nonzero(
            confidence[index, 0] > 0,
            as_tuple=False,
        )
        if len(coords) < min_points:
            continue
        predicted = torch.log(
            depth[index, 0][coords[:, 0], coords[:, 1]].clamp_min(1e-6)
        )
        target = torch.log(
            sparse_depth[
                index,
                0,
                coords[:, 0],
                coords[:, 1],
            ].clamp_min(1e-6)
        )
        cell_rows = torch.clamp(
            coords[:, 0] * grid_rows // max(height, 1),
            0,
            grid_rows - 1,
        )
        cell_cols = torch.clamp(
            coords[:, 1] * grid_cols // max(width, 1),
            0,
            grid_cols - 1,
        )
        cell_ids = cell_rows * grid_cols + cell_cols
        quantile_tensor = predicted.new_tensor(quantiles)
        cell_losses = []
        for cell in range(grid_rows * grid_cols):
            selected = cell_ids == cell
            if int(selected.sum()) < min_points:
                continue
            predicted_cell = predicted[selected]
            target_cell = target[selected]
            predicted_cell = predicted_cell - predicted_cell.median()
            target_cell = target_cell - target_cell.median()
            if weighted:
                cell_weights = confidence[index, 0][
                    coords[selected, 0],
                    coords[selected, 1],
                ]
                predicted_quantiles = _weighted_quantile(
                    predicted_cell,
                    cell_weights,
                    quantile_tensor,
                )
                target_quantiles = _weighted_quantile(
                    target_cell,
                    cell_weights,
                    quantile_tensor,
                )
            else:
                predicted_quantiles = torch.quantile(
                    predicted_cell,
                    quantile_tensor,
                )
                target_quantiles = torch.quantile(
                    target_cell,
                    quantile_tensor,
                )
            cell_losses.append(
                F.smooth_l1_loss(
                    predicted_quantiles,
                    target_quantiles,
                    beta=0.05,
                )
            )
        if cell_losses:
            values.append(torch.stack(cell_losses).mean())
    return torch.stack(values).mean() if values else depth.new_zeros(())


def temporal_scale_range_loss(
    depth: torch.Tensor,
    track_depth: torch.Tensor,
    track_weight: torch.Tensor,
    independent_depth: torch.Tensor | None = None,
    independent_weight: torch.Tensor | None = None,
    grid_rows: int = 3,
    grid_cols: int = 3,
    min_points: int = 8,
    ignore_confidence: bool = False,
    consistency_gate: bool = False,
    consistency_tau: float = 0.20,
    consistency_min_points: int = 2,
) -> tuple[torch.Tensor, ...]:
    """Match temporal track scale/range without forcing every quantile."""
    height = depth.shape[-2]
    width = depth.shape[-1]
    total_values = []
    scale_values = []
    range_values = []
    rank_values = []
    coverage_values = []
    gate_values = []
    for index in range(depth.shape[0]):
        support = track_weight[index, 0] > 0
        coords = torch.nonzero(support, as_tuple=False)
        if len(coords) < min_points:
            coverage_values.append(depth.new_zeros(()))
            continue
        predicted = torch.log(
            depth[index, 0][coords[:, 0], coords[:, 1]].clamp_min(1e-6)
        )
        target = torch.log(
            track_depth[index, 0][coords[:, 0], coords[:, 1]].clamp_min(1e-6)
        )
        if ignore_confidence:
            weights = torch.ones_like(predicted)
        else:
            weights = track_weight[index, 0][
                coords[:, 0],
                coords[:, 1],
            ].clamp(0.0, 1.0)
        valid = weights > 0
        if int(valid.sum()) < min_points:
            coverage_values.append(depth.new_zeros(()))
            continue
        predicted = predicted[valid]
        target = target[valid]
        weights = weights[valid]
        coords = coords[valid]
        frame_shift = torch.median(target - predicted)
        target = target - frame_shift
        cell_rows = torch.clamp(
            coords[:, 0] * grid_rows // max(height, 1),
            0,
            grid_rows - 1,
        )
        cell_cols = torch.clamp(
            coords[:, 1] * grid_cols // max(width, 1),
            0,
            grid_cols - 1,
        )
        cell_ids = cell_rows * grid_cols + cell_cols
        cell_total = []
        cell_scale = []
        cell_range = []
        cell_rank = []
        cell_gate = []
        for cell in range(grid_rows * grid_cols):
            selected = cell_ids == cell
            count = int(selected.sum())
            if count < min_points:
                continue
            predicted_cell = predicted[selected]
            target_cell = target[selected]
            cell_mask = torch.ones_like(predicted_cell)
            if (
                consistency_gate
                and independent_depth is not None
                and independent_weight is not None
            ):
                independent = torch.log(
                    independent_depth[
                        index,
                        0,
                        coords[selected, 0],
                        coords[selected, 1],
                    ].clamp_min(1e-6)
                )
                independent_valid = (
                    independent_weight[
                        index,
                        0,
                        coords[selected, 0],
                        coords[selected, 1],
                    ]
                    > 0
                )
                if int(independent_valid.sum()) < consistency_min_points:
                    continue
                discrepancy = torch.abs(
                    (
                        target_cell[independent_valid]
                        - independent[independent_valid]
                        - frame_shift
                    )
                )
                gate = torch.exp(
                    -torch.median(discrepancy)
                    / max(consistency_tau, 1e-6)
                )
            else:
                gate = predicted_cell.new_ones(())
            predicted_center = predicted_cell - torch.median(predicted_cell)
            target_center = target_cell - torch.median(target_cell)
            scale_error = F.smooth_l1_loss(
                torch.median(predicted_cell),
                torch.median(target_cell),
                beta=0.05,
            )
            predicted_spread = (
                torch.quantile(predicted_center, predicted_cell.new_tensor(0.75))
                - torch.quantile(predicted_center, predicted_cell.new_tensor(0.25))
            )
            target_spread = (
                torch.quantile(target_center, target_cell.new_tensor(0.75))
                - torch.quantile(target_center, target_cell.new_tensor(0.25))
            )
            range_deficit = torch.relu(
                torch.log(target_spread.clamp_min(1e-4))
                - torch.log(predicted_spread.clamp_min(1e-4))
            )
            range_error = F.smooth_l1_loss(
                range_deficit,
                torch.zeros_like(range_deficit),
                beta=0.05,
            )
            pred_centered = predicted_center - predicted_center.mean()
            target_centered = target_center - target_center.mean()
            correlation = (
                (pred_centered * target_centered).sum()
                / torch.sqrt(
                    pred_centered.square().sum()
                    * target_centered.square().sum()
                    + 1e-8
                )
            )
            rank_error = 1.0 - correlation
            total = gate * (
                scale_error
                + 0.5 * range_error
                + 0.1 * rank_error
            )
            cell_total.append(total)
            cell_scale.append(scale_error)
            cell_range.append(range_error)
            cell_rank.append(rank_error)
            cell_gate.append(gate)
        if cell_total:
            total_values.append(torch.stack(cell_total).mean())
            scale_values.append(torch.stack(cell_scale).mean())
            range_values.append(torch.stack(cell_range).mean())
            rank_values.append(torch.stack(cell_rank).mean())
            coverage_values.append(predicted.new_tensor(1.0))
            gate_values.append(torch.stack(cell_gate).mean())
        else:
            coverage_values.append(depth.new_zeros(()))

    def average(values: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(values).mean() if values else depth.new_zeros(())

    return (
        average(total_values),
        average(scale_values),
        average(range_values),
        average(rank_values),
        average(coverage_values),
        average(gate_values),
    )


def local_stereo_pair_loss(
    depth: torch.Tensor,
    pair_indices: torch.Tensor,
    pair_target: torch.Tensor,
    pair_mask: torch.Tensor,
    pair_kind: torch.Tensor,
    min_pairs: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match local sparse log-depth differences.

    Smooth pairs constrain local surface slope around zero. Edge pairs keep
    independently observed depth discontinuities instead of smoothing them.
    """
    batch = depth.shape[0]
    flat_log_depth = torch.log(depth[:, 0].reshape(batch, -1).clamp_min(1e-6))
    total_values = []
    smooth_values = []
    edge_values = []
    for index in range(batch):
        valid = pair_mask[index] > 0
        if int(valid.sum()) < min_pairs:
            continue
        pairs = pair_indices[index][valid]
        target = pair_target[index][valid]
        kind = pair_kind[index][valid]
        predicted = (
            flat_log_depth[index][pairs[:, 1]]
            - flat_log_depth[index][pairs[:, 0]]
        )
        error = F.smooth_l1_loss(
            predicted,
            target,
            beta=0.05,
            reduction="none",
        )
        smooth = kind == 0
        edge = kind == 1
        smooth_value = (
            error[smooth].mean()
            if int(smooth.sum()) > 0
            else depth.new_zeros(())
        )
        edge_value = (
            error[edge].mean()
            if int(edge.sum()) > 0
            else depth.new_zeros(())
        )
        smooth_values.append(smooth_value)
        edge_values.append(edge_value)
        terms = []
        if int(smooth.sum()) > 0:
            terms.append(smooth_value)
        if int(edge.sum()) > 0:
            terms.append(edge_value)
        if terms:
            total_values.append(torch.stack(terms).mean())
    zero = depth.new_zeros(())
    total = torch.stack(total_values).mean() if total_values else zero
    smooth_loss = (
        torch.stack(smooth_values).mean() if smooth_values else zero
    )
    edge_loss = torch.stack(edge_values).mean() if edge_values else zero
    return total, smooth_loss, edge_loss


def edge_hinge_pair_loss(
    depth: torch.Tensor,
    pair_indices: torch.Tensor,
    pair_target: torch.Tensor,
    pair_mask: torch.Tensor,
    pair_kind: torch.Tensor,
    min_pairs: int = 4,
    margin: float = 0.75,
) -> torch.Tensor:
    """Require a minimum predicted depth jump at high-contrast stereo pairs.

    Only the lower bound is penalized. Larger predicted discontinuities are
    accepted, avoiding the P3 failure where exact local-difference matching
    pulled perspective slopes and noisy supports into the prediction.
    """
    batch = depth.shape[0]
    flat_log_depth = torch.log(depth[:, 0].reshape(batch, -1).clamp_min(1e-6))
    values = []
    for index in range(batch):
        valid = (pair_mask[index] > 0) & (pair_kind[index] == 1)
        if int(valid.sum()) < min_pairs:
            continue
        pairs = pair_indices[index][valid]
        target = pair_target[index][valid].abs()
        predicted = torch.abs(
            flat_log_depth[index][pairs[:, 1]]
            - flat_log_depth[index][pairs[:, 0]]
        )
        deficit = F.relu(margin * target - predicted)
        values.append(deficit.square().mean())
    return torch.stack(values).mean() if values else depth.new_zeros(())


def asymmetric_gap_hinge_loss(
    depth: torch.Tensor,
    pair_indices: torch.Tensor,
    pair_target: torch.Tensor,
    pair_mask: torch.Tensor,
    pair_kind: torch.Tensor,
    min_pairs: int = 4,
    margin: float = 0.8,
) -> torch.Tensor:
    """Direct lower-bound loss for sparse edge depth gaps."""
    batch = depth.shape[0]
    flat_log_depth = torch.log(
        depth[:, 0].reshape(batch, -1).clamp_min(1e-6)
    )
    values = []
    for index in range(batch):
        valid = (pair_mask[index] > 0) & (pair_kind[index] == 1)
        if int(valid.sum()) < min_pairs:
            continue
        pairs = pair_indices[index][valid]
        target = pair_target[index][valid].abs()
        predicted = torch.abs(
            flat_log_depth[index][pairs[:, 1]]
            - flat_log_depth[index][pairs[:, 0]]
        )
        deficit = F.relu(margin * target - predicted)
        values.append(deficit.mean())
    return torch.stack(values).mean() if values else depth.new_zeros(())
