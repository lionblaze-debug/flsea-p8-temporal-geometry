from __future__ import annotations

import numpy as np

EPS = 1e-9


def scaled_camera_matrix(
    matrix: np.ndarray,
    source_width: int,
    source_height: int,
    width: int,
    height: int,
) -> np.ndarray:
    output = np.asarray(matrix, dtype=np.float64).copy()
    output[0, :] *= float(width) / max(float(source_width), 1.0)
    output[1, :] *= float(height) / max(float(source_height), 1.0)
    return output


def normalized_pixels(points: np.ndarray, camera_matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [
            np.asarray(points, dtype=np.float64),
            np.ones((len(points), 1), dtype=np.float64),
        ],
        axis=1,
    )
    normalized = homogeneous @ np.linalg.inv(camera_matrix).T
    return normalized[:, :2] / normalized[:, 2:3].clip(min=EPS)


def homogeneous_rays(normalized: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(normalized, dtype=np.float64),
            np.ones((len(normalized), 1), dtype=np.float64),
        ],
        axis=1,
    )


def project_camera_points(
    points: np.ndarray,
    camera_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    projected = np.asarray(points, dtype=np.float64) @ camera_matrix.T
    depth = projected[:, 2]
    pixels = projected[:, :2] / projected[:, 2:3].clip(min=EPS)
    return pixels, depth


def triangulate_along_rays(
    left_rays: np.ndarray,
    right_rays_in_left: np.ndarray,
    right_center_in_left: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve fixed correspondences without looping in Python."""
    matrix = np.stack([left_rays, -right_rays_in_left], axis=2)
    right = np.broadcast_to(
        right_center_in_left,
        (len(left_rays), 3),
    )
    # Solve each independent 3x2 system through its normal equations.
    normal_00 = np.sum(left_rays * left_rays, axis=1)
    normal_01 = -np.sum(left_rays * right_rays_in_left, axis=1)
    normal_11 = np.sum(right_rays_in_left * right_rays_in_left, axis=1)
    rhs_0 = np.sum(left_rays * right, axis=1)
    rhs_1 = -np.sum(right_rays_in_left * right, axis=1)
    determinant = normal_00 * normal_11 - normal_01 * normal_01
    valid = np.abs(determinant) > 1e-10
    determinant = np.where(valid, determinant, 1.0)
    left_scale = (rhs_0 * normal_11 - normal_01 * rhs_1) / determinant
    right_scale = (normal_00 * rhs_1 - normal_01 * rhs_0) / determinant
    return left_scale, right_scale


def camera_transform_variants(transform: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    transform = np.asarray(transform, dtype=np.float64)
    rotation = transform[:3, :3]
    translation = transform[:3, 3] / 1000.0
    return {
        "direct": (rotation, translation),
        "inverse": (
            rotation.T,
            -rotation.T @ translation,
        ),
    }


def choose_transform_variant(
    points: np.ndarray,
    depth: np.ndarray,
    left_camera_matrix: np.ndarray,
    right_camera_matrix: np.ndarray,
    transform: np.ndarray,
    width: int,
    height: int,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    left_normalized = normalized_pixels(points, left_camera_matrix)
    left_rays = homogeneous_rays(left_normalized)
    points_3d = left_rays * np.asarray(depth, dtype=np.float64)[:, None]
    best = None
    for name, (rotation, translation) in camera_transform_variants(
        transform
    ).items():
        right_points = points_3d @ rotation.T + translation
        right_pixels, right_depth = project_camera_points(
            right_points,
            right_camera_matrix,
        )
        in_bounds = (
            (right_pixels[:, 0] >= -2.0)
            & (right_pixels[:, 0] <= width + 1.0)
            & (right_pixels[:, 1] >= -2.0)
            & (right_pixels[:, 1] <= height + 1.0)
            & (right_depth > EPS)
        )
        candidate = {
            "name": name,
            "rotation": rotation,
            "translation": translation,
            "right_pixels": right_pixels,
            "right_depth": right_depth,
            "in_bounds": in_bounds,
            "count": int(in_bounds.sum()),
            "median_depth_error": float(
                np.median(np.abs(right_depth[in_bounds] - depth[in_bounds]))
            )
            if in_bounds.any()
            else float("inf"),
        }
        key = (candidate["count"], -candidate["median_depth_error"])
        if best is None or key > best["key"]:
            candidate["key"] = key
            best = candidate
    assert best is not None
    best.pop("key", None)
    return (
        str(best["name"]),
        np.asarray(best["rotation"]),
        np.asarray(best["translation"]),
        np.asarray(best["right_pixels"]),
    )


def depth_uncertainty(
    points: np.ndarray,
    depth: np.ndarray,
    right_pixels: np.ndarray,
    left_camera_matrix: np.ndarray,
    right_camera_matrix: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    reprojection_px: np.ndarray,
    epipolar_px: np.ndarray,
    finite_difference_px: float = 0.5,
) -> dict[str, np.ndarray]:
    """Propagate pixel error to log-depth through stereo disparity.

    For ``d ~= f * B / z``, first-order propagation gives
    ``sigma_log(z) = sigma_d / d``. The calibrated ray separation is used as
    disparity so cache depths are never re-triangulated with an unknown
    essential-metric convention.
    """
    left_normalized = normalized_pixels(points, left_camera_matrix)
    right_normalized = normalized_pixels(right_pixels, right_camera_matrix)
    sift_sigma_px = 0.70
    matching_sigma_px = np.sqrt(
        sift_sigma_px**2
        + (0.5 * np.asarray(reprojection_px, dtype=np.float64)) ** 2
        + (0.5 * np.asarray(epipolar_px, dtype=np.float64)) ** 2
    )
    focal = float(
        0.25
        * (
            left_camera_matrix[0, 0]
            + left_camera_matrix[1, 1]
            + right_camera_matrix[0, 0]
            + right_camera_matrix[1, 1]
        )
    )
    parallax_px = focal * np.linalg.norm(
        right_normalized - left_normalized,
        axis=1,
    )
    relative_std = matching_sigma_px / np.maximum(parallax_px, 1.0)
    depth_array = np.asarray(depth, dtype=np.float64)
    sigma_depth = depth_array * relative_std
    finite = (
        np.isfinite(depth_array)
        & (depth_array > 0)
        & np.isfinite(relative_std)
        & np.isfinite(parallax_px)
        & (parallax_px >= 1.0)
    )
    return {
        "triangulated_depth": depth_array,
        "depth_sigma": sigma_depth,
        "log_depth_std": relative_std,
        "parallax_px": parallax_px,
        "matching_sigma_px": matching_sigma_px,
        "finite": finite,
    }


def spatial_evidence_weights(
    points: np.ndarray,
    confidence: np.ndarray,
    log_depth_std: np.ndarray,
    height: int,
    width: int,
    grid_rows: int = 6,
    grid_cols: int = 8,
    uncertainty_scale: float = 0.20,
) -> dict[str, np.ndarray]:
    x = np.clip(points[:, 0], 0, max(width - 1, 0))
    y = np.clip(points[:, 1], 0, max(height - 1, 0))
    cell_x = np.clip(
        (x / max(width, 1) * grid_cols).astype(np.int64),
        0,
        grid_cols - 1,
    )
    cell_y = np.clip(
        (y / max(height, 1) * grid_rows).astype(np.int64),
        0,
        grid_rows - 1,
    )
    cell_id = cell_y * grid_cols + cell_x
    occupancy = np.bincount(
        cell_id,
        minlength=grid_rows * grid_cols,
    )[cell_id]
    uncertainty_reliability = np.exp(
        -np.maximum(log_depth_std, 0.0) / max(uncertainty_scale, 1e-6)
    )
    base_weight = (
        np.asarray(confidence, dtype=np.float64)
        * uncertainty_reliability
        / np.sqrt(np.maximum(occupancy, 1))
    )
    positive = base_weight[np.isfinite(base_weight) & (base_weight > 0)]
    median = float(np.median(positive)) if positive.size else 1.0
    evidence_weight = np.clip(
        base_weight / max(median, 1e-6),
        0.05,
        4.0,
    )
    return {
        "cell_id": cell_id.astype(np.int32),
        "cell_occupancy": occupancy.astype(np.int32),
        "uncertainty_reliability": uncertainty_reliability,
        "evidence_weight": evidence_weight,
    }
