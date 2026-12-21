from __future__ import annotations

from typing import Dict, Iterable, Sequence

import cv2
import numpy as np
from scipy.stats import rankdata, spearmanr


EPS = 1e-6
PHYSICAL_CANDIDATES = (
    "red_deficit",
    "ulap_log",
    "dark_channel_depth",
    "brightness_veil",
    "saturation_deficit",
    "red_fraction_deficit",
)


def _as_rgb_float(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.dtype == np.uint8:
        array = array.astype(np.float32) / 255.0
    elif array.dtype == np.uint16:
        array = array.astype(np.float32) / 65535.0
    else:
        array = array.astype(np.float32)
        if float(np.nanmax(array)) > 1.5:
            array = array / 255.0
    return np.clip(array, 0.0, 1.0)


def _background_light(image: np.ndarray) -> np.ndarray:
    flat = image.reshape(-1, 3)
    intensity = flat.mean(axis=1)
    count = max(1, int(np.ceil(flat.shape[0] * 0.001)))
    top = np.argpartition(intensity, -count)[-count:]
    return np.quantile(flat[top], 0.9, axis=0).clip(0.05, 1.0)


def physical_order_candidates(image: np.ndarray) -> Dict[str, np.ndarray]:
    """Return fixed, GT-free scalar maps where larger means farther.

    All constants are fixed before evaluation. The first candidate is the
    preregistered red-attenuation ordering hypothesis; the remaining maps are
    controls, not alternatives selected using depth labels.
    """
    rgb = _as_rgb_float(image)
    red = rgb[..., 0]
    green = rgb[..., 1]
    blue = rgb[..., 2]
    green_blue = 0.5 * (green + blue)
    mean_rgb = rgb.mean(axis=2)

    red_deficit = np.log(green_blue + EPS) - np.log(red + EPS)
    ulap = np.maximum(green, blue) - red
    ulap_log = np.log1p(np.clip(ulap, 0.0, None))

    background = _background_light(rgb)
    normalized = rgb / background.reshape(1, 1, 3)
    dark_channel = normalized.min(axis=2)
    transmission = 1.0 - 0.95 * np.clip(dark_channel, 0.0, 0.99)
    dark_channel_depth = 1.0 - transmission

    saturation = (rgb.max(axis=2) - rgb.min(axis=2)) / np.maximum(
        rgb.max(axis=2),
        EPS,
    )
    return {
        "red_deficit": red_deficit.astype(np.float32),
        "ulap_log": ulap_log.astype(np.float32),
        "dark_channel_depth": dark_channel_depth.astype(np.float32),
        "brightness_veil": mean_rgb.astype(np.float32),
        "saturation_deficit": (1.0 - saturation).astype(np.float32),
        "red_fraction_deficit": (
            np.log(mean_rgb + EPS) - np.log(red + EPS)
        ).astype(np.float32),
    }


def valid_image_mask(
    image: np.ndarray,
    min_intensity: float = 0.02,
    max_intensity: float = 0.98,
) -> np.ndarray:
    rgb = _as_rgb_float(image)
    gray = rgb.mean(axis=2)
    return (
        np.isfinite(gray)
        & (gray >= min_intensity)
        & (rgb.max(axis=2) <= max_intensity)
    )


def safe_rank01(values: np.ndarray) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    output = np.zeros(flat.shape, dtype=np.float64)
    finite = np.isfinite(flat)
    if finite.sum() == 0:
        return output
    if finite.sum() == 1:
        output[finite] = 0.5
        return output
    finite_values = flat[finite]
    if float(np.max(finite_values) - np.min(finite_values)) <= 1e-12:
        output[finite] = 0.5
        return output
    output[finite] = (
        rankdata(finite_values, method="average") - 1.0
    ) / (finite.sum() - 1.0)
    return output


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 20:
        return None
    if np.std(a[keep]) <= 1e-12 or np.std(b[keep]) <= 1e-12:
        return None
    value = spearmanr(a[keep], b[keep]).statistic
    return float(value) if np.isfinite(value) else None


def auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    keep = np.isfinite(scores)
    labels = labels[keep]
    scores = scores[keep]
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives < 20 or negatives < 20:
        return None
    ranks = rankdata(scores, method="average")
    value = (
        ranks[labels].sum() - positives * (positives + 1) / 2.0
    ) / (positives * negatives)
    return float(value) if np.isfinite(value) else None


def pairwise_order_consistency(
    score: np.ndarray,
    depth: np.ndarray,
    num_pairs: int,
    seed: int,
    minimum_log_depth_gap: float = np.log(1.15),
    confident_rank_gap: float = 0.10,
) -> dict[str, float | int | None]:
    if score.size < 2:
        return {
            "requested_pairs": int(num_pairs),
            "valid_pairs": 0,
            "consistency": None,
            "confident_pair_fraction": None,
            "confident_consistency": None,
        }
    rng = np.random.RandomState(seed)
    first = rng.randint(0, score.size, size=num_pairs)
    second = rng.randint(0, score.size, size=num_pairs)
    distinct = first != second
    first = first[distinct]
    second = second[distinct]
    depth_gap = np.abs(np.log(np.maximum(depth[first], EPS)) - np.log(
        np.maximum(depth[second], EPS)
    ))
    keep = np.isfinite(depth_gap) & (depth_gap >= minimum_log_depth_gap)
    if keep.sum() == 0:
        return {
            "requested_pairs": int(num_pairs),
            "valid_pairs": 0,
            "consistency": None,
            "confident_pair_fraction": None,
            "confident_consistency": None,
        }
    first = first[keep]
    second = second[keep]
    score_gap = score[second] - score[first]
    depth_sign = np.sign(depth[second] - depth[first])
    score_sign = np.sign(score_gap)
    correct = score_sign == depth_sign
    confident = np.abs(score_gap) >= confident_rank_gap
    return {
        "requested_pairs": int(num_pairs),
        "valid_pairs": int(len(first)),
        "consistency": float(correct.mean()),
        "confident_pair_fraction": float(confident.mean()),
        "confident_consistency": (
            float(correct[confident].mean()) if confident.sum() >= 20 else None
        ),
    }


def median_finite(values: Iterable[float | None]) -> float | None:
    finite = [
        float(value)
        for value in values
        if value is not None and np.isfinite(float(value))
    ]
    return float(np.median(finite)) if finite else None


def mean_finite(values: Iterable[float | None]) -> float | None:
    finite = [
        float(value)
        for value in values
        if value is not None and np.isfinite(float(value))
    ]
    return float(np.mean(finite)) if finite else None


def positive_fraction(values: Sequence[float | None]) -> float | None:
    finite = [
        float(value)
        for value in values
        if value is not None and np.isfinite(float(value))
    ]
    return float(np.mean(np.asarray(finite) > 0.0)) if finite else None


def evenly_spaced_rows(
    rows: Sequence[dict],
    maximum: int,
    group_key: str = "scene",
) -> list[dict]:
    if maximum <= 0 or len(rows) <= maximum:
        return list(rows)
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row.get(group_key, "")), []).append(row)
    selected: list[dict] = []
    total = len(rows)
    for group in groups.values():
        count = max(1, round(maximum * len(group) / total))
        if count >= len(group):
            selected.extend(group)
            continue
        indices = np.linspace(0, len(group) - 1, count).round().astype(int)
        selected.extend(group[int(index)] for index in indices)
    if len(selected) > maximum:
        indices = np.linspace(0, len(selected) - 1, maximum).round().astype(int)
        selected = [selected[int(index)] for index in indices]
    return selected


def ridge_residualize(
    values: np.ndarray,
    covariates: np.ndarray,
    groups: np.ndarray,
    folds: int = 5,
    alpha: float = 1.0,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    covariates = np.asarray(covariates, dtype=np.float64)
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    residuals = np.zeros(values.shape, dtype=np.float64)
    if len(unique_groups) < 2:
        return values - np.mean(values)
    n_splits = min(max(2, int(folds)), len(unique_groups))
    assignment = np.arange(len(unique_groups)) % n_splits
    group_to_split = {
        group: int(assignment[index])
        for index, group in enumerate(unique_groups.tolist())
    }
    row_split = np.asarray([group_to_split[group] for group in groups.tolist()])
    for split in range(n_splits):
        test = row_split == split
        train = ~test
        if train.sum() < max(covariates.shape[1] + 2, 20) or test.sum() == 0:
            residuals[test] = values[test] - np.mean(values[train])
            continue
        mean = covariates[train].mean(axis=0, keepdims=True)
        scale = covariates[train].std(axis=0, keepdims=True)
        scale[scale <= 1e-8] = 1.0
        train_x = np.concatenate(
            [
                np.ones((train.sum(), 1), dtype=np.float64),
                (covariates[train] - mean) / scale,
            ],
            axis=1,
        )
        test_x = np.concatenate(
            [
                np.ones((test.sum(), 1), dtype=np.float64),
                (covariates[test] - mean) / scale,
            ],
            axis=1,
        )
        gram = train_x.T @ train_x
        penalty = np.eye(gram.shape[0], dtype=np.float64) * alpha
        penalty[0, 0] = 0.0
        try:
            coefficients = np.linalg.solve(
                gram + penalty,
                train_x.T @ values[train],
            )
        except np.linalg.LinAlgError:
            coefficients = np.linalg.lstsq(
                train_x,
                values[train],
                rcond=1e-6,
            )[0]
        residuals[test] = values[test] - test_x @ coefficients
    return residuals


def epipolar_distance(
    essential: np.ndarray,
    points_a: np.ndarray,
    points_b: np.ndarray,
) -> np.ndarray:
    homogeneous_a = np.concatenate(
        [points_a, np.ones((len(points_a), 1), dtype=np.float64)],
        axis=1,
    )
    homogeneous_b = np.concatenate(
        [points_b, np.ones((len(points_b), 1), dtype=np.float64)],
        axis=1,
    )
    lines_b = homogeneous_b @ essential
    lines_a = homogeneous_a @ essential.T
    numerator = np.abs(
        np.sum(homogeneous_b * (homogeneous_a @ essential.T), axis=1)
    )
    denominator = np.sqrt(
        np.square(lines_a[:, 0])
        + np.square(lines_a[:, 1])
        + np.square(lines_b[:, 0])
        + np.square(lines_b[:, 1])
        + EPS
    )
    return numerator / denominator


def rectified_column_flow_score(
    disparity: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    score = np.zeros_like(disparity, dtype=np.float32)
    score[valid] = disparity[valid]
    return score


def resize_distortion_geometry(
    image: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    scaled = np.array(camera_matrix, dtype=np.float64, copy=True)
    source_height, source_width = image.shape[:2]
    scaled[0, :] *= float(width) / float(source_width)
    scaled[1, :] *= float(height) / float(source_height)
    undistorted = cv2.undistort(resized, scaled, distortion)
    return undistorted, scaled, np.asarray(distortion, dtype=np.float64)
