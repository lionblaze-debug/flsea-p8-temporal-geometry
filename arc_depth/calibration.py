from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import tifffile


@dataclass
class FlseaCalibration:
    left_k: np.ndarray
    left_dist: np.ndarray
    right_k: np.ndarray
    right_dist: np.ndarray
    width: int
    height: int
    fps: float
    stereo_t_c1_c2: Optional[np.ndarray]


def _real(fs: cv2.FileStorage, key: str) -> float:
    node = fs.getNode(key)
    if node.empty():
        raise KeyError(f"Missing calibration key: {key}")
    return float(node.real())


def load_flsea_calibration(path: Path) -> FlseaCalibration:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise OSError(f"Could not open calibration file: {path}")

    def camera(prefix: str) -> Tuple[np.ndarray, np.ndarray]:
        k = np.array(
            [
                [_real(fs, f"{prefix}.fx"), 0.0, _real(fs, f"{prefix}.cx")],
                [0.0, _real(fs, f"{prefix}.fy"), _real(fs, f"{prefix}.cy")],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist = np.array(
            [
                _real(fs, f"{prefix}.k1"),
                _real(fs, f"{prefix}.k2"),
                _real(fs, f"{prefix}.p1"),
                _real(fs, f"{prefix}.p2"),
            ],
            dtype=np.float64,
        )
        return k, dist

    left_k, left_dist = camera("camera_lft")
    right_k, right_dist = camera("camera_rgt")
    width = int(_real(fs, "camera.width"))
    height = int(_real(fs, "camera.height"))
    fps = _real(fs, "camera.fps")
    stereo_node = fs.getNode("Stereo.T_c1_c2")
    stereo_t = stereo_node.mat() if not stereo_node.empty() else None
    fs.release()

    return FlseaCalibration(
        left_k=left_k,
        left_dist=left_dist,
        right_k=right_k,
        right_dist=right_dist,
        width=width,
        height=height,
        fps=fps,
        stereo_t_c1_c2=stereo_t,
    )


def _detect_chessboard(
    gray: np.ndarray, pattern: Tuple[int, int]
) -> Optional[np.ndarray]:
    flags = 0
    flags |= getattr(cv2, "CALIB_CB_EXHAUSTIVE", 0)
    flags |= getattr(cv2, "CALIB_CB_ACCURACY", 0)
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags)
        if ok and corners is not None:
            return corners

    ok, corners = cv2.findChessboardCorners(
        gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not ok or corners is None:
        return None
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        40,
        0.001,
    )
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def evaluate_yaml_calibration(
    root: Path,
    side: str = "LFT",
    pattern: Tuple[int, int] = (7, 5),
    max_images: int = 80,
    threshold_px: float = 1.5,
) -> Dict[str, object]:
    calibration_path = root / "calibration" / "dive1_2025_recalc.yaml"
    calib = load_flsea_calibration(calibration_path)
    image_dir = root / "calibration" / "imgs" / side
    images = sorted(image_dir.glob("*.tif"))
    if not images:
        raise FileNotFoundError(f"No calibration images in {image_dir}")

    if max_images > 0 and len(images) > max_images:
        stride = max(1, len(images) // max_images)
        images = images[::stride][:max_images]

    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : pattern[0], 0 : pattern[1]].T.reshape(-1, 2)
    k = calib.left_k if side == "LFT" else calib.right_k
    dist = calib.left_dist if side == "LFT" else calib.right_dist

    errors = []
    detected = 0
    failed = []
    for image_path in images:
        image = tifffile.imread(str(image_path))
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        corners = _detect_chessboard(gray, pattern)
        if corners is None:
            failed.append(image_path.name)
            continue
        detected += 1
        ok, rvec, tvec = cv2.solvePnP(
            objp, corners, k, dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            failed.append(image_path.name)
            continue
        projected, _ = cv2.projectPoints(objp, rvec, tvec, k, dist)
        residual = projected.reshape(-1, 2) - corners.reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
        errors.append(rms)

    errors_arr = np.asarray(errors, dtype=np.float64)
    if errors_arr.size == 0:
        raise RuntimeError("No calibration image produced a valid chessboard pose")

    median = float(np.median(errors_arr))
    p90 = float(np.percentile(errors_arr, 90))
    p95 = float(np.percentile(errors_arr, 95))
    strict_passed = bool(p95 <= threshold_px)
    robust_passed = bool(
        detected >= 20 and median <= 0.5 and p90 <= 1.0
    )
    result: Dict[str, object] = {
        "side": side,
        "pattern": list(pattern),
        "images_requested": len(images),
        "detected": detected,
        "detection_rate": float(detected / len(images)),
        "median_reprojection_px": median,
        "p90_reprojection_px": p90,
        "p95_reprojection_px": p95,
        "max_reprojection_px": float(np.max(errors_arr)),
        "threshold_px": threshold_px,
        "strict_passed": strict_passed,
        "robust_passed": robust_passed,
        "passed": robust_passed,
        "failed_images": failed[:20],
        "left_k": calib.left_k.tolist(),
        "left_dist": calib.left_dist.tolist(),
        "right_k": calib.right_k.tolist(),
        "right_dist": calib.right_dist.tolist(),
        "width": calib.width,
        "height": calib.height,
        "fps": calib.fps,
    }
    if calib.stereo_t_c1_c2 is not None:
        t = calib.stereo_t_c1_c2[:3, 3]
        result["stereo_baseline_mm"] = float(np.linalg.norm(t))
    return result

