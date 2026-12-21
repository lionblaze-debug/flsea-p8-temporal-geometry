from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset


def build_undistort_maps(
    base_k: np.ndarray,
    distortion: np.ndarray,
    src_width: int,
    src_height: int,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    scaled = np.asarray(base_k, dtype=np.float64).copy()
    scaled[0, :] *= float(width) / float(src_width)
    scaled[1, :] *= float(height) / float(src_height)
    return cv2.initUndistortRectifyMap(
        scaled,
        np.asarray(distortion, dtype=np.float64),
        None,
        scaled,
        (width, height),
        cv2.CV_32FC1,
    )


def load_rgb(
    path: Path,
    height: int,
    width: int,
    undistort_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> torch.Tensor:
    image = tifffile.imread(str(path))
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    if undistort_maps is not None:
        image = cv2.remap(
            image,
            undistort_maps[0],
            undistort_maps[1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    image = image.astype(np.float32) / 255.0
    return torch.from_numpy(image.transpose(2, 0, 1))


def load_depth(
    path: Path,
    height: int,
    width: int,
    undistort_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> torch.Tensor:
    depth = tifffile.imread(str(path)).astype(np.float32)
    depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
    if undistort_maps is not None:
        depth = cv2.remap(
            depth,
            undistort_maps[0],
            undistort_maps[1],
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return torch.from_numpy(depth[None])


def scaled_k(k: np.ndarray, src_width: int, src_height: int, width: int, height: int) -> torch.Tensor:
    out = np.array(k, dtype=np.float32, copy=True)
    out[0, :] *= float(width) / float(src_width)
    out[1, :] *= float(height) / float(src_height)
    return torch.from_numpy(out)


def load_stereo_pair_tensors(
    path: Path,
    width: int,
    height: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pairs = torch.zeros((256, 2), dtype=torch.long)
    targets = torch.zeros((256,), dtype=torch.float32)
    masks = torch.zeros((256,), dtype=torch.float32)
    kinds = torch.zeros((256,), dtype=torch.long)
    if not path.exists():
        return pairs, targets, masks, kinds
    with np.load(path) as sparse:
        if "pair_source_indices" not in sparse.files:
            return pairs, targets, masks, kinds
        source_indices = sparse["pair_source_indices"].astype(np.int64)
        pair_target = (
            sparse["pair_target"].astype(np.float32)
            if "pair_target" in sparse.files
            else np.empty((0,), dtype=np.float32)
        )
        pair_kind = (
            sparse["pair_kind"].astype(np.int64)
            if "pair_kind" in sparse.files
            else np.empty((0,), dtype=np.int64)
        )
        points = sparse["points"].astype(np.float32)
        source_height = int(sparse["height"])
        source_width = int(sparse["width"])
    if len(source_indices) == 0:
        return pairs, targets, masks, kinds
    points[:, 0] *= width / max(source_width, 1)
    points[:, 1] *= height / max(source_height, 1)
    count = min(len(source_indices), 256)
    source_indices = source_indices[:count]
    pair_target = pair_target[:count]
    pair_kind = pair_kind[:count]
    valid = (
        (source_indices >= 0).all(axis=1)
        & (source_indices < len(points)).all(axis=1)
    )
    source_indices = source_indices[valid]
    pair_target = pair_target[valid]
    pair_kind = pair_kind[valid]
    if len(source_indices) == 0:
        return pairs, targets, masks, kinds
    pair_points = points[source_indices]
    pair_x = np.clip(
        np.round(pair_points[..., 0]).astype(np.int64),
        0,
        width - 1,
    )
    pair_y = np.clip(
        np.round(pair_points[..., 1]).astype(np.int64),
        0,
        height - 1,
    )
    pair_flat = pair_y * width + pair_x
    count = len(pair_flat)
    pairs[:count] = torch.from_numpy(pair_flat)
    targets[:count] = torch.from_numpy(pair_target)
    masks[:count] = 1.0
    kinds[:count] = torch.from_numpy(pair_kind)
    return pairs, targets, masks, kinds


class TrainTripletDataset(Dataset):
    def __init__(
        self,
        root: Path,
        manifest: Path,
        k_values: Tuple[int, ...],
        height: int,
        width: int,
        base_k: np.ndarray,
        src_width: int,
        src_height: int,
        sparse_geometry_root: Optional[Path] = None,
        pair_geometry_root: Optional[Path] = None,
        scale_anchor_root: Optional[Path] = None,
        undistort_maps: Optional[
            Tuple[np.ndarray, np.ndarray]
        ] = None,
    ) -> None:
        self.root = root
        self.height = height
        self.width = width
        self.base_k = base_k
        self.src_width = src_width
        self.src_height = src_height
        self.sparse_geometry_root = sparse_geometry_root
        self.pair_geometry_root = (
            pair_geometry_root
            if pair_geometry_root is not None
            else sparse_geometry_root
        )
        self.scale_anchor_root = scale_anchor_root
        self.undistort_maps = undistort_maps
        with manifest.open("r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        self.records = [r for r in records if int(r["k"]) in k_values]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        target = load_rgb(
            self.root / record["target_image"],
            self.height,
            self.width,
            self.undistort_maps,
        )
        sources = [
            load_rgb(
                self.root / rel,
                self.height,
                self.width,
                self.undistort_maps,
            )
            for rel in record["source_images"]
        ]
        k = scaled_k(
            self.base_k,
            self.src_width,
            self.src_height,
            self.width,
            self.height,
        )
        sparse_depth = torch.zeros((1, self.height, self.width))
        sparse_mask = torch.zeros((1, self.height, self.width))
        sparse_edge = torch.zeros((1, self.height, self.width))
        stereo_pairs = torch.zeros((256, 2), dtype=torch.long)
        stereo_pair_target = torch.zeros((256,))
        stereo_pair_mask = torch.zeros((256,))
        stereo_pair_kind = torch.zeros((256,), dtype=torch.long)
        temporal_depth = torch.zeros((1, self.height, self.width))
        temporal_weight = torch.zeros((1, self.height, self.width))
        scale_depth = torch.zeros((1, self.height, self.width))
        scale_mask = torch.zeros((1, self.height, self.width))
        if self.sparse_geometry_root is not None:
            sparse_path = (
                self.sparse_geometry_root
                / Path(record["target_image"]).with_suffix(".npz")
            )
            if sparse_path.exists():
                with np.load(sparse_path) as sparse:
                    points = sparse["points"].astype(np.float32)
                    point_depth = sparse["depth"].astype(np.float32)
                    confidence = sparse["confidence"].astype(np.float32)
                    edge_score = (
                        sparse["edge_score"].astype(np.float32)
                        if "edge_score" in sparse.files
                        else np.zeros_like(confidence)
                    )
                    source_height = int(sparse["height"])
                    source_width = int(sparse["width"])
                    temporal_map = (
                        sparse["track_depth_map"].astype(np.float32)
                        if "track_depth_map" in sparse.files
                        else np.zeros(
                            (source_height, source_width),
                            dtype=np.float32,
                        )
                    )
                    temporal_weight_map = (
                        sparse["track_weight_map"].astype(np.float32)
                        if "track_weight_map" in sparse.files
                        else np.zeros_like(temporal_map)
                    )
                points[:, 0] *= self.width / max(source_width, 1)
                points[:, 1] *= self.height / max(source_height, 1)
                x = np.clip(points[:, 0].round().astype(int), 0, self.width - 1)
                y = np.clip(points[:, 1].round().astype(int), 0, self.height - 1)
                valid = (
                    np.isfinite(point_depth)
                    & np.isfinite(confidence)
                    & (point_depth > 0)
                    & (confidence > 0)
                )
                sparse_depth[0, torch.from_numpy(y[valid]), torch.from_numpy(x[valid])] = (
                    torch.from_numpy(point_depth[valid])
                )
                sparse_mask[0, torch.from_numpy(y[valid]), torch.from_numpy(x[valid])] = (
                    torch.from_numpy(confidence[valid])
                )
                sparse_edge[0, torch.from_numpy(y[valid]), torch.from_numpy(x[valid])] = (
                    torch.from_numpy(edge_score[valid])
                )
                if temporal_map.shape != (self.height, self.width):
                    temporal_map = cv2.resize(
                        temporal_map,
                        (self.width, self.height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    temporal_weight_map = cv2.resize(
                        temporal_weight_map,
                        (self.width, self.height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                temporal_depth[0] = torch.from_numpy(temporal_map)
                temporal_weight[0] = torch.from_numpy(
                    temporal_weight_map
                )
        if self.pair_geometry_root is not None:
            pair_path = (
                self.pair_geometry_root
                / Path(record["target_image"]).with_suffix(".npz")
            )
            (
                stereo_pairs,
                stereo_pair_target,
                stereo_pair_mask,
                stereo_pair_kind,
            ) = load_stereo_pair_tensors(
                pair_path,
                self.width,
                self.height,
            )
        if self.scale_anchor_root is not None:
            anchor_path = (
                self.scale_anchor_root
                / Path(record["target_image"]).with_suffix(".npz")
            )
            if anchor_path.exists():
                with np.load(anchor_path) as anchors:
                    points = anchors["points"].astype(np.float32)
                    point_depth = anchors["depth"].astype(np.float32)
                    confidence = anchors["confidence"].astype(np.float32)
                x = np.clip(
                    np.round(points[:, 0] * self.width).astype(int),
                    0,
                    self.width - 1,
                )
                y = np.clip(
                    np.round(points[:, 1] * self.height).astype(int),
                    0,
                    self.height - 1,
                )
                valid = (
                    np.isfinite(point_depth)
                    & np.isfinite(confidence)
                    & (point_depth > 0)
                    & (confidence > 0)
                )
                scale_depth[0, torch.from_numpy(y[valid]), torch.from_numpy(x[valid])] = (
                    torch.from_numpy(point_depth[valid])
                )
                scale_mask[0, torch.from_numpy(y[valid]), torch.from_numpy(x[valid])] = (
                    torch.from_numpy(confidence[valid])
                )
        return {
            "target": target,
            "sources": torch.stack(sources, dim=0),
            "k": k,
            "scene": record["scene"],
            "sparse_depth": sparse_depth,
            "sparse_mask": sparse_mask,
            "sparse_edge_mask": sparse_edge,
            "stereo_pairs": stereo_pairs,
            "stereo_pair_target": stereo_pair_target,
            "stereo_pair_mask": stereo_pair_mask,
            "stereo_pair_kind": stereo_pair_kind,
            "temporal_track_depth": temporal_depth,
            "temporal_track_weight": temporal_weight,
            "scale_depth": scale_depth,
            "scale_mask": scale_mask,
        }


class EvalDataset(Dataset):
    def __init__(
        self,
        root: Path,
        manifest: Path,
        height: int,
        width: int,
        undistort_maps: Optional[
            Tuple[np.ndarray, np.ndarray]
        ] = None,
    ) -> None:
        self.root = root
        self.height = height
        self.width = width
        self.undistort_maps = undistort_maps
        with manifest.open("r", encoding="utf-8") as handle:
            self.records = [json.loads(line) for line in handle if line.strip()]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        image = load_rgb(
            self.root / record["image"],
            self.height,
            self.width,
            self.undistort_maps,
        )
        depth = load_depth(
            self.root / record["depth"],
            self.height,
            self.width,
            self.undistort_maps,
        )
        return {
            "image": image,
            "depth": depth,
            "scene": record["scene"],
            "frame_id": int(record["frame_id"]),
        }

