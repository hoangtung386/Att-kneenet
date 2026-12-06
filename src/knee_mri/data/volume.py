"""Dựng volume 3D chuẩn hóa, kích thước **cố định** từ một series DICOM.

Bất biến trung tâm của toàn bộ pipeline::

    build_volume(...).shape == cfg.data.target_shape
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from knee_mri.config.schema import DataCfg
from knee_mri.data.dicom_io import read_series
from knee_mri.data.normalize import normalize, resize_volume, resize_volume_preserve_depth
from knee_mri.utils.mask import roi_crop

#: Đọc dư một ít lát so với ``max_slices`` trước khi lấy mẫu/nội suy dọc trục D.
_READ_SLICE_MULTIPLIER: int = 3


def build_volume(
    series_dir: Path,
    cfg: DataCfg,
    *,
    mask: np.ndarray | None = None,
    roi_margin: int = 4,
) -> np.ndarray:
    """Đọc một series DICOM thành volume chuẩn hóa có shape cố định."""
    raw = read_series(series_dir, max_slices=cfg.max_slices * _READ_SLICE_MULTIPLIER)
    if mask is not None:
        raw = roi_crop(raw, mask, margin=roi_margin)

    if cfg.depth_mode == "preserve":
        resized = resize_volume_preserve_depth(raw, cfg.target_shape)
    else:
        resized = resize_volume(raw, cfg.target_shape)
    volume = normalize(resized, cfg.norm_mode)

    if volume.shape != cfg.target_shape:  # pragma: no cover - bất biến, không nên xảy ra
        raise AssertionError(
            f"build_volume vi phạm bất biến shape: {volume.shape} != {cfg.target_shape}"
        )
    return volume


def empty_volume(cfg: DataCfg) -> np.ndarray:
    """Volume rỗng đúng shape, dùng khi một study không có series đọc được."""
    return np.zeros(cfg.target_shape, dtype=np.float32)


def middle_slices(volume: np.ndarray, count: int) -> np.ndarray:
    """Lấy ``count`` lát cắt phân bố đều quanh giữa volume."""
    depth = volume.shape[0]
    count = max(1, min(count, depth))
    lo = depth / 2 - depth / 4
    hi = depth / 2 + depth / 4
    indices = np.clip(np.linspace(lo, hi, count).round().astype(int), 0, depth - 1)
    return volume[indices]


__all__ = ["build_volume", "empty_volume", "middle_slices"]
