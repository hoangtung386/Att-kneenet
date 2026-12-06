"""Class Activation Mapping cho student ViT-3D bằng attention rollout."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from knee_mri.utils.io import save_npy


class NoAttentionError(RuntimeError):
    """Không có ma trận attention nào — quên truyền ``return_attn=True``."""


def attention_rollout(
    attentions: Sequence[Tensor],
    *,
    pooling: str = "cls",
    keep_cls: bool = False,
    skip_prefix_tokens: int = 1,
) -> Tensor:
    """Nhân dồn attention qua các tầng để ra bản đồ quan trọng theo patch.

    * ``pooling="cls"``: lấy dòng của token CLS (``rollout[:, 0, skip_prefix_tokens:]``).
    * ``pooling="mean"``: lấy trung bình cột attention của các patch
      (``rollout[:, skip_prefix_tokens:, skip_prefix_tokens:].mean(dim=1)``),
      khớp với student dùng mean-pooling (sửa lỗi B3).
    """
    if not attentions:
        raise NoAttentionError("Danh sách attention rỗng. Hãy gọi student với return_attn=True.")

    num_tokens = attentions[0].shape[-1]
    device = attentions[0].device
    identity = torch.eye(num_tokens, device=device).unsqueeze(0)
    rollout = identity.clone()

    for attention in attentions:
        averaged = attention.mean(dim=1)  # trung bình các head -> (B, N, N)
        augmented = averaged + identity
        augmented = augmented / augmented.sum(dim=-1, keepdim=True)
        rollout = augmented @ rollout

    if pooling == "mean":
        patch_attention = rollout[:, skip_prefix_tokens:, skip_prefix_tokens:].mean(dim=1)
    elif keep_cls:
        patch_attention = rollout[:, 0]
    else:
        patch_attention = rollout[:, 0, skip_prefix_tokens:]

    return patch_attention / patch_attention.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def attention_to_volume(
    patch_attention: Tensor,
    grid: tuple[int, int, int],
    volume_shape: tuple[int, int, int],
) -> np.ndarray:
    """Trải bản đồ theo patch trở lại độ phân giải voxel."""
    attention = patch_attention.detach().float()
    if attention.ndim == 2:
        attention = attention[0]

    expected = grid[0] * grid[1] * grid[2]
    if attention.numel() != expected:
        raise ValueError(
            f"Số patch không khớp: attention có {attention.numel()} phần tử, "
            f"grid {grid} cần {expected}."
        )

    volume = attention.reshape(1, 1, *grid)
    volume = F.interpolate(volume, size=volume_shape, mode="trilinear", align_corners=False)
    array = volume[0, 0].cpu().numpy().astype(np.float32)

    lowest, highest = float(array.min()), float(array.max())
    if highest > lowest:
        array = (array - lowest) / (highest - lowest)
    return array


def save_cam(cam: np.ndarray, study_uid: str, series_uid: str, cam_dir: Path) -> Path:
    """Ghi bản đồ CAM ra ``<cam_dir>/<study>/<series>.npy``."""
    return save_npy(cam.astype(np.float32), cam_dir / study_uid / f"{series_uid}.npy")


__all__ = ["NoAttentionError", "attention_rollout", "attention_to_volume", "save_cam"]
