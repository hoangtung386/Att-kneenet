"""Student 2.5D dùng backbone pretrain (``timm``) + Attention Pooling dọc trục lát cắt.

Thay vì huấn luyện một ViT-3D 35M tham số từ đầu trên ~4.300 study, kiến trúc này
nhóm 3 lát cắt kề nhau ``(d-1, d, d+1)`` thành 3 kênh RGB đưa vào encoder 2D đã
pretrain (ConvNeXt / Swin / EVA / ResNet), rồi gom dọc trục lát bằng Attention
Pooling kèm positional embedding theo độ sâu và điều kiện metadata sớm.
"""

from __future__ import annotations

from typing import cast

import timm
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from knee_mri.config.schema import Config


class Backbone25DStudent(nn.Module):
    """Encoder 2.5D pretrain nhận volume ``(B, 1, D, H, W)`` → ``(B, student_dim)``."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.volume_shape = cfg.data.target_shape
        self.dim = cfg.model.student_dim
        self.timm_name = cfg.model.timm_name
        self.early_metadata = bool(cfg.model.early_metadata and cfg.model.use_metadata)
        self.grid = (self.volume_shape[0], 1, 1)

        self.encoder = timm.create_model(
            cfg.model.timm_name,
            pretrained=cfg.model.pretrained,
            num_classes=0,
            in_chans=3,
        )
        enc_dim = int(cast(int, self.encoder.num_features))
        self.proj: nn.Module = (
            nn.Linear(enc_dim, self.dim) if enc_dim != self.dim else nn.Identity()
        )
        self.depth_pos = nn.Parameter(torch.zeros(1, self.volume_shape[0], self.dim))
        self.meta_embed = (
            nn.Linear(cfg.model.metadata_dim, self.dim) if self.early_metadata else None
        )
        self.slice_attn = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.norm = nn.LayerNorm(self.dim)
        nn.init.trunc_normal_(self.depth_pos, std=0.02)

    @staticmethod
    def _to_25d_triplets(volume: Tensor) -> Tensor:
        """Đổi ``(B, 1, D, H, W)`` thành ``(B, D, 3, H, W)`` gồm 3 lát kề ``(d-1, d, d+1)``."""
        slices = volume[:, 0]  # (B, D, H, W)
        padded = F.pad(slices, (0, 0, 0, 0, 1, 1), mode="replicate")
        return torch.stack([padded[:, :-2], padded[:, 1:-1], padded[:, 2:]], dim=2)

    def forward(
        self,
        volume: Tensor,
        metadata: Tensor | None = None,
        *,
        return_attn: bool = False,
    ) -> tuple[Tensor, list[Tensor]]:
        """Trích đặc trưng mức series ``(B, dim)`` và tùy chọn trọng số lát ``[(B, D)]``."""
        if volume.shape[-3:] != self.volume_shape:
            raise ValueError(
                f"Student mong đợi volume {self.volume_shape}, "
                f"nhận được {tuple(volume.shape[-3:])}. "
                "Mọi volume phải đi qua build_volume() để đảm bảo shape cố định."
            )

        batch_size, _, depth, height, width = volume.shape
        triplets = self._to_25d_triplets(volume).reshape(batch_size * depth, 3, height, width)
        slice_feats = self.proj(self.encoder(triplets)).reshape(batch_size, depth, self.dim)
        slice_feats = slice_feats + self.depth_pos[:, :depth]

        if self.meta_embed is not None and metadata is not None:
            slice_feats = slice_feats + self.meta_embed(metadata).unsqueeze(1)

        weights = torch.softmax(self.slice_attn(slice_feats), dim=1)  # (B, D, 1)
        pooled = (slice_feats * weights).sum(dim=1)
        attentions = [weights.squeeze(-1)] if return_attn else []
        return self.norm(pooled), attentions

    def extra_repr(self) -> str:
        return (
            f"timm_name={self.timm_name!r}, volume_shape={self.volume_shape}, "
            f"dim={self.dim}, early_metadata={self.early_metadata}"
        )


__all__ = ["Backbone25DStudent"]
