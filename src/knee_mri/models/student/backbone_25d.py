"""Student 2.5D dùng backbone pretrain (``timm``) + BiGRU dọc trục lát + Attention Pooling."""

from __future__ import annotations

from typing import cast

import timm
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from knee_mri.config.schema import Config


class Backbone25DStudent(nn.Module):
    """Encoder 2.5D pretrain nhận volume ``(B, 1, D, H, W)`` → ``(B, student_dim)``.

    Kiến trúc theo trục lát cắt:
    1. Nhóm 3 lát kề ``(d-1, d, d+1)`` → 3 kênh RGB qua encoder 2D pretrain (``timm``).
    2. Cộng ``depth_pos`` và (tùy chọn) ``early_metadata``.
    3. Chạy BiGRU 1–2 tầng (``model.slice_seq_layers > 0``) kèm kết nối dư để học
       tính liên tục 3D giữa các lát kề nhau (đặc biệt quan trọng cho ACL/sụn chêm).
    4. Gom dọc trục D bằng Attention Pooling.
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.volume_shape = cfg.data.target_shape
        self.dim = cfg.model.student_dim
        self.timm_name = cfg.model.timm_name
        self.early_metadata = bool(cfg.model.early_metadata and cfg.model.use_metadata)
        self.seq_layers = cfg.model.slice_seq_layers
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

        self.slice_seq: nn.GRU | None = None
        self.seq_norm: nn.LayerNorm | None = None
        if self.seq_layers > 0:
            if self.dim % 2 != 0:
                raise ValueError(f"student_dim={self.dim} phải chẵn để dùng BiGRU.")
            self.slice_seq = nn.GRU(
                input_size=self.dim,
                hidden_size=self.dim // 2,
                num_layers=self.seq_layers,
                batch_first=True,
                bidirectional=True,
                dropout=cfg.model.student_dropout if self.seq_layers > 1 else 0.0,
            )
            self.seq_norm = nn.LayerNorm(self.dim)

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

        if self.slice_seq is not None and self.seq_norm is not None:
            seq_out, _ = self.slice_seq(slice_feats)
            slice_feats = self.seq_norm(slice_feats + seq_out)

        weights = torch.softmax(self.slice_attn(slice_feats), dim=1)  # (B, D, 1)
        pooled = (slice_feats * weights).sum(dim=1)
        attentions = [weights.squeeze(-1)] if return_attn else []
        return self.norm(pooled), attentions

    def extra_repr(self) -> str:
        return (
            f"timm_name={self.timm_name!r}, volume_shape={self.volume_shape}, "
            f"dim={self.dim}, seq_layers={self.seq_layers}, early_metadata={self.early_metadata}"
        )


__all__ = ["Backbone25DStudent"]
