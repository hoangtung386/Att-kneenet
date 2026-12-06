"""Student ViT-3D — model **chỉ dùng ảnh** (tùy chọn nhận sớm metadata series)."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from knee_mri.config.schema import Config
from knee_mri.models.student.blocks import AttentionBlock, sinusoidal_position_embedding_3d


def grid_size(
    volume_shape: tuple[int, int, int], patch_size: tuple[int, int, int]
) -> tuple[int, int, int]:
    """Số patch theo từng chiều khi patchify volume."""
    for axis, (extent, patch) in enumerate(zip(volume_shape, patch_size, strict=True)):
        if extent % patch != 0:
            raise ValueError(
                f"Chiều {axis} của volume ({extent}) không chia hết cho patch ({patch}). "
                "Hãy chỉnh data.volume_size/data.max_slices hoặc model.patch_size."
            )
    depth, height, width = (
        extent // patch for extent, patch in zip(volume_shape, patch_size, strict=True)
    )
    return depth, height, width


class ViT3DStudent(nn.Module):
    """Vision Transformer 3D nhẹ, học từ hai teacher qua knowledge distillation."""

    def __init__(self, cfg: Config, *, in_channels: int = 1) -> None:
        super().__init__()
        self.patch_size = cfg.model.patch_size
        self.volume_shape = cfg.data.target_shape
        self.grid = grid_size(self.volume_shape, self.patch_size)
        self.dim = cfg.model.student_dim
        self.pooling = cfg.model.pooling
        self.early_metadata = bool(cfg.model.early_metadata and cfg.model.use_metadata)

        num_patches = math.prod(self.grid)
        self.num_patches = num_patches

        self.patch_embed = nn.Conv3d(
            in_channels,
            self.dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.meta_embed = (
            nn.Linear(cfg.model.metadata_dim, self.dim) if self.early_metadata else None
        )
        self.meta_pos = nn.Parameter(torch.zeros(1, 1, self.dim)) if self.early_metadata else None
        self.pos_embed = nn.Parameter(sinusoidal_position_embedding_3d(self.grid, self.dim))
        self.dropout = nn.Dropout(cfg.model.student_dropout)
        self.blocks = nn.ModuleList(
            AttentionBlock(
                self.dim,
                cfg.model.student_heads,
                cfg.model.student_mlp_dim,
                dropout=cfg.model.student_dropout,
            )
            for _ in range(cfg.model.student_depth)
        )
        self.norm = nn.LayerNorm(self.dim)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.meta_pos is not None:
            nn.init.trunc_normal_(self.meta_pos, std=0.02)
        self.apply(self._init_weights)

    @property
    def num_prefix_tokens(self) -> int:
        """Số token đầu chuỗi không phải patch (1 cho CLS, hoặc 2 nếu có early metadata)."""
        return 2 if self.early_metadata else 1

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        volume: Tensor,
        metadata: Tensor | None = None,
        *,
        return_attn: bool = False,
    ) -> tuple[Tensor, list[Tensor]]:
        """Trích đặc trưng mức volume ``(B, dim)`` và tùy chọn attention của từng khối."""
        if volume.shape[-3:] != self.volume_shape:
            raise ValueError(
                f"Student mong đợi volume {self.volume_shape}, "
                f"nhận được {tuple(volume.shape[-3:])}. "
                "Mọi volume phải đi qua build_volume() để đảm bảo shape cố định."
            )

        patch_tokens = self.patch_embed(volume).flatten(2).transpose(1, 2)  # (B, N, D)
        cls = self.cls_token.expand(patch_tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, patch_tokens], dim=1) + self.pos_embed

        prefix = 1
        if self.meta_embed is not None and self.meta_pos is not None and metadata is not None:
            meta_token = self.meta_embed(metadata).unsqueeze(1) + self.meta_pos
            tokens = torch.cat([tokens[:, :1], meta_token, tokens[:, 1:]], dim=1)
            prefix = 2

        tokens = self.dropout(tokens)

        attentions: list[Tensor] = []
        for block in self.blocks:
            tokens, weights = block(tokens, return_attn=return_attn)
            if return_attn and weights is not None:
                attentions.append(weights)

        pooled = tokens[:, 0] if self.pooling == "cls" else tokens[:, prefix:].mean(dim=1)
        return self.norm(pooled), attentions

    def extra_repr(self) -> str:
        return (
            f"volume_shape={self.volume_shape}, patch_size={self.patch_size}, "
            f"grid={self.grid}, num_patches={self.num_patches}, dim={self.dim}, "
            f"early_metadata={self.early_metadata}"
        )


__all__ = ["ViT3DStudent", "grid_size"]
