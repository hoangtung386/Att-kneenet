"""Kiến trúc lai 2 nhánh: 2.5D High-Res (ConvNeXt + BiGRU) + 3DINO-ViT LoRA.

* **Nhánh 1 (2.5D độ phân giải cao):** :class:`Backbone25DStudent` xử lý trực
  tiếp volume ``256×256``–``384×384`` kèm BiGRU dọc lát để bắt các tổn thương
  mảnh 1–3 mm (rách sụn chêm, đứt ACL bán phần, khuyết sụn).
* **Nhánh 2 (Ngữ cảnh 3D toàn cục):** 3DINO-ViT đóng băng + LoRA rank 8 trên
  ``lora_last_blocks`` block cuối, nhận volume resize về ``dino.input_size³``
  (112³) để bắt các tổn thương lan tỏa (tràn dịch, phù tủy xương, thoái hóa).
* **Gated Fusion:** Cổng học được tự cân bằng đóng góp hai nhánh theo từng series.
"""

from __future__ import annotations

import sys
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from knee_mri.config.schema import Config
from knee_mri.models.student.backbone_25d import Backbone25DStudent
from knee_mri.models.student.lora import inject_lora
from knee_mri.models.student.vit3d import ViT3DStudent
from knee_mri.models.teachers.dino3d import DinoUnavailableError
from knee_mri.utils.logging import get_logger

logger = get_logger(__name__)


def _load_dino_backbone(cfg: Config) -> nn.Module:
    """Nạp 3DINO-ViT nguyên gốc từ ``vendor/3DINO`` (không sửa code vendor)."""
    code_dir = cfg.paths.dino_code_dir
    weights = cfg.dino.weights_path(cfg.paths.artifacts_root)
    if not code_dir.is_dir() or not weights.is_file():
        raise DinoUnavailableError(
            f"Thiếu repo/weights 3DINO tại {code_dir} / {weights}. "
            "Đặt model.dino_fallback_vit3d=true nếu chỉ chạy test offline."
        )
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))

    from dinov2.configs import load_and_merge_config_3d
    from dinov2.eval.setup import build_model_for_eval

    dino_cfg = load_and_merge_config_3d(cfg.dino.config_name)
    model: nn.Module = build_model_for_eval(dino_cfg, str(weights))
    return model


class DualStreamStudent(nn.Module):
    """Student lai 2 nhánh: 2.5D High-Res + 3DINO-ViT LoRA với Gated Fusion."""

    def __init__(
        self,
        cfg: Config,
        *,
        encoder_3d: nn.Module | None = None,
        encoder_3d_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.volume_shape = cfg.data.target_shape
        self.dim = cfg.model.student_dim
        self.dino_input_size = cfg.dino.input_size

        # Nhánh 1: 2.5D High-Res + BiGRU
        self.stream_25d = Backbone25DStudent(cfg)
        self.grid = self.stream_25d.grid

        # Nhánh 2: 3DINO-ViT + LoRA (hoặc ViT-3D fallback cho test offline)
        self._uses_vit3d_fallback = False
        if encoder_3d is not None:
            self.stream_3d: nn.Module = encoder_3d
            in_3d = encoder_3d_dim or cfg.model.teacher_dim
        elif cfg.model.dino_fallback_vit3d:
            self.stream_3d = ViT3DStudent(cfg)
            self._uses_vit3d_fallback = True
            in_3d = cfg.model.student_dim
        else:
            self.stream_3d = _load_dino_backbone(cfg)
            in_3d = cfg.model.teacher_dim

        injected = inject_lora(
            self.stream_3d,
            rank=cfg.model.lora_rank,
            alpha=cfg.model.lora_alpha,
            last_n_blocks=cfg.model.lora_last_blocks,
        )
        logger.info("DualStreamStudent: đã tiêm LoRA vào %d lớp của nhánh 3D.", injected)

        self.proj_3d: nn.Module = nn.Linear(in_3d, self.dim) if in_3d != self.dim else nn.Identity()
        self.fusion_gate = nn.Sequential(
            nn.Linear(self.dim * 2, self.dim),
            nn.Sigmoid(),
        )
        self.fusion_norm = nn.LayerNorm(self.dim)

    def _forward_3d(self, volume: Tensor, metadata: Tensor | None) -> Tensor:
        if self._uses_vit3d_fallback:
            feat_3d, _ = self.stream_3d(volume, metadata)
            return cast_tensor(feat_3d)
        resized = F.interpolate(
            volume,
            size=(self.dino_input_size,) * 3,
            mode="trilinear",
            align_corners=False,
        )
        raw: Any = self.stream_3d(resized)
        if isinstance(raw, tuple):
            raw = raw[0]
        feat = cast_tensor(raw)
        if feat.ndim > 2:
            feat = feat.mean(dim=tuple(range(1, feat.ndim - 1)))
        return feat

    def forward(
        self,
        volume: Tensor,
        metadata: Tensor | None = None,
        *,
        return_attn: bool = False,
    ) -> tuple[Tensor, list[Tensor]]:
        """Hợp nhất đặc trưng 2.5D và 3D LoRA thành vector ``(B, student_dim)``."""
        feat_25d, attns = self.stream_25d(volume, metadata, return_attn=return_attn)
        feat_3d = self.proj_3d(self._forward_3d(volume, metadata))

        gate = self.fusion_gate(torch.cat([feat_25d, feat_3d], dim=-1))
        fused = gate * feat_25d + (1.0 - gate) * feat_3d
        return self.fusion_norm(fused), attns


def cast_tensor(value: Any) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"Nhánh 3D phải trả về Tensor, nhận được {type(value).__name__}.")
    return value


__all__ = ["DualStreamStudent"]
