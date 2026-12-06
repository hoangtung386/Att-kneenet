"""Student models — model chỉ dùng ảnh (+ metadata), chạy độc lập lúc inference."""

from __future__ import annotations

from knee_mri.config.schema import Config
from knee_mri.models.student.backbone_25d import Backbone25DStudent
from knee_mri.models.student.blocks import (
    AttentionBlock,
    sinusoidal_position_embedding,
    sinusoidal_position_embedding_3d,
)
from knee_mri.models.student.dual_stream import DualStreamStudent
from knee_mri.models.student.lora import LoRALinear, inject_lora
from knee_mri.models.student.vit3d import ViT3DStudent, grid_size

StudentModel = ViT3DStudent | Backbone25DStudent | DualStreamStudent


def build_student(cfg: Config) -> StudentModel:
    """Factory dựng student backbone theo ``cfg.model.backbone``."""
    if cfg.model.backbone == "backbone_25d":
        return Backbone25DStudent(cfg)
    if cfg.model.backbone == "dual_stream":
        return DualStreamStudent(cfg)
    if cfg.model.backbone == "vit3d":
        return ViT3DStudent(cfg)
    raise ValueError(f"Backbone không được hỗ trợ: {cfg.model.backbone!r}")


__all__ = [
    "AttentionBlock",
    "Backbone25DStudent",
    "DualStreamStudent",
    "LoRALinear",
    "StudentModel",
    "ViT3DStudent",
    "build_student",
    "grid_size",
    "inject_lora",
    "sinusoidal_position_embedding",
    "sinusoidal_position_embedding_3d",
]
