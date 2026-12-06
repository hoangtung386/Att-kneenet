"""Hai teacher của pipeline: 3DINO-ViT cho ảnh, text/VLM encoder cho tri thức từ report."""

from __future__ import annotations

from knee_mri.config.schema import Config
from knee_mri.models.teachers.dino3d import Dino3DTeacher, DinoUnavailableError
from knee_mri.models.teachers.gemma_guidance import GemmaGuidanceEncoder
from knee_mri.models.teachers.text_guidance import TextGuidanceEncoder

GuidanceEncoder = TextGuidanceEncoder | GemmaGuidanceEncoder


def build_guidance_encoder(cfg: Config, *, device: str = "cuda") -> GuidanceEncoder:
    """Factory dựng encoder sinh guidance theo ``cfg.vlm.guidance_backend``."""
    if cfg.vlm.guidance_backend == "text_encoder":
        return TextGuidanceEncoder(cfg, device=device)
    if cfg.vlm.guidance_backend == "gemma":
        return GemmaGuidanceEncoder(cfg, device=device)
    raise ValueError(f"guidance_backend không được hỗ trợ: {cfg.vlm.guidance_backend!r}")


__all__ = [
    "Dino3DTeacher",
    "DinoUnavailableError",
    "GemmaGuidanceEncoder",
    "GuidanceEncoder",
    "TextGuidanceEncoder",
    "build_guidance_encoder",
]
