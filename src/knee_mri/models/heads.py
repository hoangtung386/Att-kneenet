"""Đầu ra của student: phân loại 12 nhãn (mean hoặc Attention MIL) và các projector."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from knee_mri.config.schema import Config
from knee_mri.constants import METADATA_DIM, NUM_LABELS, PLANES
from knee_mri.data.catalog import SeriesInfo


def make_metadata_vector(series: SeriesInfo) -> list[float]:
    """Mã hóa metadata series thành vector 5 chiều."""
    plane_onehot = [float(series.plane == plane) for plane in PLANES]
    return [*plane_onehot, float(series.fluid_sensitive), float(series.fat_suppression)]


class MetadataEncoder(nn.Module):
    """Nâng vector metadata 5 chiều lên cùng số chiều với đặc trưng ảnh."""

    def __init__(self, out_dim: int, *, in_dim: int = METADATA_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, metadata: Tensor) -> Tensor:
        return self.net(metadata)


class ClassifierHead(nn.Module):
    """Sinh 12 logit mức series từ đặc trưng ảnh, tùy chọn hợp nhất với metadata."""

    def __init__(self, cfg: Config, *, num_labels: int = NUM_LABELS) -> None:
        super().__init__()
        dim = cfg.model.student_dim
        self.use_metadata = cfg.model.use_metadata
        self.metadata_encoder = (
            MetadataEncoder(dim, in_dim=cfg.model.metadata_dim) if self.use_metadata else None
        )
        in_dim = dim * 2 if self.use_metadata else dim
        self.head = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_labels),
        )

    def forward(
        self,
        feature: Tensor,
        metadata: Tensor | None = None,
        counts: Sequence[int] | None = None,
    ) -> Tensor:
        """Trả về logit thô. Nếu có ``counts`` thì gộp trung bình theo study ``(B, C)``."""
        if self.metadata_encoder is not None:
            if metadata is None:
                raise ValueError(
                    "ClassifierHead được cấu hình dùng metadata nhưng không nhận được tensor "
                    "metadata. Đặt model.use_metadata=false nếu muốn bỏ nhánh này."
                )
            feature = torch.cat([feature, self.metadata_encoder(metadata)], dim=-1)
        logits = self.head(feature)
        if counts is None:
            return logits
        from knee_mri.data.collate import pool_per_study

        return pool_per_study(logits, counts)


class StudyAttentionMILHead(nn.Module):
    """Gộp đặc trưng mức series → logits mức study ``(B, C)`` bằng Class-wise Attention MIL.

    Mỗi trong số 12 bệnh lý có một query vector riêng để tự học trọng số chú ý
    vào đúng mặt phẳng và chuỗi xung phù hợp (ví dụ ACL ưu tiên Sagittal,
    Patellofemoral OA ưu tiên Axial).
    """

    def __init__(self, cfg: Config, *, num_labels: int = NUM_LABELS, hidden_dim: int = 256) -> None:
        super().__init__()
        dim = cfg.model.student_dim
        self.num_labels = num_labels
        self.hidden_dim = hidden_dim
        self.use_metadata = cfg.model.use_metadata
        self.metadata_encoder = (
            MetadataEncoder(dim, in_dim=cfg.model.metadata_dim) if self.use_metadata else None
        )
        fused_dim = dim * 2 if self.use_metadata else dim
        self.proj = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.class_queries = nn.Parameter(torch.empty(num_labels, hidden_dim))
        self.class_weights = nn.Parameter(torch.empty(num_labels, hidden_dim))
        self.class_bias = nn.Parameter(torch.zeros(num_labels))
        nn.init.trunc_normal_(self.class_queries, std=0.02)
        nn.init.trunc_normal_(self.class_weights, std=0.02)

    def _encode_series(self, features: Tensor, metadata: Tensor | None) -> Tensor:
        if self.metadata_encoder is not None:
            if metadata is None:
                raise ValueError(
                    "StudyAttentionMILHead được cấu hình dùng metadata nhưng không nhận được "
                    "tensor metadata. Đặt model.use_metadata=false nếu muốn bỏ nhánh này."
                )
            features = torch.cat([features, self.metadata_encoder(metadata)], dim=-1)
        return self.proj(features)

    def _pool_study(self, hidden: Tensor) -> Tensor:
        """hidden: ``(K_series, hidden_dim)`` → logits ``(num_labels,)``."""
        scale = self.hidden_dim**0.5
        attn_logits = torch.einsum("cd,kd->ck", self.class_queries, hidden) / scale
        attn_weights = torch.softmax(attn_logits, dim=-1)  # (C, K)
        pooled = torch.einsum("ck,kd->cd", attn_weights, hidden)  # (C, D)
        return (pooled * self.class_weights).sum(dim=-1) + self.class_bias

    def forward(
        self,
        feature: Tensor,
        metadata: Tensor | None = None,
        counts: Sequence[int] | None = None,
    ) -> Tensor:
        """Trả về logit mức study ``(B, C)``. Khi ``counts=None`` coi mỗi dòng là 1 study."""
        hidden = self._encode_series(feature, metadata)
        if counts is None:
            # Dự đoán độc lập từng series (ví dụ trong compute_cam cho 1 series)
            return torch.einsum("nd,cd->nc", hidden, self.class_weights) + self.class_bias
        from knee_mri.data.collate import split_per_study

        chunks = split_per_study(hidden, counts)
        return torch.stack([self._pool_study(chunk) for chunk in chunks])


ClassifierModule = ClassifierHead | StudyAttentionMILHead


def build_classifier(cfg: Config, *, num_labels: int = NUM_LABELS) -> ClassifierModule:
    """Factory dựng classifier head theo ``cfg.model.study_pooling``."""
    if cfg.model.study_pooling == "attention_mil":
        return StudyAttentionMILHead(cfg, num_labels=num_labels)
    if cfg.model.study_pooling == "mean":
        return ClassifierHead(cfg, num_labels=num_labels)
    raise ValueError(f"study_pooling không được hỗ trợ: {cfg.model.study_pooling!r}")


class KDProjector(nn.Module):
    """Chiếu đặc trưng student sang không gian của teacher để so khớp."""

    def __init__(self, in_dim: int, out_dim: int, *, hidden: int | None = None) -> None:
        super().__init__()
        hidden = hidden or max(in_dim, out_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, feature: Tensor) -> Tensor:
        return self.proj(feature)


class ContrastiveProjector(nn.Module):
    """Chiếu sang không gian contrastive chung với bottleneck tránh overfit rồi L2-normalize."""

    def __init__(self, in_dim: int, out_dim: int, *, hidden: int | None = None) -> None:
        super().__init__()
        hidden = hidden or min(in_dim, max(out_dim, 512))
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, feature: Tensor) -> Tensor:
        return F.normalize(self.proj(feature), dim=-1)


__all__ = [
    "ClassifierHead",
    "ClassifierModule",
    "ContrastiveProjector",
    "KDProjector",
    "MetadataEncoder",
    "StudyAttentionMILHead",
    "build_classifier",
    "make_metadata_vector",
]
