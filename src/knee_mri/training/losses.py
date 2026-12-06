"""Các hàm mục tiêu cho huấn luyện student, hỗ trợ Partial-Label U-Ignore (nhãn -1)."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

_EPS: float = 1e-8


def info_nce(
    image_embedding: Tensor,
    text_embedding: Tensor,
    *,
    temperature: float = 0.07,
    negative_text: Tensor | None = None,
    negative_valid: Tensor | None = None,
) -> Tensor:
    """InfoNCE giữa đặc trưng ảnh và guidance text (tùy chọn kèm memory bank)."""
    has_bank = negative_text is not None and negative_text.shape[0] > 0
    if image_embedding.shape[0] < 2 and not has_bank:
        return image_embedding.sum() * 0.0
    logits = image_embedding @ text_embedding.t() / temperature
    targets = torch.arange(logits.shape[0], device=logits.device)
    if not has_bank:
        return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets)) / 2

    assert negative_text is not None
    bank_logits = image_embedding @ negative_text.detach().t() / temperature
    if negative_valid is not None:
        bank_logits = bank_logits.masked_fill(~negative_valid, float("-inf"))
    image_to_text = F.cross_entropy(torch.cat([logits, bank_logits], dim=1), targets)
    if logits.shape[0] < 2:
        return image_to_text
    return (image_to_text + F.cross_entropy(logits.t(), targets)) / 2


def _partial_label_weights(
    targets: Tensor,
    dtype: torch.dtype,
    *,
    ignore_index: float,
    uncertain_weight: float,
) -> tuple[Tensor, Tensor]:
    """Tạo ``(clean_targets, weights)`` cho nhãn 3 trạng thái ``{1, 0, -1}``.

    * Nhãn ``{0, 1}`` có trọng số ``1.0``.
    * Nhãn ``== ignore_index`` (mặc định ``-1``) được đổi thành ``0.0`` với
      trọng số ``uncertain_weight`` (``0.0`` = U-Ignore hoàn toàn; ``0.1–0.2`` =
      U-Zero hạ trọng số nhẹ).
    """
    known = targets != ignore_index
    clean_targets = torch.where(known, targets, torch.zeros_like(targets)).to(dtype)
    weights = torch.where(
        known,
        torch.ones_like(clean_targets),
        torch.full_like(clean_targets, uncertain_weight),
    )
    return clean_targets, weights


def bce_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    pos_weight: Tensor | None = None,
    ignore_index: float = -1.0,
    uncertain_weight: float = 0.0,
) -> Tensor:
    """Binary cross-entropy đa nhãn hỗ trợ CheXpert U-Ignore / Partial-Label.

    Khi mọi nhãn nằm trong ``{0, 1}``, kết quả giống hệt ``sum(dim=1).mean()``.
    Khi có nhãn ``-1`` (không nhắc trong report), các vị trí đó nhận trọng số
    ``uncertain_weight`` (mặc định ``0.0`` = bỏ qua hoàn toàn) và phần còn lại
    được quy chuẩn giữ nguyên thang đo theo số nhãn.
    """
    clean_targets, weights = _partial_label_weights(
        targets, logits.dtype, ignore_index=ignore_index, uncertain_weight=uncertain_weight
    )
    per_element = F.binary_cross_entropy_with_logits(
        logits, clean_targets, reduction="none", pos_weight=pos_weight
    )
    weighted = per_element * weights
    total_weight = weights.sum()
    if float(total_weight.detach()) <= 0.0:
        return logits.sum() * 0.0
    num_labels = float(logits.shape[1])
    return weighted.sum() / total_weight.clamp(min=_EPS) * num_labels


def asymmetric_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    gamma_neg: float = 4.0,
    gamma_pos: float = 1.0,
    clip: float = 0.05,
    ignore_index: float = -1.0,
    uncertain_weight: float = 0.0,
) -> Tensor:
    """Asymmetric Loss (Ben-Baruch et al., 2021) hỗ trợ CheXpert U-Ignore."""
    clean_targets, weights = _partial_label_weights(
        targets, logits.dtype, ignore_index=ignore_index, uncertain_weight=uncertain_weight
    )
    probs = torch.sigmoid(logits)
    probs_neg = (1.0 - probs + clip).clamp(max=1.0)

    loss_pos = clean_targets * ((1.0 - probs) ** gamma_pos) * torch.log(probs.clamp(min=_EPS))
    loss_neg = (
        (1.0 - clean_targets)
        * ((1.0 - probs_neg) ** gamma_neg)
        * torch.log(probs_neg.clamp(min=_EPS))
    )
    weighted = -(loss_pos + loss_neg) * weights
    total_weight = weights.sum()
    if float(total_weight.detach()) <= 0.0:
        return logits.sum() * 0.0
    num_labels = float(logits.shape[1])
    return weighted.sum() / total_weight.clamp(min=_EPS) * num_labels


def kd_cosine_loss(student_feature: Tensor, teacher_feature: Tensor) -> Tensor:
    """Khoảng cách cosine giữa đặc trưng student và teacher (đã detach)."""
    student = F.normalize(student_feature, dim=-1)
    teacher = F.normalize(teacher_feature.detach(), dim=-1)
    return (1.0 - (student * teacher).sum(dim=-1)).mean()


__all__ = ["asymmetric_loss", "bce_loss", "info_nce", "kd_cosine_loss"]
