"""LoRA (Low-Rank Adaptation) thuần PyTorch — không cần thư viện ``peft`` ngoài.

Dùng để fine-tune nhẹ 2–4 block cuối của 3DINO-ViT trong kiến trúc lai
:class:`~knee_mri.models.student.dual_stream.DualStreamStudent` mà không phá
vỡ tri thức pretrain trên 100k scan y tế và không sửa code trong ``vendor/3DINO``.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class LoRALinear(nn.Module):
    """Bọc ``nn.Linear`` đóng băng kèm nhánh thích ứng hạng thấp ``B @ A``."""

    def __init__(self, base: nn.Linear, *, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank phải >= 1, nhận {rank}")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)

        self.rank = rank
        self.scaling = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        delta = (x @ self.lora_a.t()) @ self.lora_b.t()
        return self.base(x) + delta * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in={self.base.in_features}, out={self.base.out_features}, "
            f"rank={self.rank}, scaling={self.scaling:.2f}"
        )


def _replace_matching_linear(
    module: nn.Module,
    *,
    rank: int,
    alpha: float,
    target_names: tuple[str, ...],
    parent_name: str = "",
) -> int:
    if isinstance(module, nn.MultiheadAttention):
        return 0
    replaced = 0
    for child_name, child in list(module.named_children()):
        full_name = f"{parent_name}.{child_name}" if parent_name else child_name
        if isinstance(child, nn.Linear) and any(
            key in child_name or key in parent_name for key in target_names
        ):
            setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha))
            replaced += 1
        else:
            replaced += _replace_matching_linear(
                child,
                rank=rank,
                alpha=alpha,
                target_names=target_names,
                parent_name=full_name,
            )
    return replaced


def inject_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    target_names: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2", "mlp"),
    last_n_blocks: int = 4,
) -> int:
    """Đóng băng toàn bộ ``model`` và tiêm LoRA vào ``last_n_blocks`` block cuối.

    Returns:
        Số lớp ``nn.Linear`` đã được bọc bằng :class:`LoRALinear`.
    """
    for param in model.parameters():
        param.requires_grad_(False)
    if rank <= 0:
        return 0

    blocks = getattr(model, "blocks", None)
    if isinstance(blocks, nn.ModuleList) and len(blocks) > 0 and last_n_blocks > 0:
        targets: list[nn.Module] = list(blocks)[-last_n_blocks:]
    else:
        targets = [model]

    total = 0
    for target in targets:
        total += _replace_matching_linear(target, rank=rank, alpha=alpha, target_names=target_names)
    return total


__all__ = ["LoRALinear", "inject_lora"]
