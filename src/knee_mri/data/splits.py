"""Chia tập train/validation (và tùy chọn tách riêng tập gold)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from knee_mri.data.catalog import StudyCatalog
from knee_mri.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Split:
    """Kết quả chia tập.

    * ``train``: study dùng để huấn luyện.
    * ``val``: study validation (gồm gold và/hoặc weak-val tùy ``extra_val_ratio``).
    * ``gold``: danh sách study có nhãn gold nằm trong ``val`` (tiện tách riêng
      để báo cáo cuối mà không bị trộn khi chọn checkpoint theo ``val_weak_auc``).
    """

    train: list[str]
    val: list[str]
    gold: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"Split(train={len(self.train)}, val={len(self.val)}, gold={len(self.gold)})"


def pilot_subset(catalog: StudyCatalog, *, extra: int, seed: int = 42) -> list[str]:
    """Tập study cho một lần chạy thử (pilot): **toàn bộ** gold + ``extra`` study khác."""
    studies = catalog.studies_with_series()
    gold = set(catalog.studies_with_gold())
    gold_studies = [uid for uid in studies if uid in gold]
    others = [uid for uid in studies if uid not in gold]
    sampled = random.Random(seed).sample(others, min(max(extra, 0), len(others)))
    return gold_studies + sampled


def make_split(
    catalog: StudyCatalog,
    *,
    seed: int = 42,
    holdout_gold: bool = True,
    extra_val_ratio: float = 0.0,
    limit: int | None = None,
    subset: Sequence[str] | None = None,
) -> Split:
    """Chia study thành tập train và validation."""
    studies = catalog.studies_with_series()
    if subset is not None:
        keep = set(subset)
        studies = [uid for uid in studies if uid in keep]
    if limit is not None:
        studies = studies[:limit]

    gold = set(catalog.studies_with_gold()) & set(studies)
    rest = [uid for uid in studies if uid not in gold]

    gold_list = sorted(gold) if holdout_gold else []
    val = list(gold_list)
    train = list(rest) if holdout_gold else list(studies)

    if extra_val_ratio > 0.0 and train:
        rng = random.Random(seed)
        shuffled = list(train)
        rng.shuffle(shuffled)
        cut = max(1, int(len(shuffled) * extra_val_ratio))
        val = val + sorted(shuffled[:cut])
        train = sorted(shuffled[cut:])

    if not val:
        logger.warning(
            "Tập validation rỗng (không có study nào có nhãn gold trong phạm vi đã chọn). "
            "Sẽ không đo được AUC — cân nhắc tăng --limit hoặc đặt extra_val_ratio > 0."
        )

    split = Split(train=train, val=val, gold=gold_list)
    logger.info("%s | gold trong val: %d", split, len(gold_list))
    return split


__all__ = ["Split", "make_split", "pilot_subset"]
