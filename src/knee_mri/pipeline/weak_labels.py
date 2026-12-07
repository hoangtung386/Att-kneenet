"""Precompute nhãn yếu từ report — chạy **một lần**, offline.

Tách hẳn khỏi ``Dataset.__getitem__`` là điểm sửa quan trọng: bản cũ khởi tạo
một VLM cho mỗi sample của DataLoader, nên với ``num_workers > 0`` mỗi worker nạp
một bản model vào VRAM và OOM ngay (lỗi P1-3).
"""

from __future__ import annotations

import gc
from collections.abc import Sequence

import torch

from knee_mri.config.schema import Config
from knee_mri.data.catalog import StudyCatalog
from knee_mri.labeling.llm_based import GemmaReportParser
from knee_mri.labeling.rule_based import keyword_labeler
from knee_mri.utils.io import save_json
from knee_mri.utils.logging import get_logger
from knee_mri.utils.parallel import chunked

logger = get_logger(__name__)


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def _parse_adaptive(parser: GemmaReportParser, reports: Sequence[str]) -> list[dict[str, int]]:
    """``parse_batch``; nếu hết VRAM thì **chia đôi batch** thay vì lùi về từng report.

    Lùi về 1 report/lượt sẽ chậm hơn hàng chục lần, nên chỉ đến mức đó khi một mình
    một report cũng không vừa.
    """
    try:
        return list(parser.parse_batch(reports))
    except Exception as exc:  # noqa: BLE001
        if not _is_oom(exc) or len(reports) <= 1:
            raise
        gc.collect()
        torch.cuda.empty_cache()
        half = len(reports) // 2
        logger.warning("Hết VRAM ở batch %d, chia đôi.", len(reports))
        return _parse_adaptive(parser, reports[:half]) + _parse_adaptive(parser, reports[half:])


def precompute_weak_labels(
    cfg: Config,
    catalog: StudyCatalog,
    study_uids: Sequence[str],
    *,
    use_vlm: bool = False,
    device: str = "cuda",
    overwrite: bool = False,
    batch_size: int = 1,
) -> int:
    """Sinh nhãn yếu cho từng study và cache ra JSON.

    Args:
        use_vlm: Dùng VLM đọc hiểu report. Nếu ``False`` (hoặc VLM lỗi) thì dùng
            luật từ khóa đa ngôn ngữ — chậm hơn về chất lượng nhưng chạy trên CPU.
        batch_size: Số report VLM xử lý trong một lượt generate. Với GPU 80GB nên đặt
            32–128 (nhanh hơn hàng chục lần so với 1). Một batch lỗi tự lùi về từng
            report, rồi về luật từ khóa.

    Returns:
        Số file nhãn mới được ghi.
    """
    cfg.paths.ensure()
    parser = GemmaReportParser(cfg.vlm, device=device) if use_vlm else None
    written = 0
    vlm_failures = 0

    todo = [
        uid
        for uid in study_uids
        if overwrite or not (cfg.paths.weak_labels / f"{uid}.json").is_file()
    ]
    reports = {uid: catalog.report(uid) for uid in todo}
    # Report cùng độ dài đi chung batch → ít padding, generate nhanh hơn.
    todo.sort(key=lambda uid: len(reports[uid] or ""))

    for chunk in chunked(todo, batch_size if parser is not None else len(todo) or 1):
        results: list[dict[str, int] | None] = [None] * len(chunk)
        if parser is not None:
            try:
                results = _parse_adaptive(parser, [reports[uid] for uid in chunk])
            except Exception as exc:  # noqa: BLE001 - lùi về từng report
                if vlm_failures < 3:
                    logger.warning("VLM batch lỗi (%s), thử từng report.", exc)
                for position, uid in enumerate(chunk):
                    try:
                        results[position] = parser.parse(reports[uid])
                    except Exception as single_exc:  # noqa: BLE001
                        vlm_failures += 1
                        if vlm_failures <= 3:
                            logger.warning(
                                "VLM lỗi trên %s (%s), dùng luật từ khóa.", uid[:16], single_exc
                            )

        for uid, scores in zip(chunk, results, strict=True):
            save_json(
                scores if scores is not None else keyword_labeler(reports[uid]),
                cfg.paths.weak_labels / f"{uid}.json",
            )
            written += 1
        logger.info("Nhãn yếu: %d/%d study", written, len(todo))

    if vlm_failures:
        logger.warning("VLM thất bại trên %d study, đã dùng luật từ khóa thay thế.", vlm_failures)
    logger.info("Nhãn yếu hoàn tất: %d file tại %s", written, cfg.paths.weak_labels)
    return written


__all__ = ["precompute_weak_labels"]
