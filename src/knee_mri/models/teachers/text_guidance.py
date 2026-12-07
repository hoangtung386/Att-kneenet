"""Teacher text gọn nhẹ dùng encoder đa ngôn ngữ chuyên dụng (ví dụ ``BAAI/bge-m3``).

Khắc phục nhược điểm của decoder-only LLM (Gemma-12B):
* Không nối prompt cố định 45 token vào đầu mọi study.
* Không bị hiện tượng co cụm cosine (anisotropy) của hidden state cuối decoder.
* Precompute 4.407 report chỉ mất vài phút thay vì ~2 giờ GPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from knee_mri.config.schema import Config
from knee_mri.utils.logging import get_logger

logger = get_logger(__name__)


class TextGuidanceEncoder:
    """Encode thuần nội dung radiology report thành vector L2-normalized."""

    def __init__(self, cfg: Config, *, device: str = "cuda") -> None:
        self.cfg = cfg
        self.vlm = cfg.vlm
        self.device = device
        self.model_id = cfg.vlm.text_encoder_id
        self.expected_dim = cfg.model.guidance_dim
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        logger.info("Đang nạp text guidance encoder %s...", self.model_id)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(self.model_id).to(self.device).eval()

    @property
    def hidden_size(self) -> int:
        self._ensure_loaded()
        return int(self._model.config.hidden_size)

    def encode(self, volume: np.ndarray | None, report: str) -> np.ndarray:
        """Encode ``report`` thành vector ``(guidance_dim,)`` float32 (bỏ qua ``volume``)."""
        del volume
        import torch
        from torch.nn import functional as F

        self._ensure_loaded()
        text = (report or "").strip()[: self.vlm.max_report_chars] or "normal knee mri"
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            hidden = outputs.last_hidden_state  # (1, seq, hidden)
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            pooled = F.normalize(pooled.float(), dim=-1)

        vector = pooled[0].cpu().numpy().astype(np.float32)
        if vector.shape[0] != self.expected_dim:
            raise ValueError(
                f"Text guidance có {vector.shape[0]} chiều nhưng cấu hình khai báo "
                f"model.guidance_dim={self.expected_dim}. Hãy sửa configs/base.yaml "
                f"cho khớp với {self.model_id}."
            )
        return vector

    def encode_batch(self, reports: Sequence[str], *, batch_size: int = 128) -> np.ndarray:
        """Encode nhiều report một lúc → ``(N, guidance_dim)``; sắp theo độ dài để ít padding."""
        import torch
        from torch.nn import functional as F

        self._ensure_loaded()
        texts = [
            (r or "").strip()[: self.vlm.max_report_chars] or "normal knee mri" for r in reports
        ]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), self.expected_dim), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            inputs = self._tokenizer(
                [texts[i] for i in idx],
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            ).to(self.device)
            with torch.no_grad():
                hidden = self._model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                pooled = F.normalize(pooled.float(), dim=-1)
            vectors = pooled.cpu().numpy().astype(np.float32)
            if vectors.shape[1] != self.expected_dim:
                raise ValueError(
                    f"Text guidance có {vectors.shape[1]} chiều nhưng cấu hình khai báo "
                    f"model.guidance_dim={self.expected_dim}."
                )
            out[idx] = vectors
        return out


__all__ = ["TextGuidanceEncoder"]
