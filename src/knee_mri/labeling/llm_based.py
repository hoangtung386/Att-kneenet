"""Gán nhãn yếu bằng VLM (Gemma), hỗ trợ cả nhị phân ``{0, 1}`` lẫn 3 trạng thái CheXpert."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from knee_mri.config.schema import VlmCfg
from knee_mri.constants import LABELS
from knee_mri.utils.logging import get_logger

logger = get_logger(__name__)

_PROMPT_TEMPLATE = (
    "You are a musculoskeletal radiologist. Read the knee MRI report below "
    "(it may be in English, Spanish, Dutch, German, French, or another language) "
    "and output ONLY a JSON object with exactly these {n} boolean keys, "
    "true when the finding is present and false otherwise:\n"
    "{keys}\n\n"
    "Report:\n{report}\n\nJSON:"
)

_TRI_STATE_PROMPT_TEMPLATE = (
    "You are a musculoskeletal radiologist. Read the knee MRI report below "
    "(it may be in English, Spanish, Dutch, German, French, or another language) "
    "and output ONLY a JSON object with exactly these {n} keys. "
    "For each key, set the value to:\n"
    '- "present" (1) if the finding is explicitly present/positive,\n'
    '- "absent" (0) if the finding is explicitly stated as normal/intact/absent,\n'
    '- "not_mentioned" (-1) if the report does NOT mention this structure or is uncertain.\n'
    "Keys: {keys}\n\n"
    "Report:\n{report}\n\nJSON:"
)

_POSITIVE_TOKENS = {"true", "yes", "1", "present", "positive"}
_NEGATIVE_TOKENS = {"false", "no", "0", "absent", "negative", "normal", "intact"}
_UNCERTAIN_TOKENS = {"-1", "uncertain", "not_mentioned", "not mentioned", "unknown", "na", "none"}


def extract_json_labels(
    text: str,
    *,
    labels: Sequence[str] = LABELS,
    allow_uncertain: bool = False,
) -> dict[str, int]:
    """Trích dict nhãn từ đầu ra tự do của LLM.

    * ``allow_uncertain=False``: trả về ``{0, 1}`` (tương thích ngược).
    * ``allow_uncertain=True``: trả về ``{1, 0, -1}`` theo chuẩn CheXpert
      (``1`` = dương, ``0`` = phủ định rõ ràng, ``-1`` = không nhắc / không chắc).
    """
    default_value = -1 if allow_uncertain else 0
    fallback = dict.fromkeys(labels, default_value)
    for candidate in _balanced_json_blocks(text):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            if allow_uncertain:
                return {
                    name: _coerce_tri_state(parsed[name]) if name in parsed else -1
                    for name in labels
                }
            return {name: _coerce_bool(parsed.get(name)) for name in labels}
    logger.debug("Không tìm thấy JSON hợp lệ trong đầu ra LLM (%d ký tự).", len(text))
    return fallback


def _balanced_json_blocks(text: str) -> list[str]:
    """Liệt kê các đoạn ``{...}`` có ngoặc cân bằng, dài nhất trước."""
    blocks: list[str] = []
    stack: list[int] = []
    for index, char in enumerate(text):
        if char == "{":
            stack.append(index)
        elif char == "}" and stack:
            start = stack.pop()
            if not stack:
                blocks.append(text[start : index + 1])
    return sorted(blocks, key=len, reverse=True)


def _coerce_bool(value: Any) -> int:
    """Đổi giá trị JSON tùy ý thành 0/1."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value > 0)
    if isinstance(value, str):
        return int(value.strip().lower() in _POSITIVE_TOKENS)
    return 0


def _coerce_tri_state(value: Any) -> int:
    """Đổi giá trị JSON thành ``1`` (present), ``0`` (absent) hoặc ``-1`` (not_mentioned)."""
    if value is None:
        return -1
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        if value < 0:
            return -1
        return 1 if value > 0 else 0
    if isinstance(value, str):
        token = value.strip().lower()
        if token in _POSITIVE_TOKENS:
            return 1
        if token in _NEGATIVE_TOKENS:
            return 0
        if token in _UNCERTAIN_TOKENS:
            return -1
    return -1


class GemmaReportParser:
    """Parse radiology report thành vector nhãn 12 chiều bằng Gemma."""

    def __init__(self, cfg: VlmCfg, *, device: str = "cuda") -> None:
        self.cfg = cfg
        self.device = device
        self.tri_state = cfg.tri_state_labels
        self._model: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        logger.info("Đang nạp VLM %s (dtype=%s)...", self.cfg.model_id, self.cfg.dtype)
        self._processor = AutoProcessor.from_pretrained(self.cfg.model_id)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.cfg.model_id,
            torch_dtype=getattr(torch, self.cfg.dtype),
            device_map="auto",
            attn_implementation="sdpa",
        )
        self._model.eval()
        self._processor.tokenizer.padding_side = "left"  # cần cho generate theo batch

    def build_prompt(self, report: str) -> str:
        template = _TRI_STATE_PROMPT_TEMPLATE if self.tri_state else _PROMPT_TEMPLATE
        return template.format(
            n=len(LABELS),
            keys=", ".join(LABELS),
            report=(report or "")[: self.cfg.max_report_chars],
        )

    def parse(self, report: str) -> dict[str, int]:
        """Trả về dict ``{nhãn: 1/0/-1}`` (khi ``tri_state=True``) hoặc ``{0, 1}``."""
        import torch

        self._ensure_loaded()
        messages = [
            {"role": "user", "content": [{"type": "text", "text": self.build_prompt(report)}]}
        ]
        prompt = self._processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self._processor(text=prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            generated = self._model.generate(
                **inputs, max_new_tokens=self.cfg.max_new_tokens, do_sample=False
            )
        text = self._processor.decode(generated[0], skip_special_tokens=True)
        return extract_json_labels(text, allow_uncertain=self.tri_state)

    def parse_batch(self, reports: Sequence[str]) -> list[dict[str, int]]:
        """Parse **nhiều report một lượt generate** (left-padding) — dùng được VRAM lớn."""
        import torch

        self._ensure_loaded()
        prompts = []
        for report in reports:
            messages = [
                {"role": "user", "content": [{"type": "text", "text": self.build_prompt(report)}]}
            ]
            prompts.append(
                self._processor.apply_chat_template(messages, add_generation_prompt=True)
            )
        inputs = self._processor(text=prompts, return_tensors="pt", padding=True).to(
            self._model.device
        )
        with torch.no_grad():
            generated = self._model.generate(
                **inputs, max_new_tokens=self.cfg.max_new_tokens, do_sample=False
            )
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        texts = self._processor.batch_decode(new_tokens, skip_special_tokens=True)
        return [extract_json_labels(text, allow_uncertain=self.tri_state) for text in texts]


__all__ = ["GemmaReportParser", "extract_json_labels"]
