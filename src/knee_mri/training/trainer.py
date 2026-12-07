"""Vòng huấn luyện student bằng text-guided knowledge distillation."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from knee_mri.config.schema import Config
from knee_mri.data.collate import KneeBatch, collate_studies, pool_per_study
from knee_mri.data.dataset import KneeDataset
from knee_mri.models.heads import (
    ClassifierModule,
    ContrastiveProjector,
    KDProjector,
    build_classifier,
)
from knee_mri.models.student import StudentModel, build_student
from knee_mri.training.checkpoint import (
    BEST_NAME,
    LAST_NAME,
    CheckpointState,
    load_checkpoint,
    save_checkpoint,
)
from knee_mri.training.losses import (
    asymmetric_loss,
    bce_loss,
    info_nce,
    kd_cosine_loss,
)
from knee_mri.training.memory_bank import GuidanceBank
from knee_mri.training.metrics import AucReport, format_auc_report, macro_auc
from knee_mri.utils.logging import get_logger

logger = get_logger(__name__)

_AMP_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

_NO_DECAY_KEYWORDS: tuple[str, ...] = ("cls_token", "pos_embed", "depth_pos", "meta_pos")


@dataclass
class EpochStats:
    """Tổng hợp loss của một epoch."""

    total: float = 0.0
    kd: float = 0.0
    contrast: float = 0.0
    cls: float = 0.0
    steps: int = 0

    def update(self, **values: float) -> None:
        for name, value in values.items():
            setattr(self, name, getattr(self, name) + value)
        self.steps += 1

    def averaged(self) -> dict[str, float]:
        divisor = max(self.steps, 1)
        return {name: getattr(self, name) / divisor for name in ("total", "kd", "contrast", "cls")}

    def format(self) -> str:
        values = self.averaged()
        return " ".join(f"{name}={value:.4f}" for name, value in values.items())


@dataclass
class TrainingBundle:
    """Toàn bộ module có tham số học được của một lần huấn luyện."""

    student: StudentModel
    image_projector: KDProjector
    image_contrast: ContrastiveProjector
    text_contrast: ContrastiveProjector
    classifier: ClassifierModule

    def as_dict(self) -> dict[str, nn.Module]:
        return {
            "student": self.student,
            "image_projector": self.image_projector,
            "image_contrast": self.image_contrast,
            "text_contrast": self.text_contrast,
            "classifier": self.classifier,
        }

    def parameters(self) -> Iterator[nn.Parameter]:
        for module in self.as_dict().values():
            yield from module.parameters()

    def to(self, device: str | torch.device) -> TrainingBundle:
        for module in self.as_dict().values():
            module.to(device)
        return self

    def train(self) -> None:
        for module in self.as_dict().values():
            module.train()

    def eval(self) -> None:
        for module in self.as_dict().values():
            module.eval()


def build_bundle(cfg: Config) -> TrainingBundle:
    """Khởi tạo mọi module học được từ cấu hình."""
    return TrainingBundle(
        student=build_student(cfg),
        image_projector=KDProjector(cfg.model.student_dim, cfg.model.teacher_dim),
        image_contrast=ContrastiveProjector(cfg.model.student_dim, cfg.model.contrast_dim),
        text_contrast=ContrastiveProjector(cfg.model.guidance_dim, cfg.model.contrast_dim),
        classifier=build_classifier(cfg),
    )


def build_optimizer(bundle: TrainingBundle, cfg: Config) -> torch.optim.AdamW:
    """AdamW với weight decay **không** áp lên bias, LayerNorm và positional/CLS embeddings."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for module in bundle.as_dict().values():
        for name, parameter in module.named_parameters():
            if not parameter.requires_grad:
                continue
            if (
                parameter.ndim <= 1
                or name.endswith(".bias")
                or any(key in name for key in _NO_DECAY_KEYWORDS)
            ):
                no_decay.append(parameter)
            else:
                decay.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.lr,
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: Config, *, steps_per_epoch: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Warmup tuyến tính rồi cosine decay."""
    total_steps = max(1, steps_per_epoch * cfg.train.epochs)
    warmup_steps = max(1, int(total_steps * cfg.train.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def make_loader(dataset: KneeDataset, cfg: Config, *, shuffle: bool) -> DataLoader:
    """DataLoader dùng ``num_workers`` từ cấu hình."""
    workers = cfg.train.num_workers
    return DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_studies,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers > 0 else None,
        drop_last=False,
    )


def enable_fast_cuda() -> None:
    """Bật TF32 (A100) và cudnn autotune — nhanh hơn rõ rệt, sai số không đáng kể."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def find_max_batch_size(
    cfg: Config,
    dataset: KneeDataset,
    *,
    device: str = "cuda",
    candidates: tuple[int, ...] = (96, 64, 48, 32, 24, 16, 12, 8, 4),
    vram_fraction: float = 0.85,
    min_steps_per_epoch: int = 4,
) -> int:
    """Tìm ``batch_size`` lớn nhất vẫn vừa VRAM, bằng cách chạy thử forward+backward.

    Thử với batch **xấu nhất** (các study nhiều series nhất) nên batch thật không thể
    vượt ngưỡng. Candidate lớn hơn ``len(dataset) // min_steps_per_epoch`` bị bỏ để mỗi
    epoch vẫn còn đủ số bước cập nhật.
    """
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return cfg.train.batch_size
    enable_fast_cuda()

    from knee_mri.data.series_selection import select_series

    usable = [c for c in candidates if c <= max(4, len(dataset) // min_steps_per_epoch)] or [
        min(candidates)
    ]
    order = sorted(
        range(len(dataset)),
        key=lambda i: -len(select_series(dataset.catalog, dataset.study_uids[i], cfg.data)),
    )
    samples = [dataset[i] for i in order[: max(usable)]]
    budget = vram_fraction * torch.cuda.get_device_properties(device).total_memory

    bundle = build_bundle(cfg).to(device)
    bundle.train()
    chosen = min(usable)
    try:
        for size in sorted(usable, reverse=True):
            batch = collate_studies(samples[:size])
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                with _autocast(cfg, device):
                    loss, _ = compute_losses(bundle, batch, cfg, device, None)
                loss.backward()
            except torch.cuda.OutOfMemoryError:
                logger.info("batch_size=%d: hết VRAM, thử nhỏ hơn.", size)
                continue
            finally:
                for parameter in bundle.parameters():
                    parameter.grad = None
            peak = torch.cuda.max_memory_allocated(device)
            logger.info("batch_size=%d: đỉnh VRAM %.1f GB", size, peak / 2**30)
            if peak <= budget:
                chosen = size
                break
    finally:
        del bundle
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    logger.info("→ chọn batch_size=%d", chosen)
    return chosen


def _autocast(cfg: Config, device: str):
    """Context mixed precision, hoặc no-op khi tắt/không có CUDA."""
    dtype = _AMP_DTYPES.get(cfg.train.amp_dtype)
    enabled = dtype is not None and device.startswith("cuda")
    return torch.autocast(device_type="cuda" if enabled else "cpu", dtype=dtype, enabled=enabled)


def _make_bank(cfg: Config, device: str) -> GuidanceBank | None:
    """Tạo memory bank khi InfoNCE đang bật và ``memory_bank_size > 0``."""
    if cfg.train.loss.contrast <= 0 or cfg.train.memory_bank_size <= 0:
        return None
    return GuidanceBank(cfg.train.memory_bank_size, cfg.model.guidance_dim, device)


def classification_loss(logits: Tensor, targets: Tensor, cfg: Config) -> Tensor:
    """Loss phân loại theo ``train.cls_loss`` (``bce`` hoặc ``asl``), hỗ trợ U-Ignore."""
    if cfg.train.cls_loss == "asl":
        return asymmetric_loss(
            logits,
            targets,
            gamma_neg=cfg.train.asl.gamma_neg,
            gamma_pos=cfg.train.asl.gamma_pos,
            clip=cfg.train.asl.clip,
            uncertain_weight=cfg.train.uncertain_weight,
        )
    return bce_loss(logits, targets, uncertain_weight=cfg.train.uncertain_weight)


def compute_losses(
    bundle: TrainingBundle,
    batch: KneeBatch,
    cfg: Config,
    device: str,
    bank: GuidanceBank | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Tính tổng loss và các thành phần cho một batch."""
    volumes = batch["volumes"].to(device, non_blocking=True)
    teacher_feats = batch["teacher_feats"].to(device, non_blocking=True)
    guidance = batch["guidance"].to(device, non_blocking=True)
    metadata = batch["metadata"].to(device, non_blocking=True)
    weak_labels = batch["weak_labels"].to(device, non_blocking=True)
    counts = batch["counts"]

    features, _ = bundle.student(volumes, metadata)

    loss_kd = kd_cosine_loss(bundle.image_projector(features), teacher_feats)

    study_features = pool_per_study(features, counts)
    image_embedding = bundle.image_contrast(study_features)
    text_embedding = bundle.text_contrast(guidance)
    negative_text = negative_valid = None
    if bank is not None and len(bank) > 0:
        bank_vectors, negative_valid = bank.sample(batch["study_uids"])
        with torch.no_grad():
            negative_text = bundle.text_contrast(bank_vectors)
    loss_contrast = info_nce(
        image_embedding,
        text_embedding,
        temperature=cfg.train.temp,
        negative_text=negative_text,
        negative_valid=negative_valid,
    )
    if bank is not None:
        bank.push(guidance, batch["study_uids"])

    study_logits = bundle.classifier(features, metadata, counts)
    loss_cls = classification_loss(study_logits, weak_labels, cfg)

    weights = cfg.train.loss
    total = weights.kd * loss_kd + weights.contrast * loss_contrast + weights.cls * loss_cls
    components = {
        "total": float(total.detach()),
        "kd": float(loss_kd.detach()),
        "contrast": float(loss_contrast.detach()),
        "cls": float(loss_cls.detach()),
    }
    return total, components


@torch.no_grad()
def evaluate(
    bundle: TrainingBundle, loader: DataLoader, cfg: Config, device: str
) -> AucReport | None:
    """Đo AUC macro trên tập validation, chỉ dùng study có nhãn gold."""
    bundle.eval()
    scores: list[np.ndarray] = []
    truths: list[np.ndarray] = []

    for batch in loader:
        gold = batch["gold_labels"]
        if gold is None:
            continue
        volumes = batch["volumes"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)
        with _autocast(cfg, device):
            features, _ = bundle.student(volumes, metadata)
            study_logits = bundle.classifier(features, metadata, batch["counts"])
        probabilities = torch.sigmoid(study_logits.float())

        mask = batch["gold_mask"]
        scores.append(probabilities[mask].cpu().numpy())
        truths.append(gold[mask].cpu().numpy())

    if not scores:
        return None
    return macro_auc(np.concatenate(truths), np.concatenate(scores))


@torch.no_grad()
def evaluate_weak(
    bundle: TrainingBundle, loader: DataLoader, cfg: Config, device: str
) -> AucReport | None:
    """Đo AUC macro trên nhãn yếu của các study không-gold trong tập validation."""
    bundle.eval()
    scores: list[np.ndarray] = []
    truths: list[np.ndarray] = []

    for batch in loader:
        non_gold = ~batch["gold_mask"]
        if not bool(non_gold.any()):
            continue
        volumes = batch["volumes"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)
        with _autocast(cfg, device):
            features, _ = bundle.student(volumes, metadata)
            study_logits = bundle.classifier(features, metadata, batch["counts"])
        probabilities = torch.sigmoid(study_logits.float())

        scores.append(probabilities[non_gold].cpu().numpy())
        truths.append(batch["weak_labels"][non_gold].cpu().numpy())

    if not scores:
        return None
    return macro_auc(np.concatenate(truths), np.concatenate(scores))


@dataclass
class TrainResult:
    """Kết quả trả về sau khi huấn luyện xong."""

    bundle: TrainingBundle
    best_metric: float
    best_checkpoint: Path
    history: list[dict[str, float]] = field(default_factory=list)


def _select_validation_score(
    cfg: Config,
    gold_report: AucReport | None,
    weak_report: AucReport | None,
) -> float | None:
    """Chọn điểm AUC dùng để lưu checkpoint theo ``cfg.train.select_metric``."""
    if cfg.train.select_metric == "val_weak_auc":
        if weak_report is not None and not math.isnan(weak_report.macro):
            return weak_report.macro
        return gold_report.macro if gold_report is not None else None
    if gold_report is not None and not math.isnan(gold_report.macro):
        return gold_report.macro
    return weak_report.macro if weak_report is not None else None


def train(
    cfg: Config,
    train_dataset: KneeDataset,
    val_dataset: KneeDataset | None = None,
    *,
    device: str | None = None,
    resume: bool = False,
) -> TrainResult:
    """Huấn luyện student. Trả về :class:`TrainResult` với checkpoint tốt nhất."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg.paths.ensure()
    enable_fast_cuda()

    bundle = build_bundle(cfg).to(device)
    if device.startswith("cuda"):
        off_gpu = [
            n for n, m in bundle.as_dict().items() if next(m.parameters()).device.type != "cuda"
        ]
        assert not off_gpu, f"Module chưa nằm trên GPU: {off_gpu}"
        logger.info(
            "Toàn bộ %d module (%.1fM tham số) đã nằm trên GPU.",
            len(bundle.as_dict()),
            sum(p.numel() for p in bundle.parameters()) / 1e6,
        )
    train_loader = make_loader(train_dataset, cfg, shuffle=True)
    bank = _make_bank(cfg, device)
    val_loader = make_loader(val_dataset, cfg, shuffle=False) if val_dataset else None

    optimizer = build_optimizer(bundle, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=max(1, len(train_loader)))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.train.amp_dtype == "float16")

    start_epoch = 0
    best_metric = float("-inf")
    last_path = cfg.paths.checkpoints / LAST_NAME
    best_path = cfg.paths.checkpoints / BEST_NAME
    if resume and last_path.is_file():
        try:
            start_epoch, best_metric = load_checkpoint(
                last_path,
                bundle.as_dict(),
                optimizer=optimizer,
                scheduler=scheduler,
                map_location=device,
            )
        except (RuntimeError, ValueError) as exc:
            # Checkpoint của lần chạy khác kiến trúc (vd. đổi backbone) — không thể nối tiếp.
            logger.warning(
                "Bỏ qua checkpoint %s vì không khớp kiến trúc hiện tại (%s). "
                "Huấn luyện lại từ đầu; xóa thư mục checkpoints để hết cảnh báo này.",
                last_path,
                str(exc).splitlines()[0],
            )
            bundle = build_bundle(cfg).to(device)
            optimizer = build_optimizer(bundle, cfg)
            scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=max(1, len(train_loader)))
            start_epoch, best_metric = 0, float("-inf")

    logger.info(
        "Bắt đầu huấn luyện trên %s | %d study train, %d study val | %d epoch",
        device,
        len(train_dataset),
        len(val_dataset) if val_dataset else 0,
        cfg.train.epochs,
    )

    history: list[dict[str, float]] = []
    for epoch in range(start_epoch, cfg.train.epochs):
        bundle.train()
        stats = EpochStats()
        epoch_start = time.perf_counter()

        for step, batch in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            with _autocast(cfg, device):
                loss, components = compute_losses(bundle, batch, cfg, device, bank)

            scaler.scale(loss).backward()
            if cfg.train.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(list(bundle.parameters()), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            stats.update(**components)
            if step % cfg.train.log_every == 0:
                logger.info(
                    "epoch %d step %d/%d | %s | lr=%.2e",
                    epoch,
                    step,
                    len(train_loader),
                    " ".join(f"{k}={v:.4f}" for k, v in components.items()),
                    scheduler.get_last_lr()[0],
                )

        elapsed = time.perf_counter() - epoch_start
        record = stats.averaged()
        record["epoch"] = float(epoch)
        record["seconds"] = elapsed
        logger.info("epoch %d xong sau %.1fs | %s", epoch, elapsed, stats.format())

        if val_loader is not None:
            gold_report = evaluate(bundle, val_loader, cfg, device)
            weak_report = evaluate_weak(bundle, val_loader, cfg, device)
            if gold_report is not None:
                record["val_macro_auc"] = gold_report.macro
                record["val_gold_auc"] = gold_report.macro
                logger.info("Validation (gold):\n%s", format_auc_report(gold_report))
            if weak_report is not None:
                record["val_weak_auc"] = weak_report.macro
                logger.info("Validation (weak): macro AUC = %.4f", weak_report.macro)
            if gold_report is None and weak_report is None:
                logger.warning("Tập validation không có study nào đo được AUC.")
            else:
                selected = _select_validation_score(cfg, gold_report, weak_report)
                if selected is not None and not math.isnan(selected) and selected > best_metric:
                    best_metric = selected
                    save_checkpoint(
                        CheckpointState(
                            epoch=epoch + 1,
                            best_metric=best_metric,
                            modules=bundle.as_dict(),
                            optimizer=optimizer,
                            scheduler=scheduler,
                        ),
                        best_path,
                    )
                    logger.info(
                        "→ checkpoint tốt nhất mới (%s = %.4f)",
                        cfg.train.select_metric,
                        best_metric,
                    )

        history.append(record)
        save_checkpoint(
            CheckpointState(
                epoch=epoch + 1,
                best_metric=best_metric,
                modules=bundle.as_dict(),
                optimizer=optimizer,
                scheduler=scheduler,
            ),
            last_path,
        )

    if not best_path.is_file():
        save_checkpoint(
            CheckpointState(
                epoch=cfg.train.epochs, best_metric=best_metric, modules=bundle.as_dict()
            ),
            best_path,
        )

    return TrainResult(
        bundle=bundle, best_metric=best_metric, best_checkpoint=best_path, history=history
    )


__all__ = [
    "EpochStats",
    "TrainResult",
    "TrainingBundle",
    "build_bundle",
    "build_optimizer",
    "build_scheduler",
    "enable_fast_cuda",
    "evaluate",
    "evaluate_weak",
    "find_max_batch_size",
    "make_loader",
    "train",
]
