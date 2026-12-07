"""Precompute đặc trưng teacher: 3DINO-ViT (ảnh) và guidance text/VLM."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from knee_mri.config.schema import Config
from knee_mri.data.cache import build_volume_cached, cache_path
from knee_mri.data.catalog import StudyCatalog
from knee_mri.data.dicom_io import EmptySeriesError
from knee_mri.data.series_selection import representative_series, select_series
from knee_mri.data.volume import build_volume
from knee_mri.models.teachers import Dino3DTeacher, build_guidance_encoder
from knee_mri.utils.io import npy_is_current, save_npy
from knee_mri.utils.logging import get_logger
from knee_mri.utils.mask import load_mask
from knee_mri.utils.parallel import chunked, prefetch_map, unordered_map

logger = get_logger(__name__)


def precompute_teacher_features(
    cfg: Config,
    catalog: StudyCatalog,
    study_uids: Sequence[str],
    *,
    device: str = "cuda",
    overwrite: bool = False,
    batch_size: int = 1,
    workers: int = 0,
) -> int:
    """Trích và cache đặc trưng 3DINO-ViT cho từng series.

    Nếu ``cfg.data.use_masks`` bật, mask được áp ngay trên DICOM thô trong
    ``build_volume`` (giống hệt student), thay vì crop lại trên volume đã giảm
    độ phân giải.

    Args:
        batch_size: Số volume đưa qua ViT-L trong một lượt forward (A100 80GB: 32–64).
        workers: Số luồng đọc DICOM/resize song song để GPU không phải chờ.
            Khi ``cfg.data.cache_volumes`` bật, volume được ghi luôn vào cache nên
            epoch đầu của huấn luyện không phải đọc lại DICOM.
    """
    cfg.paths.ensure()
    teacher = Dino3DTeacher(cfg, device=device)
    written = 0

    jobs: list[tuple[str, str, Path, Path]] = []
    for study_uid in study_uids:
        for series in select_series(catalog, study_uid, cfg.data):
            destination = cfg.paths.teacher_feats / study_uid / f"{series.series_uid}.npy"
            if not overwrite and npy_is_current(destination, cfg.model.teacher_dim):
                continue
            series_dir = cfg.paths.series_dir(study_uid, series.series_uid)
            if series_dir is not None:
                jobs.append((study_uid, series.series_uid, series_dir, destination))

    def load(job: tuple[str, str, Path, Path]) -> np.ndarray | None:
        study_uid, series_uid, series_dir, _ = job
        mask = load_mask(study_uid, series_uid, cfg.paths.masks) if cfg.data.use_masks else None
        try:
            if cfg.data.cache_volumes:
                return build_volume_cached(
                    series_dir,
                    cfg.data,
                    cache_root=cfg.paths.volumes,
                    study_uid=study_uid,
                    series_uid=series_uid,
                    mask=mask,
                )
            return build_volume(series_dir, cfg.data, mask=mask)
        except (EmptySeriesError, ValueError) as exc:
            logger.warning("Bỏ qua series %s: %s", series_uid[:16], exc)
            return None

    pending: list[tuple[Path, np.ndarray]] = []

    def flush() -> int:
        if not pending:
            return 0
        features = teacher.extract_batch([volume for _, volume in pending])
        for (destination, _), feature in zip(pending, features, strict=True):
            save_npy(feature, destination)
        count = len(pending)
        pending.clear()
        return count

    for index, (job, volume) in enumerate(
        zip(jobs, prefetch_map(load, jobs, workers=workers), strict=True)
    ):
        if volume is not None:
            pending.append((job[3], volume))
        if len(pending) >= max(1, batch_size):
            written += flush()
        if index % 100 == 0:
            logger.info("Teacher: %d/%d series, %d đặc trưng", index + 1, len(jobs), written)
    written += flush()

    logger.info("Teacher hoàn tất: %d đặc trưng tại %s", written, cfg.paths.teacher_feats)
    return written


def warm_volume_cache(
    cfg: Config,
    catalog: StudyCatalog,
    study_uids: Sequence[str],
    *,
    workers: int = 8,
) -> int:
    """Dựng và ghi cache volume của mọi series đã chọn, song song nhiều luồng.

    Không có bước này, epoch đầu tiên của huấn luyện đọc DICOM từ Drive ngay trong
    DataLoader nên GPU ngồi chờ. Trả về số volume mới được ghi.
    """
    cfg.paths.ensure()
    jobs: list[tuple[str, str, Path]] = []
    for study_uid in study_uids:
        for series in select_series(catalog, study_uid, cfg.data):
            series_dir = cfg.paths.series_dir(study_uid, series.series_uid)
            if series_dir is None:
                continue
            has_mask = cfg.data.use_masks
            target = cache_path(
                cfg.paths.volumes, cfg.data, study_uid, series.series_uid, has_mask=has_mask
            )
            if not target.is_file():
                jobs.append((study_uid, series.series_uid, series_dir))

    def build(job: tuple[str, str, Path]) -> bool:
        study_uid, series_uid, series_dir = job
        mask = load_mask(study_uid, series_uid, cfg.paths.masks) if cfg.data.use_masks else None
        try:
            build_volume_cached(
                series_dir,
                cfg.data,
                cache_root=cfg.paths.volumes,
                study_uid=study_uid,
                series_uid=series_uid,
                mask=mask,
            )
        except (EmptySeriesError, ValueError) as exc:
            logger.warning("Bỏ qua series %s: %s", series_uid[:16], exc)
            return False
        return True

    written = 0
    started = time.perf_counter()
    for index, ok in enumerate(unordered_map(build, jobs, workers=workers), start=1):
        written += int(ok)
        if index % 200 == 0 or index == len(jobs):
            logger.info(
                "Cache volume: %d/%d series (%.0f series/phút)",
                index,
                len(jobs),
                index / max((time.perf_counter() - started) / 60, 1e-9),
            )
    logger.info("Cache volume hoàn tất: %d series mới tại %s", written, cfg.paths.volumes)
    return written


def precompute_guidance(
    cfg: Config,
    catalog: StudyCatalog,
    study_uids: Sequence[str],
    *,
    device: str = "cuda",
    overwrite: bool = False,
    allow_zero_fallback: bool = False,
    batch_size: int = 1,
) -> int:
    """Trích và cache vector guidance cho từng study.

    ``batch_size`` > 1 encode nhiều report một lượt (chỉ áp dụng cho encoder text-only
    có ``encode_batch``; A100 80GB: 128–256).

    Chỉ đọc DICOM và dựng volume khi thực sự cần ảnh (``guidance_backend == 'gemma'``
    và ``vlm.guidance_use_images == True``), tránh lãng phí I/O ở chế độ text-only.
    """
    cfg.paths.ensure()
    encoder = build_guidance_encoder(cfg, device=device)
    needs_images = cfg.vlm.guidance_backend == "gemma" and cfg.vlm.guidance_use_images
    written = 0
    failures = 0

    encode_batch = getattr(encoder, "encode_batch", None)
    if encode_batch is not None and not needs_images:
        todo = [
            uid
            for uid in study_uids
            if overwrite
            or not npy_is_current(cfg.paths.guidance / f"{uid}.npy", cfg.model.guidance_dim)
        ]
        for chunk in chunked(todo, max(1, batch_size) * 8):  # nhóm lớn; encoder tự chia batch
            try:
                vectors = encode_batch(
                    [catalog.report(uid) for uid in chunk], batch_size=batch_size
                )
            except Exception as exc:  # noqa: BLE001
                if not allow_zero_fallback:
                    raise
                failures += len(chunk)
                logger.warning("Guidance batch lỗi (%s), ghi vector 0.", exc)
                vectors = np.zeros((len(chunk), cfg.model.guidance_dim), dtype=np.float32)
            for uid, vector in zip(chunk, vectors, strict=True):
                save_npy(vector, cfg.paths.guidance / f"{uid}.npy")
                written += 1
            logger.info("Guidance: %d/%d study", written, len(todo))
        logger.info("Guidance hoàn tất: %d vector tại %s", written, cfg.paths.guidance)
        return written

    for index, study_uid in enumerate(study_uids):
        destination = cfg.paths.guidance / f"{study_uid}.npy"
        if not overwrite and npy_is_current(destination, cfg.model.guidance_dim):
            continue

        volume: np.ndarray | None = None
        if needs_images:
            series = representative_series(catalog, study_uid, cfg.data)
            if series is None:
                logger.debug("Study %s không có series, bỏ qua guidance.", study_uid[:16])
                continue
            series_dir = cfg.paths.series_dir(study_uid, series.series_uid)
            if series_dir is None:
                continue
            try:
                volume = build_volume(series_dir, cfg.data)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                if not allow_zero_fallback:
                    raise
                if failures <= 3:
                    logger.warning("Đọc volume lỗi trên %s (%s), ghi 0.", study_uid[:16], exc)
                save_npy(np.zeros(cfg.model.guidance_dim, dtype=np.float32), destination)
                written += 1
                continue

        try:
            vector = encoder.encode(volume, catalog.report(study_uid))
        except Exception as exc:  # noqa: BLE001
            failures += 1
            if not allow_zero_fallback:
                raise
            if failures <= 3:
                logger.warning("Guidance lỗi trên %s (%s), ghi vector 0.", study_uid[:16], exc)
            vector = np.zeros(cfg.model.guidance_dim, dtype=np.float32)

        save_npy(vector, destination)
        written += 1

        if index % 50 == 0:
            logger.info("Guidance: %d/%d study", index + 1, len(study_uids))

    if failures:
        logger.warning("Guidance thất bại trên %d study (đã ghi vector 0).", failures)
    logger.info("Guidance hoàn tất: %d vector tại %s", written, cfg.paths.guidance)
    return written


__all__ = ["precompute_guidance", "precompute_teacher_features", "warm_volume_cache"]
