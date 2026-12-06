"""Unit test khóa chặt toàn bộ các hạng mục refactor (B1–B6 và 1.1–1.5)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from knee_mri.config import load_config
from knee_mri.constants import LABELS, NUM_LABELS
from knee_mri.data.cache import cache_key
from knee_mri.data.catalog import SeriesInfo, StudyCatalog
from knee_mri.data.dataset import KneeDataset
from knee_mri.data.normalize import resize_volume_preserve_depth
from knee_mri.data.splits import make_split
from knee_mri.explain.cam import attention_rollout, attention_to_volume
from knee_mri.inference.predictor import Predictor
from knee_mri.models.heads import (
    ClassifierHead,
    ContrastiveProjector,
    StudyAttentionMILHead,
    build_classifier,
)
from knee_mri.models.student import Backbone25DStudent, ViT3DStudent, build_student
from knee_mri.models.teachers import (
    GemmaGuidanceEncoder,
    TextGuidanceEncoder,
    build_guidance_encoder,
)
from knee_mri.pipeline.features import precompute_guidance
from knee_mri.training.trainer import build_bundle, build_optimizer, evaluate_weak, make_loader


def _tiny_cfg(tmp_path: Path, **overrides: Any):
    merged = {
        "paths": {"data_root": str(tmp_path / "data"), "artifacts_root": str(tmp_path / "art")}
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return load_config("test", overrides=merged)


def _dummy_catalog() -> StudyCatalog:
    series = {
        "s1": [
            SeriesInfo("ser1", "Sagittal", 1, 1),
            SeriesInfo("ser2", "Axial", 0, 0),
        ],
        "s2": [SeriesInfo("ser3", "Coronal", 1, 0)],
        "s3": [SeriesInfo("ser4", "Sagittal", 1, 1)],
    }
    reports = {"s1": "ACL tear", "s2": "Normal knee", "s3": "Meniscus tear"}
    gold = {"s1": {name: int(i == 0) for i, name in enumerate(LABELS)}}
    return StudyCatalog(
        study_order=["s1", "s2", "s3"], reports=reports, gold_labels=gold, series_by_study=series
    )


class TestRefactorB1ToB6:
    """Khóa các lỗi kỹ thuật B1–B6."""

    def test_b1_predictor_averages_logits_before_sigmoid(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = _tiny_cfg(tmp_path, model={"study_pooling": "mean"})
        catalog = _dummy_catalog()

        for ser_uid in ("ser1", "ser2"):
            (cfg.paths.data_root / "train_series" / "s1" / ser_uid).mkdir(parents=True)

        monkeypatch.setattr(
            "knee_mri.inference.predictor.build_volume",
            lambda *_a, **_kw: np.zeros(cfg.data.target_shape, dtype=np.float32),
        )

        class _FakeStudent(torch.nn.Module):
            def forward(self, volume: torch.Tensor, metadata: torch.Tensor | None = None):
                del metadata
                return torch.zeros((volume.shape[0], cfg.model.student_dim)), []

        class _FakeClassifier(torch.nn.Module):
            def forward(self, feature, metadata=None, counts=None):
                del feature, metadata
                logits = torch.tensor(
                    [[4.0] * NUM_LABELS, [-2.0] * NUM_LABELS], dtype=torch.float32
                )
                if counts is not None:
                    return logits.mean(dim=0, keepdim=True)
                return logits

        predictor = Predictor(
            cfg=cfg,
            student=_FakeStudent(),  # type: ignore[arg-type]
            classifier=_FakeClassifier(),  # type: ignore[arg-type]
            device="cpu",
        )
        probs = predictor.predict_study(catalog, "s1")
        expected = float(torch.sigmoid(torch.tensor(1.0)))
        assert np.allclose(probs, expected, atol=1e-5)

    def test_b2_use_masks_false_skips_mask_loading(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = _tiny_cfg(tmp_path, data={"use_masks": False})
        catalog = _dummy_catalog()
        (cfg.paths.data_root / "train_series" / "s2" / "ser3").mkdir(parents=True)

        def _forbid_mask(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("Không được gọi load_mask khi data.use_masks=False")

        monkeypatch.setattr("knee_mri.data.dataset.load_mask", _forbid_mask)
        monkeypatch.setattr(
            "knee_mri.data.dataset.build_volume",
            lambda *_a, **_kw: np.zeros(cfg.data.target_shape, dtype=np.float32),
        )

        ds = KneeDataset(["s2"], catalog, cfg, use_dummy_teacher=True, use_dummy_guidance=True)
        sample = ds[0]
        assert sample["volumes"][0].shape == cfg.data.target_shape

    def test_b3_attention_rollout_mean_pooling_ignores_cls_row(self) -> None:
        attn = torch.full((1, 2, 5, 5), 0.2)
        # Gán hàng CLS cực lệch — pooling="mean" phải bỏ qua hàng CLS này
        attn[:, :, 0, :] = torch.tensor([0.96, 0.01, 0.01, 0.01, 0.01])
        # Nhấn mạnh patch cuối cùng ở các hàng patch
        attn[:, :, 1:, :] = torch.tensor([0.05, 0.1, 0.1, 0.15, 0.6])

        mean_map = attention_rollout([attn], pooling="mean", skip_prefix_tokens=1)
        assert mean_map.shape == (1, 4)
        assert torch.isclose(mean_map.sum(), torch.tensor(1.0), atol=1e-5)
        assert int(mean_map.argmax(dim=-1).item()) == 3

    def test_b4_precompute_guidance_skips_build_volume_when_text_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = _tiny_cfg(
            tmp_path,
            vlm={"guidance_backend": "text_encoder", "guidance_use_images": False},
        )
        catalog = _dummy_catalog()

        def _forbid_build_volume(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("Không được gọi build_volume ở chế độ text-only")

        class _FakeEncoder:
            def encode(self, volume: np.ndarray | None, report: str) -> np.ndarray:
                assert volume is None
                assert isinstance(report, str)
                return np.ones(cfg.model.guidance_dim, dtype=np.float32)

        monkeypatch.setattr("knee_mri.pipeline.features.build_volume", _forbid_build_volume)
        monkeypatch.setattr(
            "knee_mri.pipeline.features.build_guidance_encoder", lambda *_a, **_kw: _FakeEncoder()
        )

        written = precompute_guidance(cfg, catalog, ["s1", "s2"], device="cpu")
        assert written == 2

    def test_b5_optimizer_excludes_pos_embed_and_depth_pos_from_weight_decay(
        self, tmp_path: Path
    ) -> None:
        vit_cfg = _tiny_cfg(tmp_path, model={"backbone": "vit3d", "early_metadata": True})
        vit_bundle = build_bundle(vit_cfg)
        vit_opt = build_optimizer(vit_bundle, vit_cfg)
        no_decay_ids = {
            id(p) for g in vit_opt.param_groups if g["weight_decay"] == 0.0 for p in g["params"]
        }
        assert isinstance(vit_bundle.student, ViT3DStudent)
        assert id(vit_bundle.student.pos_embed) in no_decay_ids
        assert id(vit_bundle.student.cls_token) in no_decay_ids
        assert vit_bundle.student.meta_pos is not None
        assert id(vit_bundle.student.meta_pos) in no_decay_ids

        cfg_25d = _tiny_cfg(
            tmp_path,
            model={"backbone": "backbone_25d", "timm_name": "resnet18", "pretrained": False},
        )
        bundle_25d = build_bundle(cfg_25d)
        opt_25d = build_optimizer(bundle_25d, cfg_25d)
        no_decay_25d = {
            id(p) for g in opt_25d.param_groups if g["weight_decay"] == 0.0 for p in g["params"]
        }
        assert isinstance(bundle_25d.student, Backbone25DStudent)
        assert id(bundle_25d.student.depth_pos) in no_decay_25d

    def test_b6_split_and_evaluate_weak(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = _tiny_cfg(tmp_path, train={"select_metric": "val_weak_auc"})
        catalog = _dummy_catalog()
        split = make_split(catalog, extra_val_ratio=0.5, seed=42)
        assert split.gold == ["s1"]
        assert "s1" in split.val
        assert len(split.val) >= 2

        monkeypatch.setattr(
            "knee_mri.data.dataset.build_volume",
            lambda *_a, **_kw: np.zeros(cfg.data.target_shape, dtype=np.float32),
        )
        # Tạo nhãn yếu đối lập cho s2/s3 để AUC tính được
        cfg.paths.ensure()
        (cfg.paths.weak_labels / "s2.json").write_text(
            json.dumps({LABELS[0]: 1, LABELS[1]: 0}), encoding="utf-8"
        )
        (cfg.paths.weak_labels / "s3.json").write_text(
            json.dumps({LABELS[0]: 0, LABELS[1]: 1}), encoding="utf-8"
        )

        val_ds = KneeDataset(
            ["s1", "s2", "s3"], catalog, cfg, use_dummy_teacher=True, use_dummy_guidance=True
        )
        loader = make_loader(val_ds, cfg, shuffle=False)
        bundle = build_bundle(cfg)
        report = evaluate_weak(bundle, loader, cfg, "cpu")
        assert report is not None
        assert not np.isnan(report.macro)


class TestArchitectureUpgrades:
    """Kiểm thử các nâng cấp kiến trúc 1.1–1.5."""

    def test_1_1_backbone_25d_forward_and_cam(self, tmp_path: Path) -> None:
        cfg = _tiny_cfg(
            tmp_path,
            model={
                "backbone": "backbone_25d",
                "timm_name": "resnet18",
                "pretrained": False,
                "early_metadata": True,
            },
        )
        student = build_student(cfg)
        assert isinstance(student, Backbone25DStudent)

        volume = torch.randn(2, 1, *cfg.data.target_shape)
        metadata = torch.randn(2, cfg.model.metadata_dim)
        feat, attns = student(volume, metadata, return_attn=True)
        assert feat.shape == (2, cfg.model.student_dim)
        assert len(attns) == 1
        assert attns[0].shape == (2, cfg.data.max_slices)

        cam = attention_to_volume(attns[0], student.grid, cfg.data.target_shape)
        assert cam.shape == cfg.data.target_shape

    def test_1_2_resize_volume_preserve_depth_and_cache_key(self, tmp_path: Path) -> None:
        # D < target_d: pad đối xứng, giữ nguyên giá trị lát giữa
        small = np.arange(4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
        padded = resize_volume_preserve_depth(small, (8, 8, 8))
        assert padded.shape == (8, 8, 8)
        assert np.array_equal(padded[2:6], small)

        # D > target_d: uniform sampling
        large = np.arange(16 * 8 * 8, dtype=np.float32).reshape(16, 8, 8)
        sampled = resize_volume_preserve_depth(large, (8, 8, 8))
        assert sampled.shape == (8, 8, 8)

        cfg = _tiny_cfg(tmp_path)
        key_preserve = cache_key(replace(cfg.data, depth_mode="preserve"), has_mask=False)
        key_interp = cache_key(replace(cfg.data, depth_mode="interpolate"), has_mask=False)
        assert key_preserve != key_interp

    def test_1_3_study_attention_mil_head(self, tmp_path: Path) -> None:
        cfg = _tiny_cfg(tmp_path, model={"study_pooling": "attention_mil"})
        head = build_classifier(cfg)
        assert isinstance(head, StudyAttentionMILHead)

        feats = torch.randn(5, cfg.model.student_dim)
        meta = torch.randn(5, cfg.model.metadata_dim)
        logits = head(feats, meta, counts=[2, 3])
        assert logits.shape == (2, NUM_LABELS)

        cfg_mean = _tiny_cfg(tmp_path, model={"study_pooling": "mean"})
        assert isinstance(build_classifier(cfg_mean), ClassifierHead)

    def test_1_4_vit3d_early_metadata(self, tmp_path: Path) -> None:
        cfg = _tiny_cfg(tmp_path, model={"backbone": "vit3d", "early_metadata": True})
        student = build_student(cfg)
        assert isinstance(student, ViT3DStudent)
        assert student.num_prefix_tokens == 2

        volume = torch.randn(2, 1, *cfg.data.target_shape)
        meta = torch.randn(2, cfg.model.metadata_dim)
        feat, attns = student(volume, meta, return_attn=True)
        assert feat.shape == (2, cfg.model.student_dim)
        patch_attn = attention_rollout(
            attns, pooling=cfg.model.pooling, skip_prefix_tokens=student.num_prefix_tokens
        )
        assert patch_attn.shape == (2, student.num_patches)

    def test_1_5_bottleneck_contrastive_projector_and_guidance_factory(
        self, tmp_path: Path
    ) -> None:
        proj = ContrastiveProjector(in_dim=3840, out_dim=512)
        params = sum(p.numel() for p in proj.parameters())
        assert params < 2_500_000  # giảm từ ~16.7M xuống ~2.2M

        cfg_text = _tiny_cfg(tmp_path, vlm={"guidance_backend": "text_encoder"})
        assert isinstance(build_guidance_encoder(cfg_text, device="cpu"), TextGuidanceEncoder)

        cfg_gemma = _tiny_cfg(tmp_path, vlm={"guidance_backend": "gemma"})
        assert isinstance(build_guidance_encoder(cfg_gemma, device="cpu"), GemmaGuidanceEncoder)
