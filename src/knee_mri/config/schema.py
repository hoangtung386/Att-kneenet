"""Schema cấu hình dạng dataclass bất biến."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from knee_mri.constants import (
    TEST_CSV,
    TEST_SERIES_CSV,
    TEST_SERIES_DIR,
    TRAIN_CSV,
    TRAIN_SERIES_CSV,
    TRAIN_SERIES_DIR,
)


@dataclass(frozen=True, slots=True)
class Paths:
    """Đường dẫn dataset và artifacts. Mọi đường dẫn con là property dẫn xuất."""

    data_root: Path
    artifacts_root: Path
    dino_code_dir: Path
    #: Thư mục cache volume riêng (vd. ổ SSD cục bộ ``/content`` của Colab, nhanh hơn Drive
    #: hàng chục lần). ``None`` → ``artifacts_root/volumes``.
    volumes_dir: Path | None = None

    @property
    def train_csv(self) -> Path:
        return self.data_root / TRAIN_CSV

    @property
    def train_series_csv(self) -> Path:
        return self.data_root / TRAIN_SERIES_CSV

    @property
    def test_csv(self) -> Path:
        return self.data_root / TEST_CSV

    @property
    def test_series_csv(self) -> Path:
        return self.data_root / TEST_SERIES_CSV

    @property
    def volumes(self) -> Path:
        return self.volumes_dir if self.volumes_dir is not None else self.artifacts_root / "volumes"

    @property
    def masks(self) -> Path:
        return self.artifacts_root / "masks"

    @property
    def checkpoints(self) -> Path:
        return self.artifacts_root / "checkpoints"

    @property
    def logs(self) -> Path:
        return self.artifacts_root / "logs"

    @property
    def cams(self) -> Path:
        return self.artifacts_root / "cams"

    @property
    def reports(self) -> Path:
        return self.artifacts_root / "reports"

    @property
    def guidance(self) -> Path:
        return self.artifacts_root / "guidance"

    @property
    def teacher_feats(self) -> Path:
        return self.artifacts_root / "teacher_feats"

    @property
    def weak_labels(self) -> Path:
        return self.artifacts_root / "weak_labels"

    @property
    def predictions(self) -> Path:
        return self.artifacts_root / "predictions"

    def series_dir(self, study_uid: str, series_uid: str) -> Path | None:
        """Tìm thư mục chứa DICOM của một series, thử cả train lẫn test."""
        for sub in (TRAIN_SERIES_DIR, TEST_SERIES_DIR):
            candidate = self.data_root / sub / study_uid / series_uid
            if candidate.is_dir():
                return candidate
        return None

    def ensure(self) -> None:
        """Tạo các thư mục artifacts."""
        for directory in (
            self.masks,
            self.volumes,
            self.checkpoints,
            self.logs,
            self.cams,
            self.reports,
            self.guidance,
            self.teacher_feats,
            self.weak_labels,
            self.predictions,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True, slots=True)
class DataCfg:
    """Tham số dựng volume và chọn series."""

    volume_size: tuple[int, int]
    max_slices: int
    max_series: int
    cache_volumes: bool
    norm_mode: str
    prefer_plane: str
    prefer_fluid: int
    prefer_fatsupp: int
    use_masks: bool = False
    depth_mode: str = "preserve"

    @property
    def target_shape(self) -> tuple[int, int, int]:
        """Shape ``(D, H, W)`` cố định của mọi volume sau khi dựng."""
        return (self.max_slices, *self.volume_size)


@dataclass(frozen=True, slots=True)
class ModelCfg:
    """Kích thước và lựa chọn kiến trúc các thành phần model."""

    patch_size: tuple[int, int, int]
    student_dim: int
    student_depth: int
    student_heads: int
    student_mlp_dim: int
    student_dropout: float
    teacher_dim: int
    guidance_dim: int
    contrast_dim: int
    metadata_dim: int
    use_metadata: bool
    pooling: str
    backbone: str = "backbone_25d"
    timm_name: str = "convnext_small.fb_in22k"
    pretrained: bool = True
    study_pooling: str = "attention_mil"
    early_metadata: bool = True
    slice_seq_layers: int = 1
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_last_blocks: int = 4
    dino_fallback_vit3d: bool = False


@dataclass(frozen=True, slots=True)
class AslCfg:
    gamma_neg: float
    gamma_pos: float
    clip: float


@dataclass(frozen=True, slots=True)
class LossWeights:
    kd: float
    contrast: float
    cls: float


@dataclass(frozen=True, slots=True)
class TrainCfg:
    """Tham số vòng huấn luyện."""

    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    warmup_ratio: float
    grad_clip: float
    num_workers: int
    amp_dtype: str
    log_every: int
    loss: LossWeights
    cls_loss: str
    temp: float
    asl: AslCfg
    memory_bank_size: int
    select_metric: str = "val_gold_auc"
    uncertain_weight: float = 0.0


@dataclass(frozen=True, slots=True)
class VlmCfg:
    """Cấu hình VLM / text encoder cho weak label, guidance và sinh report."""

    model_id: str
    dtype: str
    guidance_max_slices: int
    guidance_use_images: bool
    max_report_chars: int
    max_new_tokens: int
    guidance_backend: str = "text_encoder"
    text_encoder_id: str = "BAAI/bge-m3"
    tri_state_labels: bool = True


@dataclass(frozen=True, slots=True)
class SamCfg:
    model_id: str


@dataclass(frozen=True, slots=True)
class DinoCfg:
    """3DINO-ViT — teacher / nhánh 3D, license CC BY-NC-ND (không sửa code vendor)."""

    repo_url: str
    config_name: str
    weight_file: str
    input_size: int

    def weights_path(self, artifacts_root: Path) -> Path:
        return artifacts_root / self.weight_file


@dataclass(frozen=True, slots=True)
class Config:
    """Cấu hình đầy đủ của một lần chạy."""

    env: str
    seed: int
    paths: Paths
    data: DataCfg
    model: ModelCfg
    train: TrainCfg
    vlm: VlmCfg
    sam: SamCfg
    dino: DinoCfg


__all__ = [
    "AslCfg",
    "Config",
    "DataCfg",
    "DinoCfg",
    "LossWeights",
    "ModelCfg",
    "Paths",
    "SamCfg",
    "TrainCfg",
    "VlmCfg",
]
