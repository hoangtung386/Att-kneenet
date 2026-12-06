# Hướng dẫn Refactor Toàn diện — Att-kneenet

Tài liệu này là hướng dẫn sửa code chi tiết, từng bước một, để xử lý **toàn bộ** các điểm nghẽn kiến trúc (`1.1–1.5`) và lỗi kỹ thuật (`B1–B6`) đã chỉ ra trong [`docs/model_review_and_roadmap.md`](docs/model_review_and_roadmap.md).

Mọi thay đổi dưới đây đều tuân thủ nghiêm ngặt 8 bất biến trong `README.md` (đặc biệt: `build_volume()` luôn trả đúng `cfg.data.target_shape`, `Dataset.__getitem__` không gọi model/CSV/mạng, không có hằng số config cấp module, mọi loss giữ đồ thị gradient, `torch.load(..., weights_only=True)`) và vượt qua cổng `make check` (`ruff`, `mypy`, `pytest`).

---

## Quy trình làm việc & kiểm thử chuẩn

Trước và sau **mỗi bước** refactor, chạy bộ kiểm tra sau để đảm bảo không phá vỡ 325 test hiện có:

```bash
uv sync --extra dev --extra eval --extra viz
uv run ruff check src tests scripts
uv run mypy src/knee_mri
uv run pytest -q
```

---

## GIAI ĐOẠN 1 — Sửa lỗi kỹ thuật & đo baseline (Ưu tiên làm trước)

Mục tiêu: loại bỏ toàn bộ sai lệch giữa train/val/inference, cắt lãng phí I/O, tránh domain shift từ SAM mask, và đo baseline thực tế bằng `knee-probe`.

---

### Bước 1.1 — Chạy chẩn đoán baseline (chưa sửa code)

Trước khi huấn luyện lại student, chạy trên Colab (nơi có sẵn cache `teacher_feats` và `guidance`):

```bash
uv run python scripts/probe.py --env colab
uv run python scripts/similarity.py --env colab
```

- Nếu `probe` đạt macro AUC `≳ 0.65` trên 58 study gold → đặc trưng 3DINO và weak label có tín hiệu tốt, tiến hành tiếp Giai đoạn 1 → 3.
- Nếu `similarity` báo cosine trung bình giữa các vector guidance `> 0.95` → xác nhận cần thay Gemma-12B bằng text encoder chuyên dụng ở Bước 3.3.

---

### Bước 1.2 — Đồng bộ công thức gộp xác suất giữa Val và Inference (`B1`)

**Nguyên nhân:** `trainer.py:265, 301` tính `sigmoid(mean(logits))` qua các series, trong khi `predictor.py:94` lại tính `mean(sigmoid(logits))`.

#### 1) Sửa `src/knee_mri/inference/predictor.py` (dòng 90–95)

```python
# TRƯỚC (dòng 94)
return torch.sigmoid(logits.float()).mean(dim=0).cpu().numpy().astype(np.float32)

# SAU
study_logits = logits.float().mean(dim=0)
return torch.sigmoid(study_logits).cpu().numpy().astype(np.float32)
```

#### 2) Cập nhật `tests/test_inference.py`

Thêm test xác minh `Predictor.predict_study` cho kết quả khớp `sigmoid(mean(logits))` (khác `mean(sigmoid(logits))` khi các series có logit trái dấu):

```python
def test_predict_study_averages_logits_before_sigmoid(monkeypatch, tiny_cfg, synthetic_catalog):
    """B1: Predictor phải tính sigmoid(mean(logits)) giống hệt trainer.evaluate()."""
    # Mock student + classifier trả về 2 series với logit [+4.0, -2.0]
    # sigmoid(mean([4, -2])) = sigmoid(1.0) ≈ 0.7311
    # mean(sigmoid([4, -2])) ≈ 0.5506
    ...
    assert np.allclose(probs, torch.sigmoid(torch.tensor(1.0)).item(), atol=1e-4)
```

---

### Bước 1.3 — Loại trừ `pos_embed` khỏi `weight_decay` (`B5`)

**Nguyên nhân:** `trainer.py:148` chỉ loại `ndim <= 1`, `.bias`, `cls_token`, quên `pos_embed` (tensor 3 chiều `(1, 513, 768)`), khiến positional embedding bị kéo về 0 bởi `weight_decay=0.05`.

#### 1) Sửa `src/knee_mri/training/trainer.py` (dòng 142–152)

```python
# TRƯỚC (dòng 148)
if parameter.ndim <= 1 or name.endswith(".bias") or "cls_token" in name:
    no_decay.append(parameter)

# SAU
if (
    parameter.ndim <= 1
    or name.endswith(".bias")
    or "cls_token" in name
    or "pos_embed" in name
):
    no_decay.append(parameter)
```

#### 2) Cập nhật `tests/test_trainer.py`

Thêm test kiểm tra nhóm tham số của `build_optimizer(bundle, cfg)`:

```python
def test_optimizer_excludes_pos_embed_from_weight_decay(tiny_cfg):
    bundle = build_bundle(tiny_cfg)
    optimizer = build_optimizer(bundle, tiny_cfg)
    no_decay_group = next(g for g in optimizer.param_groups if g["weight_decay"] == 0.0)
    no_decay_ids = {id(p) for p in no_decay_group["params"]}
    assert id(bundle.student.pos_embed) in no_decay_ids
    assert id(bundle.student.cls_token) in no_decay_ids
```

---

### Bước 1.4 — Bỏ đọc DICOM thừa khi `vlm.guidance_use_images: false` (`B4`)

**Nguyên nhân:** `pipeline/features.py:89-99` luôn gọi `representative_series` và `build_volume` ngay cả khi `cfg.vlm.guidance_use_images` là `False`.

#### 1) Sửa `src/knee_mri/models/teachers/gemma_guidance.py` (dòng 90–103)

```python
def encode(self, volume: np.ndarray | None, report: str) -> np.ndarray:
    import torch

    self._ensure_loaded()
    if self.use_images and volume is None:
        raise ValueError("guidance_use_images=True nhưng không truyền volume.")
    images = self._to_pil_images(volume) if (self.use_images and volume is not None) else []
```

#### 2) Sửa `src/knee_mri/pipeline/features.py` (dòng 84–108)

```python
for index, study_uid in enumerate(study_uids):
    destination = cfg.paths.guidance / f"{study_uid}.npy"
    if destination.is_file() and not overwrite:
        continue

    volume: np.ndarray | None = None
    if cfg.vlm.guidance_use_images:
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
            volume = None

    try:
        vector = encoder.encode(volume, catalog.report(study_uid))
    except Exception as exc:  # noqa: BLE001
        ...
```

#### 3) Cập nhật `tests/test_pipeline.py`

Thêm test monkeypatch `build_volume` để raise `AssertionError("Không được gọi build_volume")` khi `cfg.vlm.guidance_use_images == False`, và xác nhận `precompute_guidance` vẫn ghi đủ file `.npy`.

---

### Bước 1.5 — Kiểm soát chặt SAM Mask & loại bỏ Domain Shift (`B2`)

**Nguyên nhân:**
1. Nếu train có mask (crop ~50% vùng giữa) nhưng tập test không chạy SAM (`mask=None`), student bị lệch miền train/test.
2. `precompute_teacher_features` (`pipeline/features.py:49-54`) gọi `build_volume(series_dir, cfg.data)` (resize xuống `128×128` trước) rồi mới đưa `mask` cho `teacher.extract(volume, mask)` (crop lần hai trên ảnh mờ), khác với `KneeDataset` crop trực tiếp trên DICOM thô.

#### 1) Thêm cờ `data.use_masks` vào schema và YAML
- **`configs/base.yaml`** (trong mục `data:`):
  ```yaml
  use_masks: false  # mặc định tắt để tránh lệch miền train/test và tiết kiệm ~85h SAM
  ```
- **`src/knee_mri/config/schema.py`** (`DataCfg`, dòng 126–137):
  ```python
  @dataclass(frozen=True, slots=True)
  class DataCfg:
      volume_size: tuple[int, int]
      max_slices: int
      max_series: int
      cache_volumes: bool
      use_masks: bool
      norm_mode: str
      prefer_plane: str
      prefer_fluid: int
      prefer_fatsupp: int
  ```
- **`src/knee_mri/config/loader.py`**: truyền `use_masks=bool(data_raw.get("use_masks", False))` khi dựng `DataCfg`.

#### 2) Thống nhất điểm nạp mask ở cả 4 nơi
- **`src/knee_mri/data/dataset.py`** (dòng 158):
  ```python
  mask = load_mask(study_uid, series.series_uid, self.cfg.paths.masks) if self.cfg.data.use_masks else None
  ```
- **`src/knee_mri/inference/predictor.py`** (dòng 76):
  ```python
  mask = load_mask(study_uid, series.series_uid, self.cfg.paths.masks) if self.cfg.data.use_masks else None
  ```
- **`src/knee_mri/pipeline/explain_step.py`** (dòng 78):
  ```python
  mask = load_mask(study_uid, series.series_uid, cfg.paths.masks) if cfg.data.use_masks else None
  ```
- **`src/knee_mri/pipeline/features.py`** (dòng 48–55): crop trên DICOM thô **trước** khi resize, giống hệt `KneeDataset`, rồi truyền `mask=None` vào `teacher.extract`:
  ```python
  mask = load_mask(study_uid, series.series_uid, cfg.paths.masks) if cfg.data.use_masks else None
  try:
      volume = build_volume(series_dir, cfg.data, mask=mask)
  except (EmptySeriesError, ValueError) as exc:
      logger.warning("Bỏ qua series %s: %s", series.series_uid[:16], exc)
      continue
  save_npy(teacher.extract(volume, mask=None), destination)
  ```

---

### Bước 1.6 — Sửa `attention_rollout` tương thích với `pooling: mean` (`B3`)

**Nguyên nhân:** Khi `model.pooling == "mean"`, `tokens[:, 0]` (CLS) không nhận gradient trực tiếp, nhưng `attention_rollout()` vẫn chỉ đọc hàng `rollout[:, 0, 1:]`.

#### 1) Sửa `src/knee_mri/explain/cam.py` (dòng 29–58)

```python
def attention_rollout(
    attentions: Sequence[Tensor],
    *,
    pooling: str = "cls",
    keep_cls: bool = False,
) -> Tensor:
    """Nhân dồn attention qua các tầng để ra bản đồ quan trọng theo patch.

    - ``pooling="cls"``: đọc dòng của token CLS (``rollout[:, 0, 1:]``).
    - ``pooling="mean"``: trung bình trọng số mà mọi patch dồn về từng patch
      (``rollout[:, 1:, 1:].mean(dim=1)``), khớp với nhánh mean-pooling của student.
    """
    if not attentions:
        raise NoAttentionError("Danh sách attention rỗng. Hãy gọi student với return_attn=True.")

    num_tokens = attentions[0].shape[-1]
    device = attentions[0].device
    identity = torch.eye(num_tokens, device=device).unsqueeze(0)
    rollout = identity.clone()

    for attention in attentions:
        averaged = attention.mean(dim=1)  # (B, N, N)
        augmented = averaged + identity
        augmented = augmented / augmented.sum(dim=-1, keepdim=True)
        rollout = augmented @ rollout

    if pooling == "mean":
        patch_attention = rollout[:, 1:, 1:].mean(dim=1)
    else:
        patch_attention = rollout[:, 0] if keep_cls else rollout[:, 0, 1:]

    return patch_attention / patch_attention.sum(dim=-1, keepdim=True).clamp(min=1e-8)
```

#### 2) Sửa `src/knee_mri/pipeline/explain_step.py` (dòng 97–99)

```python
cam = attention_to_volume(
    attention_rollout(attentions, pooling=cfg.model.pooling),
    predictor.student.grid,
    cfg.data.target_shape,
)
```

#### 3) Cập nhật `tests/test_explain.py`
Thêm test kiểm tra `attention_rollout(attns, pooling="mean")` trả về shape `(B, N - 1)`, tổng bằng 1, và không phụ thuộc vào giá trị của hàng CLS.

---

## GIAI ĐOẠN 2 — Độ phân giải, Class-wise Attention MIL & Early Metadata

Mục tiêu: bảo toàn chi tiết giải phẫu nhỏ (rách sụn chêm, đứt ACL bán phần) và để mô hình tự học trọng số theo từng bệnh lý trên từng mặt phẳng/chuỗi xung.

---

### Bước 2.1 — Tăng độ phân giải in-plane & bỏ nội suy lát thừa (`1.2`)

#### 1) Thêm tùy chọn `depth_mode` trong `src/knee_mri/data/normalize.py` & `volume.py`

Thay vì nội suy 24 lát thật lên 64 lát (nhân bản dữ liệu), hỗ trợ chế độ `center_pad_or_sample` cho trục D:
- Nếu `D_raw > target_D`: lấy mẫu đều `target_D` lát (uniform sampling) dọc theo vùng khớp gối.
- Nếu `D_raw < target_D`: đối xứng pad bằng giá trị nền (`volume.min()`) về đúng `target_D` — **không làm nhòe lát cắt thật**.
- Hai trục `(H, W)` vẫn resize bilinear về `(256, 256)`.

```python
# Thêm vào src/knee_mri/data/normalize.py
def resize_volume_preserve_depth(
    volume: np.ndarray,
    target_shape: tuple[int, int, int],
) -> np.ndarray:
    """Resize (H, W) bilinear; trục D chỉ uniform-sample hoặc pad đối xứng."""
    target_d, target_h, target_w = target_shape
    vol = np.asarray(volume, dtype=np.float32)
    # 1. Xử lý trục D
    depth = vol.shape[0]
    if depth > target_d:
        idx = np.linspace(0, depth - 1, target_d).round().astype(np.intp)
        vol = vol[idx]
    elif depth < target_d:
        pad_total = target_d - depth
        pad_before = pad_total // 2
        pad_after = pad_total - pad_before
        fill = float(vol.min())
        vol = np.pad(vol, ((pad_before, pad_after), (0, 0), (0, 0)), constant_values=fill)
    # 2. Resize H, W
    vol = _resize_axis(vol, int(target_h), axis=1)
    vol = _resize_axis(vol, int(target_w), axis=2)
    return np.ascontiguousarray(vol, dtype=np.float32)
```

#### 2) Cập nhật `configs/base.yaml` & `configs/env.colab.yaml`

```yaml
data:
  volume_size: [256, 256]   # tăng gấp đôi độ phân giải in-plane
  max_slices: 32            # sát số lát thật (24–34 lát), giảm 2x bộ nhớ trục D
  depth_mode: preserve      # preserve | interpolate
  cache_volumes: true       # cache float16 lên đĩa local Colab (/content/cache/volumes)

model:
  patch_size: [4, 16, 16]   # (32/4, 256/16, 256/16) = (8, 16, 16) = 2048 patch (nếu dùng ViT-3D)
```

> **Lưu ý về cache:** Khi đổi `volume_size`, `max_slices` hoặc `use_masks`, **bắt buộc xóa** thư mục `artifacts/volumes/` cũ để tránh nạp nhầm volume cũ khác shape. Có thể đưa khóa `target_shape` vào tên thư mục con `artifacts/volumes/32x256x256/` trong `src/knee_mri/data/cache.py`.

---

### Bước 2.2 — Thay Mean Pooling phẳng bằng Class-wise Attention MIL Head (`1.3`)

**Mục tiêu:** Thay vì chia đều 1/4 trọng số cho cả 4 series, dùng **12 query vector học được** (1 query cho mỗi bệnh lý) để chấm điểm attention qua các series của cùng một study. Nhờ đó:
- Nhãn `ACL Tear` tự học dồn trọng số vào series `Sagittal` + `Fluid_Sensitive`.
- Nhãn `PF OA` tự học dồn trọng số vào series `Axial`.

#### 1) Thêm `StudyAttentionMILHead` vào `src/knee_mri/models/heads.py`

```python
class StudyAttentionMILHead(nn.Module):
    """Gộp đặc trưng mức series -> logits mức study (B, num_labels) bằng Class-wise Attention MIL."""

    def __init__(self, cfg: Config, *, num_labels: int = NUM_LABELS) -> None:
        super().__init__()
        dim = cfg.model.student_dim
        self.num_labels = num_labels
        self.use_metadata = cfg.model.use_metadata
        self.metadata_encoder = (
            MetadataEncoder(dim, in_dim=cfg.model.metadata_dim) if self.use_metadata else None
        )
        fused_dim = dim * 2 if self.use_metadata else dim
        self.proj = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        # 12 query riêng cho 12 bệnh lý + 12 vector phân loại riêng
        self.class_queries = nn.Parameter(torch.randn(num_labels, 256) * 0.02)
        self.class_weights = nn.Parameter(torch.randn(num_labels, 256) * 0.02)
        self.class_bias = nn.Parameter(torch.zeros(num_labels))

    def forward_study(self, features: Tensor, metadata: Tensor | None = None) -> Tensor:
        """features: (K_series, dim), metadata: (K_series, metadata_dim) -> (num_labels,)."""
        if self.metadata_encoder is not None:
            if metadata is None:
                raise ValueError("StudyAttentionMILHead cần metadata khi use_metadata=True.")
            features = torch.cat([features, self.metadata_encoder(metadata)], dim=-1)
        h = self.proj(features)  # (K, 256)
        # Attention theo từng nhãn: (C, K)
        attn_logits = torch.einsum("cd,kd->ck", self.class_queries, h) / (h.shape[-1] ** 0.5)
        attn_weights = torch.softmax(attn_logits, dim=-1)  # (C, K)
        pooled = torch.einsum("ck,kd->cd", attn_weights, h)  # (C, 256)
        return (pooled * self.class_weights).sum(dim=-1) + self.class_bias  # (C,)

    def forward(
        self,
        features: Tensor,
        metadata: Tensor | None,
        counts: Sequence[int],
    ) -> Tensor:
        """Nhận batch làm phẳng (N_series, dim) + counts -> (B, num_labels)."""
        from knee_mri.data.collate import split_per_study

        feat_chunks = split_per_study(features, counts)
        meta_chunks = split_per_study(metadata, counts) if metadata is not None else [None] * len(counts)
        return torch.stack(
            [self.forward_study(f, m) for f, m in zip(feat_chunks, meta_chunks, strict=True)]
        )
```

#### 2) Cập nhật các điểm gọi classifier
- **`src/knee_mri/training/trainer.py`**:
  - Trong `build_bundle(cfg)`: chọn `StudyAttentionMILHead(cfg)` khi `cfg.model.study_pooling == "attention_mil"` (mặc định mới), giữ `ClassifierHead(cfg)` cho `"mean"` để tương thích checkpoint cũ.
  - Trong `compute_losses()` và `evaluate()`: gọi `study_logits = bundle.classifier(features, metadata, counts)` trực tiếp (không cần `pool_per_study(logits, counts)` bên ngoài nữa).
- **`src/knee_mri/inference/predictor.py`**:
  - Trong `predict_study()`: gọi `study_logits = self.classifier(features, meta_tensor, [len(volumes)])[0]`, rồi `torch.sigmoid(study_logits.float())`. Đảm bảo train/val/inference dùng **cùng một hàm forward duy nhất**.

---

### Bước 2.3 — Đưa Metadata vào sớm hơn trong Backbone (`1.4`)

Nếu vẫn dùng `ViT3DStudent`, thêm 1 **metadata token** ghép cùng `cls_token` trước khi đi qua 6 `AttentionBlock`:

- **`src/knee_mri/models/student/vit3d.py`**:
  - Thêm `self.meta_embed = nn.Linear(cfg.model.metadata_dim, self.dim)` khi `cfg.model.use_metadata`.
  - Trong `forward(self, volume, metadata=None, *, return_attn=False)`:
    - Khi có `metadata`, chiếu `meta_tok = self.meta_embed(metadata).unsqueeze(1)` (`(B, 1, dim)`) và ghép `[cls, meta_tok, patch_tokens]`.
    - Lưu ý cập nhật `sinusoidal_position_embedding_3d` (thêm 1 hàng 0 cho `meta_tok`) và loại bỏ cả `cls` lẫn `meta_tok` khi tính `tokens[:, 2:].mean(dim=1)` hoặc CAM rollout.

---

## GIAI ĐOẠN 3 — Backbone có Pretrain, Validation chuẩn & Text-Guided KD gọn nhẹ

Đây là giai đoạn quyết định trần AUC của dự án.

---

### Bước 3.1 — Thay ViT-3D train từ đầu bằng Backbone có Pretrain (`1.1`)

Tạo factory `build_student(cfg: Config) -> nn.Module` trong `src/knee_mri/models/student/__init__.py` hỗ trợ 3 lựa chọn qua `cfg.model.backbone`:
1. `"vit3d"` — giữ nguyên `ViT3DStudent` (tương thích ngược).
2. `"backbone_25d"` (**Khuyên dùng làm mặc định mới**): 2.5D Pretrained `timm` encoder + Slice Attention Pooling.
3. `"dino_lora"` (tùy chọn 3D): 3DINO-ViT đóng băng + LoRA rank 8 trên các lớp `qkv`/`proj` ở 4 block cuối.

#### Triển khai Phương án A — `src/knee_mri/models/student/backbone_25d.py`

Ý tưởng: biến volume `(B, 1, D, H, W)` thành `D` bộ 3 lát kề nhau `(B, D, 3, H, W)` (nhân bản biên cho lát đầu/cuối), mã hóa từng lát bằng `timm.create_model(cfg.model.timm_name, pretrained=True, num_classes=0)` (ví dụ `convnext_small.fb_in22k_ft_in1k_384` hoặc `eva02_base_patch14_448`), sau đó gom dọc trục lát cắt bằng Attention Pooling + Positional Embedding 1D theo độ sâu.

```python
"""Student 2.5D dùng backbone pretrain (timm) + Attention Pooling theo lát cắt."""

from __future__ import annotations

import timm
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from knee_mri.config.schema import Config


class Backbone25DStudent(nn.Module):
    """Nhận volume (B, 1, D, H, W) -> đặc trưng mức series (B, student_dim)."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.volume_shape = cfg.data.target_shape
        self.dim = cfg.model.student_dim
        self.encoder = timm.create_model(
            cfg.model.timm_name,
            pretrained=cfg.model.pretrained,
            num_classes=0,
            in_chans=3,
        )
        enc_dim = int(self.encoder.num_features)
        self.proj = nn.Linear(enc_dim, self.dim) if enc_dim != self.dim else nn.Identity()
        self.depth_pos = nn.Parameter(torch.zeros(1, self.volume_shape[0], self.dim))
        self.slice_attn = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.norm = nn.LayerNorm(self.dim)
        nn.init.trunc_normal_(self.depth_pos, std=0.02)

    @staticmethod
    def _to_25d_triplets(volume: Tensor) -> Tensor:
        """(B, 1, D, H, W) -> (B, D, 3, H, W) bằng 3 lát kề (d-1, d, d+1)."""
        x = volume[:, 0]  # (B, D, H, W)
        padded = F.pad(x, (0, 0, 0, 0, 1, 1), mode="replicate")  # (B, D+2, H, W)
        return torch.stack([padded[:, :-2], padded[:, 1:-1], padded[:, 2:]], dim=2)

    def forward(self, volume: Tensor, *, return_attn: bool = False) -> tuple[Tensor, list[Tensor]]:
        bsz, _, depth, height, width = volume.shape
        triplets = self._to_25d_triplets(volume).reshape(bsz * depth, 3, height, width)
        feats = self.proj(self.encoder(triplets)).reshape(bsz, depth, self.dim)
        feats = feats + self.depth_pos[:, :depth]

        weights = torch.softmax(self.slice_attn(feats), dim=1)  # (B, D, 1)
        pooled = (feats * weights).sum(dim=1)
        attns = [weights.squeeze(-1)] if return_attn else []
        return self.norm(pooled), attns
```

#### Cấu hình YAML đi kèm (`configs/base.yaml` + `src/knee_mri/config/schema.py`)

```yaml
model:
  backbone: backbone_25d                # vit3d | backbone_25d
  timm_name: convnext_small.fb_in22k    # hoặc resnet34d cho smoke/local
  pretrained: true                      # đặt false trong env.test.yaml để unit test không tải mạng
  study_pooling: attention_mil          # mean | attention_mil
```

> **Lưu ý unit test:** Trong `configs/env.test.yaml`, luôn đặt `model.pretrained: false` và `model.timm_name: resnet18` (hoặc giữ `backbone: vit3d` nhỏ) để `pytest` chạy offline không tải weights từ internet.

---

### Bước 3.2 — Tách Validation chọn checkpoint khỏi 58 study Gold (`B6`)

**Nguyên nhân:** 58 study gold có phân bố nặng bệnh hơn tập train và sai số chuẩn AUC ±0.08–0.12. Dùng chính 58 study này chọn `student_best.pt` dễ overfit vào nhiễu.

#### 1) Sửa `src/knee_mri/data/splits.py`

Mở rộng `Split` thành 3 tập rời nhau:
- `train`: ~90% study không có gold (~3.914 study).
- `val_weak`: ~10% study không có gold (~435 study) — dùng để chọn `student_best.pt` ổn định hơn (~7.5× số mẫu).
- `test_gold`: toàn bộ 58 study gold — chỉ dùng để log theo dõi & đánh giá cuối cùng (không dùng để early stopping).

```python
@dataclass(frozen=True, slots=True)
class Split:
    train: list[str]
    val: list[str]
    gold: list[str] = ()
```

#### 2) Sửa `src/knee_mri/training/trainer.py`
- Thêm `evaluate_weak(bundle, loader, cfg, device)` đo macro AUC trên `weak_labels` của tập `val`.
- Thêm cấu hình `train.select_metric: val_weak_auc` (chấp nhận `"val_weak_auc"` hoặc `"val_gold_auc"`).
- Mỗi epoch log cả hai: `val_weak_auc` (để lưu `student_best.pt`) và `val_gold_auc` (để quan sát độ khái quát lên nhãn người gán).

---

### Bước 3.3 — Tinh gọn nhánh Text-Guided KD & Contrastive Projector (`1.5`)

Nếu bạn muốn bật lại nhánh InfoNCE (`train.loss.contrast > 0`):

#### 1) Thu nhỏ `ContrastiveProjector` trong `src/knee_mri/models/heads.py` (dòng 95–108)

Tránh lớp ẩn `3840 → 3840` (16.7M tham số):

```python
class ContrastiveProjector(nn.Module):
    """Chiếu sang không gian contrastive chung với bottleneck tránh overfit."""

    def __init__(self, in_dim: int, out_dim: int, *, hidden: int | None = None) -> None:
        super().__init__()
        hidden = hidden or min(in_dim, max(out_dim, 512))
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, feature: Tensor) -> Tensor:
        return F.normalize(self.proj(feature), dim=-1)
```

#### 2) Thay Gemma-12B bằng Text Encoder đa ngôn ngữ chuyên dụng

Tạo `src/knee_mri/models/teachers/text_guidance.py` dùng `BAAI/bge-m3` hoặc `intfloat/multilingual-e5-large` (`hidden_size = 1024`):
- Chỉ encode đúng nội dung `report` (không nối prompt cố định 45 token).
- Mean-pool theo `attention_mask` + L2-normalize.
- Tốc độ precompute cho 4.407 report chỉ mất **~1–2 phút** trên 1 GPU (thay vì 2 giờ với Gemma-12B) và không bị hiện tượng co cụm cosine của decoder LLM.
- Cập nhật `configs/base.yaml`:
  ```yaml
  model:
    guidance_dim: 1024
  train:
    loss:
      contrast: 0.3          # chỉ bật sau khi knee-similarity xác nhận phân bố cosine tách biệt
    memory_bank_size: 2048
  ```

---

## Bảng tổng hợp kiểm thử & nghiệm thu theo từng giai đoạn

| Giai đoạn | File chính được sửa | Điều kiện nghiệm thu (DoD) |
|---|---|---|
| **Giai đoạn 1** (`B1–B5`) | `predictor.py`, `trainer.py`, `features.py`, `gemma_guidance.py`, `dataset.py`, `explain_step.py`, `cam.py`, `schema.py`, `loader.py`, `base.yaml` | `uv run pytest`, `ruff`, `mypy` đều xanh; `probe.py` cho số đo baseline; `predict_study` khớp `evaluate()`; `pos_embed` không bị weight decay. |
| **Giai đoạn 2** (`1.2–1.4`) | `normalize.py`, `volume.py`, `cache.py`, `heads.py`, `vit3d.py`, `trainer.py`, `predictor.py`, `base.yaml`, `env.colab.yaml` | Volume shape `(32, 256, 256)` cache được ở float16; `StudyAttentionMILHead` chạy end-to-end qua train/val/predict và vượt AUC của mean pooling. |
| **Giai đoạn 3** (`1.1`, `B6`, `1.5`) | `student/backbone_25d.py`, `student/__init__.py`, `splits.py`, `trainer.py`, `heads.py`, `teachers/text_guidance.py` | Smoke test offline (`pretrained=false`) xanh 100%; full run trên Colab hội tụ rõ trên `val_weak_auc` và cải thiện đáng kể `val_gold_auc` so với baseline `knee-probe`. |
