# Kiến trúc — RSNA Knee Abnormality Detection (v0.2.0)

> Cập nhật đồng bộ sau đợt refactor v3 + Hướng A/B/C (xem chi tiết tại
> [`docs/model_review_and_roadmap.md`](model_review_and_roadmap.md) và
> [`REFACTORING_GUIDE.md`](../REFACTORING_GUIDE.md)).

## Thông tin then chốt từ dataset

- **Huấn luyện:** có cả ẢNH (DICOM series) và TEXT (radiology report đa ngôn ngữ).
  Cả **4407** study đều có `Report`; chỉ **58** có nhãn cấu trúc 12 cột.
- **Inference / Submit:** chỉ có ẢNH + metadata series (`Anatomical_Plane`,
  `Fluid_Sensitive`, `Fat_Suppression`). Không có report, không có internet trên Kaggle.
- **Đầu ra:** 12 xác suất multi-label mỗi study, đúng định dạng `sample_submission.csv`.

## Ý tưởng cốt lõi

- **Tiền xử lý bảo toàn chi tiết (`data/normalize.py`, `data/volume.py`):**
  Mặc định `target_shape = (32, 256, 256)` với `depth_mode: preserve` (sample/pad lát
  thật dọc trục D, resize bilinear in-plane `256×256` để giữ tổn thương mảnh 1–3 mm).
  SAM ROI crop tắt mặc định (`data.use_masks: false`) để tránh lệch miền train/test.
- **Nhãn yếu 3 trạng thái CheXpert (`labeling/llm_based.py`, `training/losses.py`):**
  VLM xuất `1` (present), `0` (absent), `-1` (not_mentioned). `bce_loss` và
  `asymmetric_loss` áp cơ chế **Partial-Label U-Ignore** (`train.uncertain_weight: 0.0`)
  để không phạt sai trên các cấu trúc bác sĩ không đề cập.
- **Student đa lựa chọn qua `build_student(cfg)` (`models/student/`):**
  1. `backbone_25d` (**mặc định**): Encoder 2.5D pretrain `timm` (`convnext_small.fb_in22k`)
     nhận bộ 3 lát kề `(d-1, d, d+1)` + Depth Positional Embedding + Early Metadata +
     **BiGRU dọc trục lát cắt** + Slice Attention Pooling.
  2. `dual_stream`: Kiến trúc lai 2 nhánh kết hợp `Backbone25DStudent` (độ phân giải cao)
     và **3DINO-ViT + LoRA** (`models/student/lora.py`, thuần PyTorch) qua Gated Fusion.
  3. `vit3d`: ViT-3D nhẹ (có `early_metadata`, `pos_embed` 3D) để tương thích ngược.
- **Gộp đa series theo từng bệnh lý (`models/heads.py`):**
  `StudyAttentionMILHead` dùng 12 query attention riêng cho 12 nhãn trên các series
  Sagittal / Coronal / Axial, dùng chung một đường forward duy nhất cho train, val và
  `Predictor` (khử lệch `sigmoid(mean)` vs `mean(sigmoid)`).
- **Teacher & Text-Guided KD (`models/teachers/`):**
  - Teacher ảnh: `3DINO-ViT` (`1024-d`, đóng băng, cache tại `artifacts/teacher_feats/`).
  - Teacher text: `TextGuidanceEncoder` (`BAAI/bge-m3`, `1024-d`, mặc định) hoặc
    `GemmaGuidanceEncoder`, kết hợp bottleneck `ContrastiveProjector` và `GuidanceBank`.

## Sơ đồ tổng thể

```mermaid
flowchart TD
    Img["Ảnh DICOM 3D (32x256x256)"] --> Stu
    Meta["Metadata series (Plane, Fluid, Fat)"] --> Stu
    Meta --> MIL
    Rep["Radiology Report (đa ngôn ngữ)"] --> Weak["VLM 3-state {1, 0, -1}"]
    Rep --> Txt["TextGuidanceEncoder (BAAI/bge-m3)"]

    subgraph S2["Huấn luyện (Text-Guided KD + U-Ignore)"]
        Img --> DINO["3DINO-ViT (Teacher ảnh)"]
        Stu["Student (2.5D+BiGRU / Dual-Stream LoRA)"] -->|KD cosine| DINO
        Stu -->|InfoNCE + GuidanceBank| Txt
        Stu -->|series features| MIL["StudyAttentionMILHead (12 queries)"]
        MIL -->|Partial-Label BCE / ASL| Weak
    end

    Note["Submit Kaggle (OFFLINE): Ảnh + Metadata -> Student (pretrained=False) -> StudyAttentionMILHead -> Sigmoid"]
    MIL -.-> Note
    Note -.-> Sub(("submission.csv (12 xác suất)"))
```

## Chiến lược Validation & Giải thích (S3)

- **Validation (`data/splits.py`, `training/trainer.py`):**
  Tách `Split(train, val, gold)`. Khi đặt `extra_val_ratio=0.1`, tập `val` chứa thêm ~10%
  study nhãn yếu để chọn `student_best.pt` ổn định theo `val_weak_auc` (lọc bỏ `-1`),
  còn 58 study gold chỉ dùng để đánh giá cuối.
- **Giải thích (`explain/cam.py`, `pipeline/explain_step.py`):**
  - Với `ViT3DStudent`: `attention_rollout(..., pooling=cfg.model.pooling)` hỗ trợ cả
    `mean` lẫn `cls` và tự bỏ qua prefix tokens (`cls` + `early_metadata`).
  - Với `Backbone25DStudent` / `DualStreamStudent`: trải trọng số chú ý theo lát cắt
    `(B, D)` thành bản đồ CAM 3D `(D, H, W)`.
