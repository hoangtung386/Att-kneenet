# RSNA Knee MRI — Phát hiện bất thường đa nhãn

Phát hiện 12 bệnh lý khớp gối từ MRI, dùng **text-guided knowledge distillation**:
huấn luyện bằng ảnh + radiology report, nhưng lúc inference **chỉ cần ảnh + metadata series**.

Bài toán cốt lõi: chỉ 58/4407 study có nhãn do người gán, nhưng cả 4407 đều có
report. Ta bóc tri thức từ 4407 cặp (ảnh, report) thay vì chỉ dựa vào 58 nhãn.

## Kiến trúc hiện hành (v0.2.0 — Refactor v3 + Hướng A/B/C)

- **Student 2.5D + BiGRU (`model.backbone: backbone_25d`, mặc định):** Encoder 2.5D pretrain từ `timm` (`convnext_small.fb_in22k`) nhận 3 lát kề nhau + Depth Positional Embedding + Early Metadata + **BiGRU dọc trục lát cắt** (`slice_seq_layers: 1`) + Slice Attention Pooling.
- **Kiến trúc lai 2 nhánh (`model.backbone: dual_stream`):** Kết hợp nhánh 2.5D độ phân giải cao (`Backbone25DStudent`) với **3DINO-ViT + LoRA** (`lora_rank: 8`, `lora_last_blocks: 4`, thuần PyTorch không cần `peft`) qua Gated Fusion học được. Vẫn giữ tùy chọn `vit3d` (có `early_metadata`) để tương thích ngược.
- **Đầu ra mức study (`model.study_pooling: attention_mil`):** `StudyAttentionMILHead` với 12 query attention riêng cho 12 bệnh lý trên các series (Sagittal / Coronal / Axial).
- **Nhãn yếu 3 trạng thái CheXpert (`vlm.tri_state_labels: true`):** Xuất `{1, 0, -1}` (`present` / `absent` / `not_mentioned`) kết hợp **Partial-Label U-Ignore** trong `bce_loss`, `asymmetric_loss` (`train.uncertain_weight: 0.0`) và `macro_auc`.
- **Độ phân giải & trục D:** Mặc định `256×256`, `max_slices: 32`, `depth_mode: preserve` (sample/pad lát thật), tắt SAM crop mặc định (`data.use_masks: false`) để tránh lệch miền train/test.
- **Teacher:** `3DINO-ViT` cho đặc trưng ảnh (`1024-d`) và `TextGuidanceEncoder` (`BAAI/bge-m3`, `1024-d`) cho guidance text gọn nhẹ kèm bottleneck `ContrastiveProjector` và `GuidanceBank`.

## Cài đặt

```bash
uv sync --extra dev --extra eval --extra viz   # hoặc: make install
make check                                      # ruff + mypy + pytest + notebook
```

**Người mới tiếp nhận repo:** đọc [`CONTRIBUTING.md`](CONTRIBUTING.md), [`docs/model_review_and_roadmap.md`](docs/model_review_and_roadmap.md) và [`REFACTORING_GUIDE.md`](REFACTORING_GUIDE.md).

## Chạy nhanh (smoke test, không cần GPU)

```bash
python scripts/precompute_weak_labels.py --env local --limit 8
python scripts/train.py --env local --limit 8 --smoke --set train.epochs=1
python scripts/predict.py --env local
```

## Chạy đầy đủ (Colab A100)

```bash
python scripts/precompute_weak_labels.py   --env colab --use-vlm
python scripts/precompute_teacher_feats.py --env colab  # 3DINO-ViT
python scripts/precompute_guidance.py      --env colab  # TextGuidanceEncoder (BAAI/bge-m3)
python scripts/probe.py                    --env colab  # baseline nhanh trên 3DINO
python scripts/similarity.py               --env colab  # đo phân bố cosine guidance/teacher
python scripts/train.py                    --env colab --extra-val-ratio 0.1 --set train.select_metric=val_weak_auc
python scripts/evaluate.py                 --env colab  # AUC trên 58 nhãn gold
python scripts/explain.py                  --env colab  # S3: CAM + báo cáo
python scripts/predict.py                  --env colab  # submission.csv
```

> Chạy kiến trúc lai **Dual-Stream (2.5D High-Res + 3DINO LoRA)**: thêm `--set model.backbone=dual_stream --set data.volume_size=[384,384]`.

## Cấu hình

```
configs/base.yaml        # hyperparameter, kiến trúc model, trọng số loss
configs/env.local.yaml   # đường dẫn local, volume nhỏ, offline (pretrained=false)
configs/env.colab.yaml   # đường dẫn Google Drive, batch lớn, cache_volumes=true
configs/env.test.yaml    # volume tí hon cho unit test (offline)
```

## Kiểm thử và chất lượng

| Cổng | Trạng thái |
|---|---|
| `ruff check` + `ruff format` | sạch (0 lỗi, chuẩn PEP8) |
| `mypy` (`src/knee_mri`, 61 file) | sạch (0 lỗi) |
| `pytest` | 338 test (gồm 14 test khóa refactor v3 + A/B/C) |
| `scripts/check_notebooks.py` | 4/4 notebook hợp lệ |

## Tài liệu

| File | Nội dung |
|---|---|
| [docs/model_review_and_roadmap.md](docs/model_review_and_roadmap.md) | Phân tích toàn bộ điểm nghẽn kiến trúc & lỗi B1–B6 |
| [REFACTORING_GUIDE.md](REFACTORING_GUIDE.md) | Hướng dẫn refactor chi tiết từng bước & tiêu chí nghiệm thu |
| [docs/architecture.md](docs/architecture.md) | Sơ đồ pipeline & mô tả kiến trúc v0.2.0 |
| [docs/root_cause_analysis.md](docs/root_cause_analysis.md) | Hồ sơ chẩn đoán nguyên nhân AUC ≈ 0.5 ở bản pilot |
| [docs/data_notes.md](docs/data_notes.md) | Quy mô dataset, phân bố nhãn & report đa ngôn ngữ |
| [docs/normalization.md](docs/normalization.md) | Chuẩn hóa cường độ `volume_percentile_pm1` |
| [docs/bug_ledger.md](docs/bug_ledger.md) | Tra cứu các mã lỗi `P0-x`…`P3-x` |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Quy ước code, các bất biến cần giữ và cách viết test |

## Bất biến cần giữ

1. `build_volume()` luôn trả `cfg.data.target_shape`, float32 — không ngoại lệ.
2. `Dataset.__getitem__` không đọc CSV, không nạp model, không gọi mạng.
3. Không có `from knee_mri.config import <HẰNG_SỐ>` ở cấp module.
4. Mọi hàm loss trả `torch.Tensor` có gradient, kể cả nhánh suy biến (như cả batch toàn `-1`).
5. Mọi `nn.Parameter` tạo trong `__init__`, không bao giờ trong `forward`.
6. `torch.load` luôn có `weights_only=True`.
7. Notebook không định nghĩa hàm hay lớp.
8. Ảnh đi qua `to_unit_range()` trước khi vào model bên thứ ba (SAM, VLM).

## Giấy phép

Code: xem [LICENSE](LICENSE).
3DINO-ViT dùng CC BY-NC-ND — chỉ nghiên cứu phi thương mại, và **không sửa** code
trong `vendor/3DINO`.
