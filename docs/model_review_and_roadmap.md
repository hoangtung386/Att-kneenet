# Đánh giá Model & Lộ trình Cải thiện — Att-kneenet

Tài liệu này tổng hợp toàn bộ **điểm nghẽn kiến trúc**, **lỗi/bất nhất tinh vi trong mã nguồn hiện tại** (sau đợt refactor lần hai), và **thứ tự cải thiện thực tế theo tỉ lệ lợi ích / chi phí**, kèm danh sách chính xác các file cần sửa cho từng hạng mục.

## 1. Các điểm nghẽn cốt lõi về Kiến trúc Model

### 1.1 Student ViT-3D 35M tham số huấn luyện từ đầu (from scratch)

* **Vị trí:** `src/knee_mri/models/student/vit3d.py` (`ViT3DStudent`, dòng 47–82), `configs/base.yaml` (dòng 16–22).

* **Vấn đề:** Student gồm 6 tầng Transformer (`dim=768`, 8 heads, MLP `2048`), khởi tạo ngẫu nhiên (`trunc_normal_`). ViT thuần không có inductive bias cục bộ nên rất đói dữ liệu; tập huấn luyện hiện có ≤ 4.349 study kèm nhãn yếu có \~1/3 dương giả là quá nhỏ để học biểu diễn giải phẫu 3D từ con số 0.

* **Nghịch lý:** Pipeline đã có sẵn **3DINO-ViT** (ViT-Large 3D pretrain trên \~100k scan y tế) làm teacher, nhưng chỉ trích 1 vector 1024 chiều để làm mục tiêu cosine KD cho một ViT chưa pretrain, thay vì tận dụng trực tiếp backbone có pretrain.

### 1.2 Độ phân giải đầu vào quá thấp cho bệnh lý khớp gối

* **Vị trí:** `configs/base.yaml` (dòng 6–8, 17), `src/knee_mri/data/volume.py` (dòng 58–63).

* **Vấn đề:** `volume_size: [128, 128]`, `max_slices: 64`, `patch_size: [8, 16, 16]` nén toàn bộ khớp gối xuống lưới **8 × 8 × 8 = 512 patch**.

  * In-plane giảm từ 512–960 px xuống 128 px (pixel hiệu dụng \~1.2–2.3 mm) làm mất các tổn thương mảnh 1–3 mm như rách sụn chêm (meniscus tear), đứt ACL bán phần, khuyết sụn độ 1–2.

  * Trục D của MRI gối thực tế chỉ có \~24–34 lát; nội suy lên 64 lát chỉ tốn VRAM/FLOPs mà không tạo thêm thông tin giải phẫu.

### 1.3 Gộp đa series bằng Mean Pooling phẳng

* **Vị trí:** `src/knee_mri/training/trainer.py` (dòng 264–265), `src/knee_mri/data/collate.py` (`pool_per_study`), `src/knee_mri/models/heads.py` (`ClassifierHead`).

* **Vấn đề:** Mỗi study lấy tối đa 4 series thuộc nhiều mặt phẳng (Sagittal, Coronal, Axial) và chuỗi xung khác nhau, dự đoán độc lập rồi lấy trung bình đều.

  * Về mặt lâm sàng, ACL/Meniscus nhìn rõ nhất ở Sagittal/Coronal, còn Patellofemoral OA/Effusion rõ ở Axial/Fluid-sensitive. Chia đều trọng số 1/4 khiến các series không thấy bệnh lý pha loãng tín hiệu của series thấy rõ bệnh lý.

### 1.4 Metadata series đưa vào quá muộn

* **Vị trí:** `src/knee_mri/models/heads.py` (`MetadataEncoder`, `ClassifierHead`, dòng 28–71).

* **Vấn đề:** Vector metadata 5 chiều (`plane` one-hot + `fluid_sensitive` + `fat_suppression`) chỉ được concat tại `ClassifierHead` **sau khi** ViT đã mã hóa xong ảnh. Toàn bộ 6 tầng của `ViT3DStudent` phải dùng chung `patch_embed` và `pos_embed` cho cả 3 mặt phẳng mà không biết trục `D` đang là trục giải phẫu nào (`x`, `y`, hay `z`).

### 1.5 Nhánh "Text-Guided KD" đang tắt mặc định và thiết kế chưa tối ưu

* **Vị trí:** `configs/base.yaml` (dòng 44, 52–58), `src/knee_mri/models/teachers/gemma_guidance.py` (dòng 100–132), `src/knee_mri/models/heads.py` (`ContrastiveProjector`, dòng 95–108).

* **Vấn đề:**

  1. `train.loss.contrast: 0.0` → ở cấu hình mặc định, toàn bộ nhánh guidance text và `GuidanceBank` không tham gia huấn luyện; model chỉ còn là KD ảnh từ 3DINO + BCE trên nhãn yếu.

  2. `GemmaGuidanceEncoder.encode()` mean-pool hidden state cuối của một **decoder-only LLM** (`gemma-3-12b-it`), bao gồm cả \~45 token `_TEXT_ONLY_PROMPT` cố định giống hệt nhau giữa mọi study. Decoder LLM thường bị co cụm cosine (anisotropy / massive activations), kém hiệu quả hơn nhiều so với một text encoder đa ngôn ngữ chuyên dụng (ví dụ BGE-M3 hoặc E5-multilingual).

  3. `text_contrast` dùng `Linear(3840, 3840) → GELU → Linear(3840, 512)` chiếm **\~16.7M tham số** (gần bằng một nửa student) chỉ cho 1 projector, rất dễ overfit trên \~4.300 study.

## 2. Lỗi & Bất nhất tinh vi tìm thấy trực tiếp trong code hiện tại

| \# | Vấn đề | File & Dòng | Tác động thực tế | 
| ----- | ----- | ----- | ----- | 
| **B1** | **Lệch công thức gộp xác suất giữa Train/Val và Inference** | `src/knee_mri/training/trainer.py:265, 301` vs `src/knee_mri/inference/predictor.py:94` | Train & Val tính `sigmoid(mean(logits))`, nhưng `Predictor.predict_study` lại tính `mean(sigmoid(logits))`. Vì `sigmoid` phi tuyến, xác suất submit bị lệch so với lúc validate. | 
| **B2** | **Rủi ro Train/Test Domain Shift từ SAM Mask & lệch cách crop giữa Teacher và Student** | `src/knee_mri/data/dataset.py:158`, `src/knee_mri/inference/predictor.py:76`, `src/knee_mri/pipeline/features.py:49-54`, `src/knee_mri/data/volume.py:58-62` | Nếu train có mask SAM nhưng lúc submit Kaggle không chạy SAM cho tập test (`mask=None`), model bị lệch miền (train nhìn crop \~50%, test nhìn full FOV). Đồng thời `precompute_teacher_features` resize về `128×128` trước rồi mới crop trong `teacher.extract()`, còn student crop trên DICOM thô rồi mới resize → ảnh teacher bị mờ hơn student. | 
| **B3** | **Lệch giữa `pooling: mean` và `attention_rollout` (CAM)** | `configs/base.yaml:28`, `src/knee_mri/models/student/vit3d.py:124`, `src/knee_mri/explain/cam.py:57` | Mặc định `pooling: mean` bỏ qua `tokens[:, 0]` (CLS token không nhận gradient trực tiếp từ loss), nhưng `attention_rollout()` vẫn chỉ trích dòng `rollout[:, 0, 1:]` của CLS token → CAM ở S3 gần như vô nghĩa ở cấu hình mặc định. | 
| **B4** | **Lãng phí I/O đọc DICOM trong `precompute_guidance`** | `src/knee_mri/pipeline/features.py:89-99` | Dù `vlm.guidance_use_images: false`, code vẫn tìm series đại diện và gọi `build_volume(series_dir, cfg.data)` (đọc toàn bộ file `.dcm` + nội suy 3D) cho mọi study rồi không dùng đến `volume`. | 
| **B5** | **`pos_embed` bị áp `weight_decay`** | `src/knee_mri/training/trainer.py:148` | Bộ lọc `no_decay` loại `ndim <= 1`, `.bias`, `cls_token`, nhưng quên loại `pos_embed` (`shape = (1, 513, 768)`, `ndim == 3`), khiến positional embedding bị kéo về 0 bởi `weight_decay=0.05`. | 
| **B6** | **Validation trên 58 study gold vừa nhỏ vừa lệch phân bố** | `src/knee_mri/data/splits.py:54-108`, `src/knee_mri/training/trainer.py:400-420` | 58 study gold nặng bệnh hơn rõ rệt so với tập train (vd: Synovitis 47% vs 10%, Fracture 31% vs 8%). Dùng chính 58 study này để chọn `student_best.pt` mỗi epoch dễ overfit vào nhiễu mẫu nhỏ (±0.08–0.12 AUC). | 

## 3. Thứ tự cải thiện thực tế nhất (theo tỉ lệ Lợi ích / Chi phí)

### Giai đoạn 1 — Sửa nhanh lỗi kỹ thuật & đo baseline (vài giờ, rủi ro thấp)

1. **Chạy `knee-probe` trên đặc trưng 3DINO đã cache** *(chưa cần sửa code)*

   * Mục tiêu: xác nhận trần AUC của đặc trưng 3DINO + nhãn yếu trên 58 gold trước khi đổ giờ GPU huấn luyện student.

   * Chạy: `python scripts/probe.py --env colab` và `python scripts/similarity.py --env colab`.

2. **Đồng bộ công thức gộp xác suất giữa Val và Inference (Sửa B1)**

   * **File cần sửa:**

     * `src/knee_mri/inference/predictor.py` (dòng 94): đổi `torch.sigmoid(logits.float()).mean(dim=0)` thành `torch.sigmoid(logits.float().mean(dim=0))` để khớp hoàn toàn với `trainer.py`.

     * `tests/test_inference.py`: cập nhật/bổ sung test kiểm tra tính nhất quán giữa `evaluate()` và `Predictor.predict_study()`.

3. **Loại trừ `pos_embed` khỏi `weight_decay` (Sửa B5)**

   * **File cần sửa:**

     * `src/knee_mri/training/trainer.py` (dòng 148): đổi điều kiện thành `if parameter.ndim <= 1 or name.endswith(".bias") or "cls_token" in name or "pos_embed" in name:`.

     * `tests/test_trainer.py`: thêm assert xác nhận `student.pos_embed` nằm trong nhóm `weight_decay == 0.0`.

4. **Bỏ đọc DICOM thừa khi `guidance_use_images: false` (Sửa B4)**

   * **File cần sửa:**

     * `src/knee_mri/pipeline/features.py` (dòng 89–99): khi `not cfg.vlm.guidance_use_images`, truyền `volume=None` vào `encoder.encode(None, report)` và bỏ qua bước `representative_series` + `build_volume`.

     * `src/knee_mri/models/teachers/gemma_guidance.py` (dòng 90, 101): cho phép `volume: np.ndarray | None = None` khi `not self.use_images`.

     * `tests/test_pipeline.py` / `tests/test_model_wrappers.py`: thêm test xác nhận nhánh text-only không gọi `build_volume`.

5. **Loại bỏ nguy cơ lệch miền từ SAM mask (Sửa B2)**

   * **Khuyến nghị:** Tắt hẳn bước SAM S1 cho cả train và test (tiết kiệm \~85 giờ A100 và tránh lệch miền lúc submit), hoặc nếu giữ crop thì phải thống nhất gọi `build_volume(..., mask=mask)` cho cả teacher và student **và** chạy cùng một cơ chế crop trên tập test.

   * **File cần sửa:**

     * `src/knee_mri/config/schema.py` & `configs/base.yaml`: thêm cờ tường minh `data.use_masks: false`.

     * `src/knee_mri/data/dataset.py` (dòng 158), `src/knee_mri/inference/predictor.py` (dòng 76), `src/knee_mri/pipeline/features.py` (dòng 49–54): chỉ nạp mask khi `cfg.data.use_masks` là `True`; khi bật, truyền `mask` thẳng vào `build_volume` thay vì crop lại sau khi đã resize `128×128`.

6. **Sửa CAM cho `pooling: mean` (Sửa B3)**

   * **File cần sửa:**

     * `src/knee_mri/explain/cam.py` (dòng 29–58): hỗ trợ thêm tùy chọn `pooling="mean"` (lấy trung bình cột attention của các patch `rollout[:, 1:, 1:].mean(dim=1)` thay vì chỉ dòng CLS `rollout[:, 0, 1:]`), hoặc cảnh báo rõ khi dùng CLS rollout trên model `pooling: mean`.

     * `src/knee_mri/pipeline/explain_step.py` & `tests/test_explain.py`: truyền `cfg.model.pooling` và thêm unit test cho cả hai chế độ.

### Giai đoạn 2 — Nâng cấp Độ phân giải & Gộp đa series (tác động AUC lớn)

7. **Nâng độ phân giải in-plane và giảm nội suy lát thừa (Sửa 1.2)**

   * **Hướng sửa:** Chuyển sang `volume_size: [256, 256]`, `max_slices: 32` (hoặc pad lát thật thay vì nội suy 24 lát lên 64 lát), bật `data.cache_volumes: true` (float16 trên disk local Colab) để tránh nghẽn I/O đọc lại DICOM mỗi epoch.

   * **File cần sửa:**

     * `configs/base.yaml`, `configs/env.colab.yaml`: cập nhật `volume_size`, `max_slices`, `patch_size`, `cache_volumes: true`.

     * `src/knee_mri/data/normalize.py` & `src/knee_mri/data/volume.py`: cân nhắc tùy chọn pad/sample lát thật thay vì nội suy nhân bản trục D.

8. **Thay Mean Pooling phẳng bằng Class-wise Attention MIL + đưa Metadata vào sớm hơn (Sửa 1.3 & 1.4)**

   * **Hướng sửa:**

     * Ở mức study, gom `(K_series, D)` cùng `metadata` qua một lớp **Attention MIL theo từng nhãn (12 query vector)** để từng bệnh lý tự học trọng số chú ý vào đúng mặt phẳng/chuỗi xung phù hợp (ví dụ ACL ưu tiên Sagittal, PF OA ưu tiên Axial).

     * Đưa `metadata` vào sớm hơn (FiLM scale/shift hoặc thêm 1 plane token vào chuỗi token đầu vào của backbone).

   * **File cần sửa:**

     * `src/knee_mri/models/heads.py`: thêm `StudyAttentionMILHead` (nhận chuỗi đặc trưng series + metadata + `counts` để trả ra `(B, 12)` logits).

     * `src/knee_mri/models/student/vit3d.py`: tùy chọn nhận `metadata` làm điều kiện đầu vào (plane/sequence token).

     * `src/knee_mri/training/trainer.py` & `src/knee_mri/inference/predictor.py`: gọi study-level head thống nhất ở cả train, val và inference.

### Giai đoạn 3 — Đổi Backbone có Pretrain & Tinh gọn Text-Guided KD (quyết định trần AUC)

 9. **Thay ViT-3D train từ đầu bằng Backbone có Pretrain (Sửa 1.1)**

    * **Lựa chọn thực tế nhất:**

      * *Phương án A (mạnh và dễ triển khai trên Colab/Kaggle):* **2.5D Pretrained Backbone** (`timm`: `convnext_small` / `eva02_base` / `swin_small` nhận 3 lát kề nhau làm 3 kênh RGB) + Transformer/BiGRU hoặc Attention Pooling dọc trục lát cắt. Tận dụng trọn vẹn độ phân giải `256×256`–`384×384` và pretrain ImageNet.

      * *Phương án B (giữ nguyên 3D):* Fine-tune **3DINO-ViT** bằng LoRA hoặc mở khóa 2–4 block cuối thay vì distill sang một ViT train từ đầu.

    * **File cần sửa:**

      * `src/knee_mri/models/student/` (thêm module mới như `backbone_25d.py` hoặc `dino_lora.py` cùng interface `(volume) -> (feature, attn)`).

      * `src/knee_mri/config/schema.py` & `configs/base.yaml`: thêm `model.backbone` để chọn kiến trúc bằng YAML.

      * `src/knee_mri/training/trainer.py` & `src/knee_mri/inference/predictor.py`: factory dựng student theo `cfg.model.backbone`.

10. **Cải thiện chiến lược Validation (Sửa B6)**

    * **Hướng sửa:** Dùng K-fold hoặc tập holdout trên weak label (ví dụ `extra_val_ratio: 0.1`, \~430 study) để chọn checkpoint / early stopping, và giữ 58 study gold **chỉ để báo cáo cuối cùng** (tránh chọn nhầm checkpoint do nhiễu mẫu nhỏ).

    * **File cần sửa:**

      * `src/knee_mri/data/splits.py`: tách rõ `val_weak` (chọn checkpoint) và `test_gold` (đánh giá cuối).

      * `src/knee_mri/training/trainer.py`: ghi log đồng thời `val_weak_auc` và `val_gold_auc`, cho phép cấu hình metric chọn checkpoint qua YAML.

11. **Tinh gọn nhánh Text-Guided KD nếu muốn bật lại InfoNCE (Sửa 1.5)**

    * **Hướng sửa:**

      * Thay `gemma-3-12b-it` (decoder LLM) bằng text encoder đa ngôn ngữ chuyên dụng (`BAAI/bge-m3` hoặc `intfloat/multilingual-e5-large`, 1024 chiều) cho phần guidance — nhanh hơn, nhẹ VRAM hơn và không gian cosine sạch hơn.

      * Thu nhỏ `ContrastiveProjector` từ `3840 → 3840 → 512` (16.7M tham số) xuống bottleneck `in_dim → 512 → 512` (< 1M tham số).

    * **File cần sửa:**

      * `src/knee_mri/models/teachers/gemma_guidance.py` (hoặc thêm `text_encoder.py`): hỗ trợ `AutoModel` encoder-only với mean pooling trên đúng token của report.

      * `src/knee_mri/models/heads.py` (dòng 98–104): thêm tham số `hidden` nhỏ hơn (ví dụ `min(in_dim, 512)`) cho `ContrastiveProjector`.

      * `configs/base.yaml`: cập nhật `model.guidance_dim` và bật `train.loss.contrast` sau khi xác nhận `knee-similarity` cho phân bố cosine tốt.