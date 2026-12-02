# Báo cáo Tiến độ & Đánh giá Dự án VSL (Cập nhật 30/11/2026)

## Kết quả triển khai mới nhất (01/12/2026)

### Model được phục vụ mặc định

Backend hiện dùng hybrid gồm ResNet50 RGB và trung bình logits của ba Anatomical ST-GCN seed 42/123/2024. Trọng số xác suất RGB 0.60 / skeleton 0.40 được chọn trên validation theo tiêu chí `0.5 * top-1 + 0.5 * macro-F1`; test không tham gia chọn trọng số.

| Split | Top-1 | Top-3 | Top-5 | Macro-F1 |
|---|---:|---:|---:|---:|
| Validation (n=893) | 46.92% | 62.15% | 67.86% | 42.17% |
| Test (n=920) | 29.46% | 45.43% | 53.59% | 25.40% |

Benchmark tái lập bằng `python evaluate_rgb_stgcn_ensemble.py`; kết quả và SHA-256 của artifacts nằm trong `reports/rgb_stgcn_ensemble_eval.json`. Dữ liệu là 4,775 clip / 420 lớp (train 2,962; val 893; test 920). GPU chạy thử: RTX 3060 12 GB, PyTorch 2.6.0+cu124.

Một request upload test qua API mất 940 ms sau khi model đã nạp; startup service khoảng 1.06 s. Clip mẫu có nhãn “ôm” được dự đoán “găng tay” với confidence 11.56% và trả trạng thái `uncertain`. Đây là một phép đo latency/sanity trên một mẫu, không phải benchmark phân vị latency.

### Đọc đúng kết quả và mức sẵn sàng

- Đây là phân loại **isolated sign trong từ vựng 420 lớp**, chưa phải dịch video liên tục thành câu. Decoder continuous hiện trượt cửa sổ trên classifier isolated; chưa được đánh giá bằng WER trên corpus CSLR có temporal alignment.
- Test split đã được dùng trong nhiều thí nghiệm/so sánh lưu trong repository. Vì vậy 29.46% là kết quả phát triển có kiểm soát theo validation, không phải ước lượng cuối cùng trên một test set độc lập chưa từng xem.
- Webcam dùng batch frame HTTP và đoán lại toàn cửa sổ; hiện chưa có benchmark p50/p95, kiểm thử nhiều camera/người ký hoặc bảo đảm độ trễ thấp ổn định.
- Text-to-video hiện tìm gloss khớp rồi ghép clip có sẵn; chế độ avatar là skeleton visualization từ keypoint có sẵn. Chưa có mô hình dịch tiếng Việt sang ngữ pháp VSL, cũng chưa sinh avatar 3D tự nhiên/chuyển động mới.
- Không nên dùng kết quả hiện tại cho phiên dịch/y tế/pháp lý hoặc tuyên bố sẵn sàng thương mại. Blocker chính: độ chính xác và độ phủ từ vựng thấp; thiếu benchmark CSLR độc lập; signer/domain coverage hạn chế; calibration, consent/data-rights review, upload limits, auth, rate limiting, CORS allowlist, privacy retention, monitoring và tải đồng thời chưa được hoàn thiện.

### Cải tiến trong backend

`backend_app.py` nạp ensemble ba seed khi đủ checkpoint, ghép xác suất RGB/ST-GCN theo trọng số đã chọn, và công bố model đang chạy trong health/API response. Khi checkpoint ensemble thiếu, backend giữ đường fallback Spatial-DG cũ. Integration tests xác nhận upload video, webcam endpoint, text-to-sign và default recognizer.

## 1. Tổng hợp dữ liệu đã gộp (`VSL_Dataset/combined/`)
Script [merge_vsl_datasets.py](file:///home/embiekhochiu/manh_code/VSL/merge_vsl_datasets.py) đã quét và gộp các bộ dataset video hiện có (kiểm tra tồn tại file `.mp4` và chuẩn hóa nhãn):
- **VieSign-10K**: 3,718 video hợp lệ (giữ nguyên split theo signer).
- **SignConnect**: 4,362 video hợp lệ.
- **QIPEDC / TUDIEN (top100)**: 719 video hợp lệ.
- **Tổng sau lọc ($\ge 6$ mẫu/class)**: **4,775 video** thuộc **420 classes**:
  - `train_manifest.csv`: 2,962 video (420 classes)
  - `val_manifest.csv`: 893 video (386 classes)
  - `test_manifest.csv`: 920 video (419 classes)

## 2. Kết quả thực nghiệm trên RTX 3060

| Mô hình | Dataset | Số classes | Val Top-1 | Test Top-1 | Test Top-3 | Test Top-5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet50 + BiGRU + Attention** (15 ep) | Combined | 420 | 2.9% | 2.17% | 4.24% | 5.54% |
| **ResNet50 + BiGRU + Attention** (80 ep, `lr=1e-3`) | Combined | 420 | **24.6%** | **13.15%** | **18.15%** | **20.65%** |
| ViT (`vit_base_patch16_224`, kết quả cũ) | Subset cũ | 100 | 100.0% | 98.0% | 99.0% | 99.0% |
| Siamese / CosFace (kết quả cũ) | Subset cũ | 100 | — | 68.0–69.0% | 72.0–73.0% | 73.0–74.0% |

Checkpoint mới nhất đã lưu tại: `checkpoints_combined_resnet50/sign_model_best.pt`.

## 3. Phân tích hạn chế & Đề xuất cải thiện
1. **Overfitting khi đóng băng backbone (`Train Acc 82.8%` vs `Test Acc 13.15%`)**:
   - Feature trích xuất từ ResNet50 ImageNet bị đóng băng không đủ phân biệt các cử chỉ tay tinh vi trên 420 classes, đặc biệt khi `VieSign-10K` chia tập theo signer (unseen signers).
   - **Giải pháp**: Fine-tune (unfreeze) Layer-4 của ResNet50 hoặc chuyển sang `vit_base_patch16_224` / kết hợp thêm dữ liệu skeleton (`TriViS-MediaPipe`, `Multi-VSL-front-skeleton`).
2. **Mất cân bằng dữ liệu & số mẫu/class thấp**:
   - Trung bình chỉ ~7 mẫu/class trên tập 420 classes; cần tăng cường augmentation theo thời gian (temporal jitter, horizontal flip có kiểm soát) hoặc dùng metric learning (CosFace/ArcFace) trên tập gộp mới.
3. **Git & Reproducibility**:
   - Đã xóa file zip >100 MB; cần đảm bảo `checkpoints*/` nằm trong `.gitignore` trước khi `git push` lên GitHub.
