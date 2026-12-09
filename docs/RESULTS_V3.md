# Kết quả cải thiện v3 trên RTX 5090

Trên cùng test v3 và context 128, PPL của GPT-L giảm từ **141.475328** xuống **34.603490**, tương ứng **75.54%**. Model cuối dùng context 256 và đạt test PPL 31.565290 ở context này. Đây là khả năng dự đoán token; không phải tỷ lệ trả lời đúng.

![Tiến bộ validation và phép so cùng test](../output/figures/quality-v3.png)

## Thiết kế và dữ liệu

V3 quét đủ 1.288.680 dòng của bốn shard Wikipedia 20231101.vi tại revision `859a94672c6c0a0cfd1c19c5506d02e0e4604cda`. Loại mọi ID v2 và đoạn chuẩn hóa dài ≥160 ký tự chung với v2. Nhóm theo đoạn trùng và khuôn mở đầu trước chia. Audit không phát hiện đoạn dài chung giữa train/val/test; chưa bảo đảm loại mọi trùng lặp ngữ nghĩa.

| Split | Bài | Target gồm EOS |
|---|---:|---:|
| Train | 22.043 | 34.640.415 |
| Validation | 458 | 644.994 |
| Test | 489 | 749.144 |

Giữ tokenizer v2 8.192 token. GPT-L 12 lớp, 6 head, d_model 384, dropout 0,1. Khởi tạo weights từ GPT-L v2 seed 42 best, tạo optimizer/RNG/lịch LR mới. Context 256 có 27.684.096 tham số, giữ nguyên 128 vị trí đầu. Không gọi đây là một phép train từ đầu độc lập.

Hai context 128/256 đều học 2 epoch với LR 1,5e-4, batch 32/16, tích lũy 2. Chọn context bằng validation rồi khởi tạo từ best thêm các pha 2 epoch với LR 7,5e-5/5e-5/3e-5/2e-5/1,5e-5/1e-5/5e-6. Mỗi pha có seed riêng bằng 2025 + số pha và optimizer mới. Trước test đã tăng trần từ 8 lên 16 epoch vì validation còn cải thiện rõ. Dừng khi cải thiện validation PPL dưới 1%, hoặc chạm trần. Mọi quyết định và hash lưu trong design-lock.

## Tất cả ứng viên

| Context | Pha | Updates | Best step | Val NLL | Val PPL | Giây trainer | Peak VRAM GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 8800 | 8800 | 3.857416 | 47.342849 | 446.606 | 1.856 |
| 256 | 1 | 9132 | 9132 | 3.829089 | 46.020575 | 464.762 | 2.100 |
| 256 | 2 | 9132 | 9000 | 3.665297 | 39.067723 | 464.490 | 2.100 |
| 256 | 3 | 9132 | 9132 | 3.585077 | 36.056117 | 463.201 | 2.100 |
| 256 | 4 | 9132 | 9000 | 3.543920 | 34.602284 | 464.312 | 2.100 |
| 256 | 5 | 9132 | 9000 | 3.519862 | 33.779771 | 463.505 | 2.100 |
| 256 | 6 | 9132 | 9000 | 3.502618 | 33.202255 | 467.600 | 2.100 |
| 256 | 7 | 9132 | 9132 | 3.491763 | 32.843802 | 464.520 | 2.100 |
| 256 | 8 | 9132 | 9000 | 3.486880 | 32.683815 | 465.787 | 2.100 |

Mỗi hàng học đủ 69.280.830 target. Tổng ngân sách tất cả ứng viên: **623,527,470 target**. Lineage weights cuối chứa **549,281,135 target v3**, cộng **19,066,706 target v2** từ checkpoint khởi tạo. Do lấy best thay vì last, lineage có thể ít hơn số target đã chi.

Chọn pha **8**, context **256**, minimum validation NLL trong toàn bộ ứng viên. Lý do dừng: `validation_improvement_below_one_percent`. Khóa lúc `2026-11-16T02:03:19.250791+00:00` trước khi mở test v3. Checkpoint SHA256: `3177687853d97db233d530d1871fc30474a69a47000ec8f6e224cffd27139449`.

Thời gian trainer gồm validation nội bộ, không phải benchmark inference hay tổng thời gian chuẩn bị/tải dữ liệu. Peak VRAM là allocator PyTorch, không phải toàn bộ bộ nhớ GPU trong nvidia-smi. Chỉ một nhánh tiếp tục huấn luyện v3; chưa lặp lại nhiều seed cho toàn bộ quá trình v3.

## Test sau khi khóa lựa chọn

| Model | Context chấm | NLL | PPL | Target |
|---|---:|---:|---:|---:|
| GPT-L v2 seed 42 | 128 | 4.952125 | 141.475328 | 749.144 |
| GPT-L v3 | 128 | 3.543955 | 34.603490 | 749.144 |
| GPT-L v3 | 256 | 3.452058 | 31.565290 | 749.144 |

Hai hàng context 128 có cùng provenance đánh giá, bao gồm manifest/tokenizer/split/window. Context 256 thay cửa sổ, nên báo riêng. Không so trực tiếp các số trên với PPL 85,635 của benchmark v2 khác tập test. Phép chấm transfer giữ provenance huấn luyện gốc và ghi provenance đánh giá riêng.

## Mẫu sinh cố định

Thiết kế khóa trước final: 6 prompt × 3 seed × 2 chế độ × 2 model = 72 mẫu, tối đa 64 token mới. Toàn bộ tại `outputs/quality-v3/samples/all.md` và `all.json`. Greedy lặp kết quả khi đổi seed; không xem các bản lặp là quan sát độc lập.

| Model | Chế độ | Mẫu | Tỷ lệ trigram lặp trung bình | Ký tự U+FFFD |
|---|---|---:|---:|---:|
| gpt-large-v2 | greedy | 18 | 35.22% | 0 |
| gpt-large-v2 | demo | 18 | 0.00% | 0 |
| gpt-quality-v3 | greedy | 18 | 44.89% | 0 |
| gpt-quality-v3 | demo | 18 | 0.00% | 0 |

Chế độ demo dùng T 0,8, top-k 40, top-p 0,9, repetition penalty 1,15, cấm lặp trigram và UTF-8 hợp lệ. Các ràng buộc giảm lặp/mã lỗi không làm đầu ra đúng sự thật và không đổi PPL benchmark. CPU latency mỗi mẫu lưu trong JSON, không thay benchmark huấn luyện 5090. Nhận xét nội dung sau khi đọc đủ mẫu ở `outputs/quality-v3/samples/REVIEW.md`.

## Sản phẩm và bằng chứng kiểm tra

Ứng dụng bản v3 có tab viết tiếp và tab tra cứu nguyên văn; bản hiện tại chỉ giữ viết tiếp, tra cứu chạy bằng CLI `scripts.ask`. Kho tham khảo 226.145 bài / 596.919 đoạn, loại 947 ID val/test v3, không dùng cho training hoặc LM test. Bộ 230 query truy hồi đạt 100/100 tiêu đề có dấu top 1, 99/100 không dấu top 1, 100/100 không dấu top 3. 20 chủ đề đạt 19 ban đầu, 20 sau sửa alias; kết quả sau là regression đã xem câu hỏi. 222/222 đoạn/URL khớp corpus. Xem `REFERENCE_SEARCH.md` để biết phạm vi và giới hạn.

Audit đầy đủ: `outputs/quality-v3/run-audit.json`. Checkpoint/log lớn ở `runs/quality-v3*`, bản ghi trong `outputs/quality-v3/evidence.tar.gz`; điểm validation tham chiếu còn được giữ riêng trong `outputs/quality-v3/evidence/`. `bundle-validation.json` kiểm logits checkpoint/gói xuất, context, seed và cancel. [Biên bản nghiệm thu gói v3](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/quality-v3/release-acceptance.json) được giữ trong snapshot lịch sử.

Môi trường: RTX 5090, driver 595.76, WSL Ubuntu 24, Python 3.12.3, torch 2.10.0+cu128, CUDA 12.8, NumPy 2.5.4, tokenizers 0.23.3. Train BF16, eval FP32, 2 CPU thread, deterministic, TF32 tắt, cuDNN bật. Pilot chạy liên tục 20 bước so với dừng 8 rồi resume đến 20 khớp model, optimizer, train metrics và validation.

Nguồn train SHA256 `c3715b77896072a6548ec0260bb8b2ae2006b8d2972634fefb0734e26ad1210b` được giữ nguyên trong khi huấn luyện. Mã demo tiếp tục cải thiện riêng. Dữ liệu và model gốc A/B giữ nguyên. Bản 1.0.0 và báo cáo/slide v2 giữ nguyên.
