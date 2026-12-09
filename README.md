# Mini-GPT — Nhóm 14, đề tài 9

Mô hình ngôn ngữ tiếng Việt tự huấn luyện để viết tiếp văn bản và so sánh bigram, LSTM với GPT decoder-only. Dữ liệu benchmark lấy từ Wikipedia tiếng Việt. GPT có causal self-attention; mô hình học dự đoán token tiếp theo, không dùng trọng số pretrained bên ngoài.

## Chạy demo

Đọc [hướng dẫn cài đặt](START_HERE.md), sau đó mở `RUN_DEMO.cmd`. Ứng dụng làm một việc: viết tiếp đoạn mở đầu bằng `gpt-wiki-v4`, sinh greedy có phạt lặp và cấm lặp 3-gram. Khi có kho tra cứu Wikipedia cục bộ, mô hình đọc đoạn đầu bài của chủ thể trước đoạn mở đầu, và thanh trạng thái ghi tên bài đã dùng. Giao diện có ô nhập đoạn mở đầu, độ dài tối đa, tùy chọn dừng ở cuối câu và cảnh báo khi đoạn mở đầu khác kiểu văn bản mô hình đã học. [Hướng dẫn demo](docs/DEMO.md) có cách viết đoạn mở đầu, lệnh chạy và cách lưu kết quả.

Repository chứa mã nguồn, cấu hình, tokenizer, manifest và các kết quả thực nghiệm nhỏ. Trọng số và corpus đầy đủ được phân phối riêng; chỉ clone mã nguồn chưa đủ để chạy demo có mô hình. Bundle `gpt-wiki-v4` và kho tra cứu của ứng dụng nằm trong [release `assets-gpt-wiki-v4-20261208`](https://github.com/QThai124/Mini-GPT/releases/tag/assets-gpt-wiki-v4-20261208); cách cài ở [hướng dẫn cài đặt](START_HERE.md). Mỗi bundle suy luận cần `bundle.json`, `manifest.json`, `model.pt` và `tokenizer.json` trong `artifacts/models/<tên-mô-hình>/`. Gói thiếu `gpt-wiki-v4` thì ứng dụng và CLI viết tiếp mở `gpt-quality-v3`, rồi `gpt-large-v2`.

## Đọc mã nguồn

| Thư mục | Vai trò | Điểm bắt đầu |
|---|---|---|
| `models/` | Kiến trúc GPT và LSTM | [GPT](models/gpt.py), [LSTM](models/lstm.py), [khởi tạo mô hình](models/factory.py) |
| `data/` | Tokenizer, dataset, chia tập và baseline đếm | [Dataset](data/next_token_dataset.py), [DataLoader](data/next_token_loader.py) |
| `train/` | Vòng huấn luyện, optimizer và checkpoint | [Trainer](train/trainer.py), [checkpoint](train/checkpoint.py) |
| `evaluate/` | Loss, perplexity và sinh token | [Metrics](evaluate/metrics.py), [generation](evaluate/generation.py) |
| `inference/` | Nạp bundle và phục vụ ứng dụng | [Engine](inference/engine.py), [cấu hình demo](inference/defaults.py) |
| `scripts/` | Lệnh demo/train/evaluate; lệnh chuyên biệt trong `training/`, `analysis/`, `packaging/` | [Demo](scripts/demo.py), [train](scripts/train.py), [đánh giá](scripts/evaluate.py) |
| `tests/` | Kiểm thử mô hình, dữ liệu, checkpoint và giao diện | [GPT](tests/test_gpt.py), [huấn luyện](tests/test_training.py), [suy luận](tests/test_inference.py) |

[Bản đồ mã nguồn](docs/CODE_STRUCTURE.md) mô tả luồng chạy chính và các nhóm thí nghiệm mở rộng. [Danh mục kết quả](outputs/README.md) dẫn tới các bảng tổng hợp và hồ sơ nén; `artifacts/` chứa trọng số và kho tra cứu cài riêng; `results/` chứa kết quả người dùng lưu từ demo.

## Nội dung

- [Dữ liệu gần 100 triệu token](docs/data/DIVERSE_VI_100M.md), [gói tải corpus](https://github.com/QThai124/Mini-GPT/releases/download/data-manhnguyen-20261202/mini-gpt-manhnguyen-data-100m.zip) và [lô văn kể đã đọc](datasets/reviewed-narrative-20261202/README.md).
- [Dữ liệu và chia tập theo nhóm](docs/GROUPED_SPLIT.md); [pipeline dữ liệu và bigram](docs/DATA_PIPELINE.md).
- [Huấn luyện, checkpoint và đánh giá](docs/TRAINING_GUIDE.md); [môi trường](docs/ENVIRONMENT.md).
- [Benchmark ba seed](docs/RESULTS_MULTISEED.md), [kết quả seed 42](docs/RESULTS_5090.md), [thử nghiệm dữ liệu mở rộng](docs/RESULTS_V3.md).
- [Khảo sát sampling](docs/SAMPLING_STUDY.md), [kiểm chứng và tái tạo kết quả](docs/COURSE_TECHNICAL.md).
- [Bộ đo viết tiếp bách khoa](docs/RESULTS_WIKI_EVAL.md): câu điền sự thật và prompt mở đầu bài Wikipedia, kết quả dev của v3, GPT-L v2, mô hình 6x512 và các mô hình train trên dữ liệu v4; kết quả bộ test bổ sung của `gpt-wiki-v4`; kết quả của đoạn nguồn Wikipedia trên dev và trên bộ test thứ ba; kết quả tra tên chủ thể gõ tự nhiên.
- [Thông tin mô hình và giới hạn](docs/MODEL_CARD.md).
- [Nguồn báo cáo và cách dựng](report/README.md).
- [Hồ sơ triển khai mô hình và kiểm tra tích hợp](docs/MODEL_IMPLEMENTATION.md).

Benchmark v2 gồm 12 lượt huấn luyện: LSTM và GPT 4/8/12 lớp, mỗi kiến trúc ba seed 42/43/44. NLL được cộng trên toàn bộ target hợp lệ trước khi tính perplexity. Chỉ so perplexity khi tokenizer, dữ liệu và quy tắc chấm giống nhau. Các mẫu sinh còn lặp, lạc chủ đề và sai kiến thức; giảm perplexity chưa chứng minh khả năng viết mạch lạc.

Kho tra cứu đó cũng dùng cho công cụ dòng lệnh `scripts.ask`, trả đoạn Wikipedia nguyên văn ([tra cứu có nguồn](docs/REFERENCE_SEARCH.md)). Các mô hình hỏi đáp tinh chỉnh bằng instruction tuning (`gpt-instruction-v4`, `gpt-instruction-v5`) là thí nghiệm riêng, không có trong ứng dụng; chạy bằng CLI `scripts.answer`, xem [kết quả v5](docs/RESULTS_INSTRUCTION_V5.md) và [kết quả v4](docs/RESULTS_V4.md).

## Kiểm tra

```powershell
python -m unittest discover -s tests -v
python -m scripts.analysis.reproduce_course_tables --output results/tables-new
```

Lệnh thứ hai tính lại bảng từ kết quả đã lưu, không huấn luyện lại. Hướng dẫn kiểm trọng số, validation và mẫu sinh nằm trong [tài liệu kỹ thuật](docs/COURSE_TECHNICAL.md).
