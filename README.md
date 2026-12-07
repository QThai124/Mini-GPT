# Mini-GPT — Nhóm 14, đề tài 9

Mô hình ngôn ngữ tiếng Việt tự huấn luyện để viết tiếp văn bản và so sánh bigram, LSTM với GPT decoder-only. Dữ liệu benchmark lấy từ Wikipedia tiếng Việt. GPT có causal self-attention; mô hình học dự đoán token tiếp theo, không dùng trọng số pretrained bên ngoài.

## Chạy demo

Đọc [hướng dẫn cài đặt](START_HERE.md), sau đó mở `RUN_COURSE_DEMO.cmd`. Giao diện cho nhập đoạn mở đầu, chọn LSTM/GPT, temperature, seed và cách lấy mẫu, xem xác suất token tiếp theo và cảnh báo khi đoạn mở đầu khác kiểu văn bản mô hình đã học. [Hướng dẫn demo](docs/DEMO.md) có cách viết đoạn mở đầu, lệnh chạy và cách lưu kết quả.

Repository chứa mã nguồn, cấu hình, tokenizer, manifest và các kết quả thực nghiệm nhỏ. Trọng số và corpus đầy đủ được phân phối riêng; chỉ clone mã nguồn chưa đủ để chạy demo có mô hình. Mỗi bundle suy luận cần `bundle.json`, `manifest.json`, `model.pt` và `tokenizer.json` trong `artifacts/models/<tên-mô-hình>/`. Khi có bundle tùy chọn `gpt-wiki-v4`, CLI viết tiếp và ứng dụng đầy đủ dùng nó thay cho `gpt-quality-v3`; chế độ môn học không đổi.

## Nội dung

- [Dữ liệu gần 100 triệu token](docs/data/DIVERSE_VI_100M.md), [gói tải corpus](https://github.com/QThai124/Mini-GPT/releases/download/data-manhnguyen-20261202/mini-gpt-manhnguyen-data-100m.zip) và [lô văn kể đã đọc](datasets/reviewed-narrative-20261202/README.md).
- [Dữ liệu và chia tập theo nhóm](docs/GROUPED_SPLIT.md); [pipeline dữ liệu và bigram](README-manhnguyen.md).
- [Huấn luyện, checkpoint và đánh giá](docs/TRAINING_GUIDE.md); [môi trường](docs/ENVIRONMENT.md).
- [Benchmark ba seed](docs/RESULTS_MULTISEED.md), [kết quả seed 42](docs/RESULTS_5090.md), [thử nghiệm dữ liệu mở rộng](docs/RESULTS_V3.md).
- [Khảo sát sampling](docs/SAMPLING_STUDY.md), [kiểm chứng và tái tạo kết quả](docs/COURSE_TECHNICAL.md).
- [Bộ đo viết tiếp bách khoa](docs/RESULTS_WIKI_EVAL.md): câu điền sự thật và prompt mở đầu bài Wikipedia, kết quả dev của v3, GPT-L v2, mô hình 6x512 và các mô hình train trên dữ liệu v4; kết quả bộ test bổ sung của `gpt-wiki-v4`.
- [Thông tin mô hình và giới hạn](docs/MODEL_CARD.md).
- [Nguồn báo cáo và cách dựng](report/README.md).

Benchmark v2 gồm 12 lượt huấn luyện: LSTM và GPT 4/8/12 lớp, mỗi kiến trúc ba seed 42/43/44. NLL được cộng trên toàn bộ target hợp lệ trước khi tính perplexity. Chỉ so perplexity khi tokenizer, dữ liệu và quy tắc chấm giống nhau. Các mẫu sinh còn lặp, lạc chủ đề và sai kiến thức; giảm perplexity chưa chứng minh khả năng viết mạch lạc.

Ứng dụng chung `RUN_DEMO.cmd` có thêm mô hình hỏi đáp (instruction tuning) và tra cứu Wikipedia độc lập. Đây là phần mở rộng. Mô hình hỏi đáp mặc định là `gpt-instruction-v5`, tinh chỉnh từ `gpt-wiki-v4`; xem [kết quả v5](docs/RESULTS_INSTRUCTION_V5.md), [kết quả v4](docs/RESULTS_V4.md) và [tra cứu có nguồn](docs/REFERENCE_SEARCH.md). Chúng không thay thế đầu ra mô hình trong demo viết tiếp.

## Kiểm tra

```powershell
python -m unittest discover -s tests -v
python -m scripts.reproduce_course_tables --output results/tables-new
```

Lệnh thứ hai tính lại bảng từ kết quả đã lưu, không huấn luyện lại. Hướng dẫn kiểm trọng số, validation và mẫu sinh nằm trong [tài liệu kỹ thuật](docs/COURSE_TECHNICAL.md).
