# Mini-GPT — Nhóm 14, đề tài 9

Mô hình ngôn ngữ tiếng Việt tự huấn luyện để viết tiếp văn bản và so sánh bigram, LSTM với GPT decoder-only. Dữ liệu benchmark lấy từ Wikipedia tiếng Việt. GPT có causal self-attention; mô hình học dự đoán token tiếp theo, không dùng trọng số pretrained bên ngoài.

## Chạy demo

Đọc [hướng dẫn cài đặt](START_HERE.md), sau đó mở `RUN_DEMO.cmd`. Ứng dụng làm một việc bằng một mô hình: viết tiếp đoạn mở đầu bằng `gpt-wiki-v5`. Khi có kho tra cứu Wikipedia cục bộ, ứng dụng tìm bài của chủ thể và đặt đoạn đầu bài, hoặc một câu của bài, trước đoạn mở đầu. Mô hình đã được tinh chỉnh để viết tiếp theo đoạn đó, và thanh trạng thái ghi tên bài cùng phần đã dùng. Không có đoạn văn thì mô hình tự viết. Giao diện có ô nhập đoạn mở đầu, độ dài tối đa, tùy chọn dừng ở cuối câu và cảnh báo khi đoạn mở đầu khác kiểu văn bản mô hình đã học. [Hướng dẫn demo](docs/DEMO.md) có cách viết đoạn mở đầu, lệnh chạy và cách lưu kết quả.

Repository chứa mã nguồn, cấu hình, tokenizer, manifest và các kết quả thực nghiệm nhỏ. Trọng số và corpus đầy đủ được phân phối riêng; chỉ clone mã nguồn chưa đủ để chạy demo có mô hình. Bundle `gpt-wiki-v5` và kho tra cứu `wiki-reference-v8` nằm trong gói sản phẩm. [Release `assets-gpt-wiki-v4-20261208`](https://github.com/QThai124/Mini-GPT/releases/tag/assets-gpt-wiki-v4-20261208) chứa mô hình trước, `gpt-wiki-v4`, và kho trước; với hai thứ đó ứng dụng vẫn chạy, nhưng thiếu mô hình bám đoạn văn và các bảng tên của kho mới. Cách cài ở [hướng dẫn cài đặt](START_HERE.md). Mỗi bundle suy luận cần `bundle.json`, `manifest.json`, `model.pt` và `tokenizer.json` trong `artifacts/models/<tên-mô-hình>/`. Gói thiếu `gpt-wiki-v5` thì ứng dụng và CLI viết tiếp mở `gpt-wiki-v4`, rồi `gpt-quality-v3`, rồi `gpt-large-v2`.

## Nội dung

- [Dữ liệu gần 100 triệu token](docs/data/DIVERSE_VI_100M.md), [gói tải corpus](https://github.com/QThai124/Mini-GPT/releases/download/data-manhnguyen-20261202/mini-gpt-manhnguyen-data-100m.zip) và [lô văn kể đã đọc](datasets/reviewed-narrative-20261202/README.md).
- [Dữ liệu và chia tập theo nhóm](docs/GROUPED_SPLIT.md); [pipeline dữ liệu và bigram](README-manhnguyen.md).
- [Huấn luyện, checkpoint và đánh giá](docs/TRAINING_GUIDE.md); [môi trường](docs/ENVIRONMENT.md).
- [Benchmark ba seed](docs/RESULTS_MULTISEED.md), [kết quả seed 42](docs/RESULTS_5090.md), [thử nghiệm dữ liệu mở rộng](docs/RESULTS_V3.md).
- [Khảo sát sampling](docs/SAMPLING_STUDY.md), [kiểm chứng và tái tạo kết quả](docs/COURSE_TECHNICAL.md).
- [Bộ đo viết tiếp bách khoa](docs/RESULTS_WIKI_EVAL.md): câu điền sự thật và prompt mở đầu bài Wikipedia, kết quả dev của v3, GPT-L v2, mô hình 6x512 và các mô hình train trên dữ liệu v4; kết quả bộ test bổ sung của `gpt-wiki-v4`; kết quả của đoạn nguồn Wikipedia trên dev và trên bộ test thứ ba; kết quả tra tên chủ thể gõ tự nhiên.
- [Thông tin mô hình và giới hạn](docs/MODEL_CARD.md), gồm cách train `gpt-wiki-v5` và kết quả ba bộ test kín của nó.
- [Nguồn báo cáo và cách dựng](report/README.md).

Benchmark v2 gồm 12 lượt huấn luyện: LSTM và GPT 4/8/12 lớp, mỗi kiến trúc ba seed 42/43/44. NLL được cộng trên toàn bộ target hợp lệ trước khi tính perplexity. Chỉ so perplexity khi tokenizer, dữ liệu và quy tắc chấm giống nhau. Các mẫu sinh còn lặp, lạc chủ đề và sai kiến thức; giảm perplexity chưa chứng minh khả năng viết mạch lạc.

Kho tra cứu đó cũng dùng cho công cụ dòng lệnh `scripts.ask`, trả đoạn Wikipedia nguyên văn ([tra cứu có nguồn](docs/REFERENCE_SEARCH.md)). Các mô hình hỏi đáp tinh chỉnh bằng instruction tuning (`gpt-instruction-v4`, `gpt-instruction-v5`) là thí nghiệm riêng, không có trong ứng dụng; chạy bằng CLI `scripts.answer`, xem [kết quả v5](docs/RESULTS_INSTRUCTION_V5.md) và [kết quả v4](docs/RESULTS_V4.md).

## Kiểm tra

```powershell
python -m unittest discover -s tests -v
python -m scripts.reproduce_course_tables --output results/tables-new
```

Lệnh thứ hai tính lại bảng từ kết quả đã lưu, không huấn luyện lại. Hướng dẫn kiểm trọng số, validation và mẫu sinh nằm trong [tài liệu kỹ thuật](docs/COURSE_TECHNICAL.md).
