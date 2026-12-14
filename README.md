# Mini-GPT — Nhóm 14, đề tài 9

Mô hình ngôn ngữ tiếng Việt huấn luyện từ đầu trên Wikipedia tiếng Việt, so sánh bigram, LSTM và GPT decoder-only. Mô hình học dự đoán token tiếp theo; không dùng trọng số pretrained bên ngoài.

- **Đầu vào:** một đoạn mở đầu tiếng Việt, ví dụ "Sao Thổ là hành tinh".
- **Đầu ra:** phần viết tiếp do mô hình sinh, giải mã greedy có phạt lặp, dừng ở cuối câu hoặc ở độ dài tối đa.

## Kiến trúc hệ thống

1. **Dữ liệu** (`data/`): Wikipedia tiếng Việt `20231101.vi`, làm sạch, chia train/val/test theo nhóm bài để bài gần trùng không nằm ở hai phía ([GROUPED_SPLIT.md](docs/GROUPED_SPLIT.md)). Bộ dữ liệu của bảng chính là `v4-wiki-r3`: 87.018 bài, khoảng 147,7 triệu target.
2. **Tokenizer** (`data/vi_tokenizer.py`): BPE 8.192 token, dùng chung cho mọi mô hình của bảng chính.
3. **Mô hình** (`models/`): bigram (`data/ngram_baseline.py`), LSTM 2 lớp (`models/lstm.py`), GPT có causal self-attention (`models/gpt.py`) với 4, 8 hoặc 12 lớp.
4. **Huấn luyện** (`train/`, `scripts/train.py`): AdamW, warmup rồi cosine, bf16, chạy deterministic, checkpoint có thể resume.
5. **Đánh giá** (`evaluate/`, `scripts/analysis/heldout_nll.py`): perplexity tính từ tổng NLL trên toàn tập; bộ đo viết tiếp bách khoa (`configs/wiki-eval-*`).
6. **Ứng dụng** (`inference/`, `scripts/demo_gui.py`, `scripts/demo.py`): viết tiếp bằng `gpt-wiki-v5`. Khi có kho tra cứu Wikipedia cục bộ (`wiki-reference-v8`), ứng dụng tìm bài của chủ thể và đặt đoạn đầu bài trước prompt; mô hình đã được tinh chỉnh để viết tiếp theo đoạn đó. Không tìm thấy bài thì mô hình tự viết.

## Cấu trúc repository

| Thư mục | Nội dung | Điểm bắt đầu |
| --- | --- | --- |
| `data/` | Tải, làm sạch, chia tập, tokenizer, Dataset/DataLoader, bigram | [Dataset](data/next_token_dataset.py), [DataLoader](data/next_token_loader.py), [pipeline dữ liệu](docs/DATA_PIPELINE.md) |
| `models/` | Kiến trúc GPT và LSTM | [GPT](models/gpt.py), [LSTM](models/lstm.py), [khởi tạo mô hình](models/factory.py) |
| `train/` | Vòng huấn luyện, optimizer và checkpoint | [Trainer](train/trainer.py), [checkpoint](train/checkpoint.py) |
| `evaluate/` | Loss, perplexity và sinh token | [Metrics](evaluate/metrics.py), [generation](evaluate/generation.py) |
| `inference/` | Nạp bundle, tra cứu Wikipedia và phục vụ ứng dụng | [Engine](inference/engine.py), [cấu hình demo](inference/defaults.py), [đoạn nguồn](inference/grounding.py) |
| `scripts/` | Lệnh demo, train, evaluate, xuất bundle; lệnh chuyên biệt trong `training/`, `analysis/`, `packaging/` | [Demo](scripts/demo.py), [train](scripts/train.py), [đánh giá](scripts/evaluate.py) |
| `experiments/` | Mã dựng `gpt-wiki-v5` và kho `wiki-reference-v8` | [README](experiments/README.md) |
| `configs/` | Cấu hình mô hình và run; các bộ đánh giá đã khóa hash | |
| `outputs/` | Manifest, tokenizer và kết quả đo đã lưu (không có trọng số) | [Danh mục kết quả](outputs/README.md) |
| `datasets/` | Lô dữ liệu nhỏ đã đọc tay | |
| `docs/` | Tài liệu kỹ thuật và kết quả | [Bản đồ mã nguồn](docs/CODE_STRUCTURE.md) |
| `report/`, `slides/` | Nguồn LaTeX của báo cáo và slide Beamer | [Cách dựng báo cáo](report/README.md) |
| `tests/` | Kiểm thử mô hình, dữ liệu, checkpoint và giao diện | [GPT](tests/test_gpt.py), [huấn luyện](tests/test_training.py), [suy luận](tests/test_inference.py) |

`artifacts/` chứa trọng số và kho tra cứu cài riêng; `results/` chứa kết quả lưu từ demo.

## Cài đặt

Cần Python 3.12 hoặc 3.13 (có Tcl/Tk nếu dùng giao diện). Trên Windows, từ thư mục gốc:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_cpu.ps1
```

Hoặc cài tay trong môi trường mới:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

`requirements-cpu.txt` cài PyTorch CPU cùng `requirements.txt`. Huấn luyện trên GPU cần bản PyTorch CUDA ([ENVIRONMENT.md](docs/ENVIRONMENT.md)). `requirements-data.txt` chỉ cần khi dựng lại dữ liệu; `requirements-report.txt` chỉ cần khi vẽ lại hình. Chi tiết cài đặt ở [START_HERE.md](START_HERE.md).

## Mô hình, kho tra cứu và dữ liệu

Trọng số và kho tra cứu không nằm trong Git vì vượt giới hạn kích thước tệp. [Release `assets-gpt-wiki-v5-20261214`](https://github.com/QThai124/Mini-GPT/releases/tag/assets-gpt-wiki-v5-20261214) chứa bundle `gpt-wiki-v5` và kho `wiki-reference-v8` (`Mini-GPT-gpt-wiki-v5-assets-20261214.zip`, SHA-256 `442c85e3a3fc8c6689e9e8ef5e690f23e8618dc9e5ef3fa3b7de86b0956fc5e8`). [Release `assets-gpt-wiki-v4-20261208`](https://github.com/QThai124/Mini-GPT/releases/tag/assets-gpt-wiki-v4-20261208) chứa mô hình trước, `gpt-wiki-v4`, và kho trước. Giải nén ở thư mục gốc để có `artifacts/models/<tên-mô-hình>/` (gồm `bundle.json`, `manifest.json`, `model.pt`, `tokenizer.json`) và `artifacts/knowledge/<tên-kho>/`. Thiếu `gpt-wiki-v5` thì ứng dụng mở `gpt-wiki-v4`, rồi `gpt-quality-v3`, rồi `gpt-large-v2`. Mỗi bundle được kiểm SHA-256 khi nạp.

Dữ liệu train đầy đủ không phân phối kèm repo. Lệnh sau tải bốn shard Wikipedia tiếng Việt (`wikimedia/wikipedia`, cấu hình `20231101.vi`, revision cố định, khoảng 730 MB) vào `runs/wiki-shards-v3` và kiểm SHA-256 từng tệp:

```powershell
.\.venv\Scripts\python.exe -m scripts.fetch_expanded_wiki
```

Từ các shard này, các module trong `data/` dựng lại tập train, val và test; manifest ghi hash từng phần ([TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)). [Gói corpus gần 100 triệu token](https://github.com/QThai124/Mini-GPT/releases/download/data-manhnguyen-20261202/mini-gpt-manhnguyen-data-100m.zip) là dữ liệu của thí nghiệm v2 ([DIVERSE_VI_100M.md](docs/data/DIVERSE_VI_100M.md), [pipeline dữ liệu và bigram](docs/DATA_PIPELINE.md)).

## Chạy demo

```powershell
.\.venv\Scripts\python.exe -m scripts.doctor --require-models --require-gui
.\.venv\Scripts\python.exe -m scripts.demo_gui
.\.venv\Scripts\python.exe -m scripts.demo --prompt "Sao Thổ là hành tinh" --output results/wiki-v5.json
```

Trên Windows có thể mở `RUN_DEMO.cmd`. Lệnh thứ ba là bản dòng lệnh, ghi prompt, token, cấu hình và hash mô hình vào tệp kết quả. Các tùy chọn khác (lấy mẫu, không dùng kho, xem xác suất token kế tiếp) ở [DEMO.md](docs/DEMO.md). Công cụ `scripts.ask` trả đoạn Wikipedia nguyên văn để đối chiếu ([REFERENCE_SEARCH.md](docs/REFERENCE_SEARCH.md)).

## Tái lập kết quả

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m scripts.analysis.reproduce_course_tables --output results/tables-new
.\.venv\Scripts\python.exe -m scripts.analysis.benchmark_v4 tables --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tables
```

Hai lệnh sau tính lại bảng từ kết quả đã lưu, không huấn luyện lại: bảng benchmark v2 và bảng chính của báo cáo (benchmark v4: LSTM, GPT-S/M/L, mỗi kiến trúc ba seed, cùng 116.124 update). Lệnh cuối vẽ cả hình nên cần `requirements-report.txt`; thêm `--no-plots` nếu chỉ cần bảng. Lệnh huấn luyện và chấm lại từng run, khóa trước khi mở test, ở [TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md); cách kiểm trọng số và mẫu sinh ở [COURSE_TECHNICAL.md](docs/COURSE_TECHNICAL.md).

## Kết quả và tài liệu

- [Thông tin mô hình và giới hạn](docs/MODEL_CARD.md): cách train `gpt-wiki-v5` và kết quả ba bộ test kín của nó.
- [Bộ đo viết tiếp bách khoa](docs/RESULTS_WIKI_EVAL.md): câu điền sự thật, prompt mở đầu bài Wikipedia, kết quả dev và các bộ test.
- [Benchmark v2 ba seed](docs/RESULTS_MULTISEED.md), [kết quả seed 42](docs/RESULTS_5090.md), [thử nghiệm dữ liệu mở rộng](docs/RESULTS_V3.md), [khảo sát sampling](docs/SAMPLING_STUDY.md).
- Thí nghiệm hỏi đáp bằng instruction tuning (`gpt-instruction-v4`, `gpt-instruction-v5`), không có trong ứng dụng: [kết quả v5](docs/RESULTS_INSTRUCTION_V5.md), [kết quả v4](docs/RESULTS_INSTRUCTION_V4.md).
- Dữ liệu: [chia tập theo nhóm](docs/GROUPED_SPLIT.md), [pipeline dữ liệu và bigram](docs/DATA_PIPELINE.md), [dữ liệu gần 100 triệu token](docs/data/DIVERSE_VI_100M.md), [lô văn kể đã đọc](datasets/reviewed-narrative-20261202/README.md).
- [Huấn luyện, checkpoint và đánh giá](docs/TRAINING_GUIDE.md), [môi trường](docs/ENVIRONMENT.md), [kiểm chứng và tái tạo kết quả](docs/COURSE_TECHNICAL.md).
- [Hồ sơ triển khai mô hình và kiểm tra tích hợp](docs/MODEL_IMPLEMENTATION.md).
- [Nguồn báo cáo và cách dựng](report/README.md).

## Giới hạn

Perplexity chỉ so được khi tokenizer, dữ liệu và quy tắc chấm giống nhau. Văn bản sinh vẫn có thể lặp, lạc chủ đề hoặc sai kiến thức; giảm perplexity chưa chứng minh khả năng viết mạch lạc. Khi không có đoạn Wikipedia, `gpt-wiki-v5` không viết đúng hơn `gpt-wiki-v4`: trong 60 câu đọc tay, cả hai đều không đúng câu nào; mô hình còn lệch về khuôn bài địa danh hành chính nhiều hơn ngưỡng đặt trước. Ước tính khoảng một phần tư ký tự train là văn dịch máy kém. Chi tiết ở [MODEL_CARD.md](docs/MODEL_CARD.md) và mục Limitations của báo cáo.
