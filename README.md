# Mini-GPT — Nhóm 14, đề tài 9

Mô hình ngôn ngữ tiếng Việt huấn luyện từ đầu trên Wikipedia tiếng Việt, so sánh bigram, LSTM và GPT decoder-only. Mô hình học dự đoán token tiếp theo; không dùng trọng số pretrained bên ngoài.

- **Đầu vào:** một đoạn mở đầu tiếng Việt, ví dụ "Sao Thổ là hành tinh".
- **Đầu ra:** phần viết tiếp do mô hình sinh, giải mã greedy có phạt lặp, dừng ở cuối câu hoặc ở độ dài tối đa.

## Mô hình của ứng dụng: `gpt-wiki-v5`

- GPT decoder-only 12 khối, 6 head, `d_model` 384, ngữ cảnh 256 token, 27.684.096 tham số, tokenizer BPE 8.192 token. Học từ khởi tạo ngẫu nhiên.
- Hai bước huấn luyện: train trên 87.018 bài train của bộ dữ liệu `v4-wiki-r3` (24 epoch), rồi tinh chỉnh 4.000 bước để viết tiếp theo đoạn Wikipedia đặt trước đoạn mở đầu.
- PPL test trên split của benchmark: 15,10 ± 0,04 (ba seed). GPT-L cùng kiến trúc trong benchmark đạt 16,85 ± 0,04 nhưng chỉ học một phần tư số token, nên hai số không cùng ngân sách huấn luyện.
- Đi kèm kho tra cứu `wiki-reference-v8` (Wikipedia tiếng Việt ngày 01/11/2023, 227.086 bài, 599.707 đoạn). Ứng dụng tìm bài của chủ thể và đặt đoạn đầu bài trước đoạn mở đầu; không tìm thấy bài thì mô hình tự viết.
- Trên bộ test kín gồm bài chưa dùng khi huấn luyện, mô hình cùng kho tra cứu và cách giải mã của ứng dụng viết khớp câu định nghĩa ở 328/339 đoạn mở đầu có câu chuẩn (315 câu chép nguyên văn, 13 câu rút gọn câu chuẩn). Chi tiết ở [MODEL_CARD.md](docs/MODEL_CARD.md#gpt-wiki-v5--mô-hình-viết-tiếp-của-ứng-dụng).

## Kiến trúc hệ thống

1. **Dữ liệu** (`data/`): Wikipedia tiếng Việt `20231101.vi`, làm sạch, chia train/val/test theo nhóm bài để bài gần trùng không nằm ở hai phía ([GROUPED_SPLIT.md](docs/GROUPED_SPLIT.md)). Bộ dữ liệu `v4-wiki-r3`: 87.018 bài train, khoảng 147,7 triệu target.
2. **Tokenizer** (`data/vi_tokenizer.py`): BPE 8.192 token, dùng chung cho mọi mô hình.
3. **Mô hình** (`models/`): bigram (`data/ngram_baseline.py`), LSTM 2 lớp (`models/lstm.py`), GPT có causal self-attention (`models/gpt.py`) với 4, 8 hoặc 12 khối.
4. **Huấn luyện** (`train/`, `scripts/train.py`): AdamW, warmup rồi cosine, bf16, chạy deterministic, checkpoint có thể resume.
5. **Đánh giá** (`evaluate/`, `scripts/analysis/heldout_nll.py`): perplexity tính từ tổng NLL trên toàn tập.
6. **Ứng dụng** (`inference/`, `scripts/demo_gui.py`, `scripts/demo.py`): viết tiếp bằng `gpt-wiki-v5` với kho `wiki-reference-v8`.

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
| `datasets/` | Truyện Kiều cho thí nghiệm lục bát | |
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

Trọng số và kho tra cứu không nằm trong Git vì vượt giới hạn kích thước tệp. [Release `assets-gpt-wiki-v5-20261214`](https://github.com/QThai124/Mini-GPT/releases/tag/assets-gpt-wiki-v5-20261214) chứa bundle `gpt-wiki-v5` và kho `wiki-reference-v8` trong tệp `Mini-GPT-gpt-wiki-v5-assets-20261214.zip` (527 MB). Tải tệp này từ trang release vào thư mục gốc repository, rồi kiểm SHA-256, giải nén và kiểm cài đặt:

```powershell
(Get-FileHash .\Mini-GPT-gpt-wiki-v5-assets-20261214.zip -Algorithm SHA256).Hash -eq "442c85e3a3fc8c6689e9e8ef5e690f23e8618dc9e5ef3fa3b7de86b0956fc5e8"
Expand-Archive .\Mini-GPT-gpt-wiki-v5-assets-20261214.zip -DestinationPath .
.\.venv\Scripts\python.exe -m scripts.doctor --require-models --require-knowledge
```

Lệnh đầu phải in `True`; nếu in `False`, tải lại tệp. Giải nén tạo `artifacts/models/gpt-wiki-v5/` (gồm `bundle.json`, `manifest.json`, `model.pt`, `tokenizer.json`) và `artifacts/knowledge/wiki-reference-v8/`. Lệnh cuối kiểm SHA-256 của bundle và kho tra cứu; bundle cũng được kiểm khi nạp.

Dữ liệu train đầy đủ không phân phối kèm repo. Lệnh sau tải bốn shard Wikipedia tiếng Việt (`wikimedia/wikipedia`, cấu hình `20231101.vi`, revision cố định, khoảng 730 MB) vào `runs/wiki-shards-v3` và kiểm SHA-256 từng tệp:

```powershell
.\.venv\Scripts\python.exe -m scripts.fetch_expanded_wiki
```

Từ các shard này, các module trong `data/` dựng lại tập train, val và test; manifest ghi hash từng phần ([TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)).

## Chạy demo

```powershell
.\.venv\Scripts\python.exe -m scripts.doctor --require-models --require-knowledge --require-gui
.\.venv\Scripts\python.exe -m scripts.demo_gui
.\.venv\Scripts\python.exe -m scripts.demo --prompt "Sao Thổ là hành tinh" --output results/wiki-v5.json
```

Trên Windows có thể mở `RUN_DEMO.cmd`. Lệnh thứ ba là bản dòng lệnh, ghi prompt, token, cấu hình và hash mô hình vào tệp kết quả. Các tùy chọn khác (lấy mẫu, không dùng kho, xem xác suất token kế tiếp) ở [DEMO.md](docs/DEMO.md). Công cụ `scripts.ask` trả đoạn Wikipedia nguyên văn để đối chiếu ([REFERENCE_SEARCH.md](docs/REFERENCE_SEARCH.md)).

## Huấn luyện và đánh giá

Huấn luyện cần GPU CUDA và bộ dữ liệu `v4-wiki-r3` dựng từ các shard ở trên (manifest `outputs/v4-wiki-r3/manifest-256.json`; các bước dựng ở [TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)). Bảng chính gồm 12 run, cấu hình trong `configs/benchmark-v4/runs/`. Ví dụ huấn luyện GPT-M seed 3101, chấm validation, rồi dựng bigram:

```powershell
.\.venv\Scripts\python.exe -m scripts.train --config configs/benchmark-v4/runs/gpt-m-s3101.json --run-dir runs/benchmark-v4/runs/gpt-m-s3101
.\.venv\Scripts\python.exe -m scripts.analysis.heldout_nll --checkpoint runs/benchmark-v4/runs/gpt-m-s3101/last.pt --checkpoint-sha256 <SHA-256 của last.pt> --manifest outputs/v4-wiki-r3/manifest-256.json --manifest-sha256 f9d0d04e77963e007bb7b18b83e58b8a02b5fbc5fbd19b40b3d7f999e2c9fc31 --splits val val_new --device cuda --output runs/benchmark-v4/eval/gpt-m-s3101-val.json
.\.venv\Scripts\python.exe -m scripts.training.bigram_v4 fit --out runs/benchmark-v4/bigram
```

Thêm `--resume runs/benchmark-v4/runs/gpt-m-s3101/last.pt` để chạy tiếp một run từ checkpoint. Test chỉ được chấm (`--splits test test_new`) sau khi `scripts.analysis.benchmark_v4_lock` ghi hash của mọi checkpoint; trình tự đầy đủ ở [TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md). Mã và cấu hình hai bước tạo `gpt-wiki-v5` ở [experiments/README.md](experiments/README.md).

## Tái lập kết quả

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m scripts.analysis.benchmark_v4 tables --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tables
```

Lệnh thứ hai tính lại bảng chính của báo cáo từ kết quả đã lưu, không huấn luyện lại: bigram, cùng LSTM và GPT-S/M/L, mỗi mô hình ba seed và 116.124 bước cập nhật. Lệnh này vẽ cả hình nên cần `requirements-report.txt`; thêm `--no-plots` nếu chỉ cần bảng. Số PPL của `gpt-wiki-v5` trong báo cáo lấy từ `outputs/gpt-wiki-v5-heldout/summary.json` ([report/README.md](report/README.md)).

Log huấn luyện của 12 run (NLL train, NLL validation, learning rate và số target, 122 điểm mỗi run: sau mỗi 1.000 bước và ở cuối mỗi epoch) có sẵn dạng TensorBoard trong `outputs/benchmark-v4-tensorboard`, xuất từ hồ sơ đã lưu bằng `scripts.analysis.benchmark_v4 tensorboard`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-report.txt
.\.venv\Scripts\python.exe -m tensorboard.main --logdir outputs/benchmark-v4-tensorboard --host 127.0.0.1 --port 6006
```

## Tài liệu

- [Thông tin mô hình và giới hạn](docs/MODEL_CARD.md#gpt-wiki-v5--mô-hình-viết-tiếp-của-ứng-dụng): cách train `gpt-wiki-v5` và kết quả các bộ test kín.
- [Demo và cách sinh của ứng dụng](docs/DEMO.md), [tra cứu Wikipedia](docs/REFERENCE_SEARCH.md).
- Dữ liệu: [chia tập theo nhóm](docs/GROUPED_SPLIT.md), [pipeline dữ liệu và bigram](docs/DATA_PIPELINE.md).
- [Huấn luyện, checkpoint và đánh giá](docs/TRAINING_GUIDE.md), [kiểm chứng và log TensorBoard](docs/COURSE_TECHNICAL.md), [môi trường](docs/ENVIRONMENT.md), [bản đồ mã nguồn](docs/CODE_STRUCTURE.md).
- Phần mở rộng instruction tuning cho hỏi đáp (`gpt-instruction-v5`, chỉ chạy qua dòng lệnh `scripts.answer`, không có trong ứng dụng): [kết quả](docs/RESULTS_INSTRUCTION_V5.md). Bundle `gpt-instruction-v5` không có trong release, nên bản clone chỉ có mã và kết quả đã lưu của phần này.
- [Nguồn báo cáo và cách dựng](report/README.md).

## Giới hạn

Perplexity chỉ so được khi tokenizer, dữ liệu và quy tắc chấm giống nhau. Văn bản sinh vẫn có thể lặp, lạc chủ đề hoặc sai kiến thức; giảm perplexity chưa chứng minh khả năng viết mạch lạc. Phần viết đúng của ứng dụng chủ yếu là chép lại đoạn Wikipedia, không phải kiến thức trong trọng số: khi không có đoạn nguồn, trong 60 câu đọc tay `gpt-wiki-v5` không viết đúng câu nào, và mô hình lệch về khuôn bài địa danh hành chính nhiều hơn ngưỡng đặt trước. Theo mẫu phân tầng 200 bài, các bài dịch máy lỗi ước tính chiếm 28,1% số ký tự văn xuôi của tập bài ứng viên v4; tỷ lệ của tập train cuối chưa được đo riêng. Chi tiết ở [MODEL_CARD.md](docs/MODEL_CARD.md#gpt-wiki-v5--mô-hình-viết-tiếp-của-ứng-dụng) và mục Limitations của báo cáo.
