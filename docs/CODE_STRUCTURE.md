# Cấu trúc mã nguồn Mini-GPT

Các lệnh dưới đây chạy từ thư mục gốc repository. Cài môi trường và bundle theo [START_HERE](../START_HERE.md) trước khi dùng demo.

## Luồng chạy demo

1. [RUN_DEMO.cmd](../RUN_DEMO.cmd) mở [scripts/demo_gui.py](../scripts/demo_gui.py). Bản dòng lệnh là [scripts/demo.py](../scripts/demo.py).
2. [inference/defaults.py](../inference/defaults.py) chọn bundle và cấu hình sinh. [inference/engine.py](../inference/engine.py) kiểm checksum, nạp tokenizer và trọng số.
3. [inference/grounding.py](../inference/grounding.py) lấy đoạn đầu bài Wikipedia khi có kho tra cứu. [inference/retrieval.py](../inference/retrieval.py) tra tên bài, kể cả tên đổi hướng và bài ngắn khi kho có `names.sqlite`; [inference/passage_choice.py](../inference/passage_choice.py) đặt một câu của bài thay cho đoạn đầu khi prompt hỏi điều đoạn đầu không có. Nếu không có kho, mô hình viết tiếp trực tiếp từ prompt.
4. [evaluate/generation.py](../evaluate/generation.py) chạy sinh tự hồi quy. [evaluate/gpt_cache.py](../evaluate/gpt_cache.py) cung cấp KV cache cho GPT.

```powershell
python -m scripts.demo --prompt "Magnus Carlsen là"
python -m scripts.demo --prompt "Magnus Carlsen là" --no-reference
```

## Luồng huấn luyện và đánh giá

| Bước | Mã nguồn | Trách nhiệm |
|---|---|---|
| Đọc dữ liệu | [data/next_token_dataset.py](../data/next_token_dataset.py) | Kiểm manifest, mã hóa từng bài, dịch target một token |
| Ghép batch | [data/next_token_loader.py](../data/next_token_loader.py) | Đệm input và target theo batch contract |
| Tạo mô hình | [models/factory.py](../models/factory.py) | Dùng cấu hình để tạo GPT hoặc LSTM |
| Forward | [models/gpt.py](../models/gpt.py), [models/lstm.py](../models/lstm.py) | Nhận token `[B,T]`, trả logits `[B,T,V]` |
| Huấn luyện | [scripts/train.py](../scripts/train.py), [train/trainer.py](../train/trainer.py) | Đọc cấu hình, tính loss, cập nhật optimizer, chọn checkpoint bằng validation |
| Lưu và nạp | [train/checkpoint.py](../train/checkpoint.py) | Lưu trọng số, optimizer và RNG; kiểm nguồn dữ liệu khi nạp để đánh giá |
| Đánh giá | [scripts/evaluate.py](../scripts/evaluate.py), [evaluate/metrics.py](../evaluate/metrics.py) | Cộng NLL trên target hợp lệ rồi tính perplexity |
| Xuất bundle | [scripts/export_model.py](../scripts/export_model.py) | Tạo bundle suy luận có checksum, không chứa optimizer |

`models.factory.create_model(config)` nhận cấu hình dạng mapping; `models.factory.build_model(path)` đọc cấu hình JSON. Import `create_model` từ `train.common` vẫn được hỗ trợ. GPT và LSTM chỉ trả logits, không tự tính loss.

Cấu hình benchmark v4 của báo cáo (LSTM, GPT-S/M/L, mỗi mạng ba seed) nằm trong `configs/benchmark-v4/`. Cấu hình benchmark v2 nằm trong `configs/experiments/`: `lstm_v2.json`, `gpt_small_v2.json`, `gpt_medium_v2.json`, `gpt_large_v2.json`. Cấu hình `smoke_*` dùng để kiểm tra luồng, không dùng làm kết quả benchmark. Xem [hướng dẫn huấn luyện](TRAINING_GUIDE.md) để chuẩn bị dữ liệu và chạy lại.

## Các nhóm thí nghiệm mở rộng

`scripts/` chứa các lệnh chạy sản phẩm. Các lệnh chuyên biệt được chia theo nhiệm vụ:

| Thư mục | Nội dung |
|---|---|
| `scripts/training/` | Huấn luyện tiếp, instruction tuning và lục bát |
| `scripts/analysis/` | Bộ đo, khảo sát decoding, chẩn đoán và tái tạo bảng |
| `scripts/packaging/` | Đóng gói sản phẩm, báo cáo và xác minh gói |

Chạy module từ gốc dự án, ví dụ `python -m scripts.analysis.benchmark_v4 tables --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tables-new`. Các lệnh demo, train và evaluate chính vẫn nằm trực tiếp trong `scripts/`.

Mã Python được định dạng bằng black 25.11.0 theo cấu hình trong `pyproject.toml`; chạy `python -m black .` từ gốc dự án. Thư mục `experiments/` được giữ nguyên vì bundle của ứng dụng ghi hash từng tệp mã trong đó; `outputs/` và `datasets/` chứa hồ sơ đã lưu nên cũng không được định dạng lại.

| Nhóm | Module tiêu biểu | Tài liệu |
|---|---|---|
| Dữ liệu và bigram | `data.prepare_grouped_dataset`, `data.run_ngram_baseline` | [Pipeline dữ liệu](DATA_PIPELINE.md), [chia tập v2](GROUPED_SPLIT.md) |
| Benchmark v4 của báo cáo | `scripts.training.bigram_v4`, `scripts.analysis.benchmark_v4_lock`, `scripts.analysis.benchmark_v4`, `scripts.analysis.verify_bundles` | [Hướng dẫn huấn luyện](TRAINING_GUIDE.md), [kiểm chứng kết quả](COURSE_TECHNICAL.md) |
| Khảo sát decoding | `scripts.analysis.course_decoding_study`, `scripts.analysis.verify_course_decoding` | [Kiểm chứng kết quả](COURSE_TECHNICAL.md) |
| Mô hình ứng dụng `gpt-wiki-v5` và kho `wiki-reference-v8` | `experiments/`, `scripts.build_name_store`, `scripts.prepare_redirects`, `scripts.prepare_short_articles` | [Mã dựng](../experiments/README.md), [model card](MODEL_CARD.md) |
| Viết tiếp bách khoa | `scripts.analysis.wiki_eval`, `scripts.build_reference_index` | [Bộ đo bách khoa](RESULTS_WIKI_EVAL.md) |
| Instruction tuning | `scripts.training.train_instruction`, `scripts.answer` | [Kết quả instruction v5](RESULTS_INSTRUCTION_V5.md) |
| Dữ liệu mở rộng | `scripts.training.train_quality`, `data.prepare_expanded_dataset` | [Kết quả v3](RESULTS_V3.md) |
| Thơ lục bát | `scripts.training.run_w2_gpt` (Bảng 5 của báo cáo), `scripts.training.train_luc_bat` (lần chạy W2 đầu), `scripts.analysis.luc_bat_generate` | [Thiết kế W2](w2/W2_DESIGN.md) |

`docs/w2/W2_DESIGN.md` và `evaluate/luc_bat.py` giữ nguyên byte vì `scripts.training.train_luc_bat` kiểm SHA-256 của hai tệp này trước khi chạy. Commit `5b55295` ghi trong thiết kế không có trong lịch sử chung; nội dung `evaluate/luc_bat.py` đã khóa (SHA-256 `23f058d766b5b60ece732ca8303cb2e89b9385aa0dc54c4442612d67435211d1`) có ở commit `4a95aec`.

Mã và hồ sơ các thử nghiệm dữ liệu tổng hợp `quality-v5*`, cùng các công cụ chạy thử lịch sử, có trong [snapshot 34c2c94](https://github.com/QThai124/Mini-GPT/tree/34c2c94ea8fe52b55d11345db13fee5780738500). Các thử nghiệm này khác với bundle hỏi đáp `gpt-instruction-v5`; mã huấn luyện, suy luận và kết quả kiểm định của bundle hỏi đáp vẫn nằm trong repository hiện hành. Khi tái lập một thí nghiệm lịch sử, dùng snapshot tương ứng với khóa nguồn của thí nghiệm.

Công cụ và hồ sơ đợt 29/11 của benchmark v2 (dựng lại bảng, chấm lại năm bundle, phân tích đường học, khảo sát decoding 432 mẫu và khảo sát sampling), hồ sơ ràng buộc chi tiết theo đoạn nguồn (`outputs/passage-detail-dev`), thí nghiệm đối chứng văn kể trên hai pool tin tức (runner `train/paired_continuation.py`, hai loader, hai script phân tích, `datasets/paired-news-20261202`, `docs/RESULTS_PAIRED_NEWS.md`) và hai công cụ kiểm bàn giao `scripts/analysis/check_model_handoff.py`, `scripts/analysis/diagnose_continuation.py` có trong [snapshot e4bc10f](https://github.com/QThai124/Mini-GPT/tree/e4bc10fd783fabbeb267d73be8d41c37f428466f).

Mã không thuộc đường dựng mô hình hay số liệu của báo cáo đã được bỏ khỏi repository và vẫn có trong [snapshot 90daa1b](https://github.com/QThai124/Mini-GPT/tree/90daa1be56f429d1fe7be9f5e39b5f03c620d9d6). Phần này gồm chuỗi dữ liệu và huấn luyện viết tiếp tin tức của mô hình 6×512, mã dựng và kiểm hai pool VnExpress, kho nền gần 100 triệu token, lô văn kể Global African Storybook, công cụ của đợt quality-v5, tokenizer thử ngày đầu, sweep LSTM của lượt lục bát W2, script sinh từ checkpoint huấn luyện cùng các chẩn đoán decoding và attention không dùng tới.

## Tệp dữ liệu và kết quả

| Thư mục | Nội dung |
|---|---|
| `configs/` | Cấu hình mô hình, thí nghiệm và bộ câu hỏi đánh giá |
| `datasets/` | Dữ liệu có chọn lọc, nguồn và hướng dẫn khôi phục |
| `experiments/` | Mã dựng mô hình ứng dụng và kho tra cứu hiện hành, giữ nguyên byte vì bundle ghi hash của mã |
| `outputs/` | Manifest, tokenizer, log, mẫu sinh và số liệu của các thí nghiệm |
| `artifacts/` | Bundle trọng số và kho tra cứu cục bộ, phân phối riêng |
| `results/` | Kết quả được lưu từ ứng dụng hoặc lệnh suy luận |
| `report/` | Nguồn LaTeX và bảng của báo cáo |
| `slides/` | Nguồn Beamer của slide trình bày |
| `output/` | PDF, slide và hình đã xuất |
| `tmp/` | Tệp tạm khi kiểm tra hoặc dựng tài liệu |

Manifest và bảng kết quả có thể tham chiếu đường dẫn trong `outputs/` và `datasets/`. Khi tái lập, giữ nguyên tệp nguồn và checksum được ghi trong hồ sơ. Exact resume cần đúng snapshot mã nguồn của lượt huấn luyện vì checkpoint có khóa nguồn; bundle suy luận không cần optimizer hay corpus huấn luyện đầy đủ.

### Những phiên bản vẫn cần giữ

| Dữ liệu | Lý do |
|---|---|
| `outputs/ngay-1`, `outputs/ngay-2` | Tokenizer thử, tokenizer v1 và manifest nguồn phục vụ dựng lại dữ liệu, kiểm trùng và nạp Dataset |
| `outputs/v2-grouped`, `outputs/ngram-v2-grouped` | Chia tập theo nhóm và bigram cho benchmark LSTM/GPT ba seed |
| `outputs/v3-expanded` | Tokenizer và manifest của mô hình v3, cũng được các pipeline mở rộng sử dụng |
| `configs/wiki-eval-*` | Các bộ dev/test độc lập; số phiên bản chỉ bộ đo, không phải nhiều bản mã mô hình |

[Danh mục kết quả](../outputs/README.md) chỉ ra các bảng cần đọc và hồ sơ nén. Các công cụ thử nghiệm dữ liệu ngoài pipeline hiện hành được lưu trong [snapshot c619a45](https://github.com/QThai124/Mini-GPT/tree/c619a456b7349f16c85e6167f9f28ec4a08d52d5). Lệnh và khóa nguồn trong hồ sơ lịch sử ứng với snapshot của thí nghiệm, không tự động chuyển sang tên module hiện hành.

## Kiểm tra

Kiểm tra nhanh mô hình, luồng train, bundle và GUI:

```powershell
python -m unittest tests.test_gpt tests.test_lstm tests.test_model_handoff tests.test_train_script tests.test_training tests.test_inference tests.test_demo_gui -v
```

Kiểm tra toàn bộ repository:

```powershell
python -m unittest discover -s tests -v
```

Một số kiểm thử cần corpus, thư viện xử lý dữ liệu hoặc CUDA. Đọc thông báo skip và lỗi để xác định phạm vi đã kiểm. Kiểm tra bundle đã cài bằng `python -m scripts.doctor --require-models --require-gui`.
