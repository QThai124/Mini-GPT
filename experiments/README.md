# Mã dựng `gpt-wiki-v5` và kho `wiki-reference-v8`

Thư mục này giữ mã đã dùng để tạo mô hình và kho tra cứu của ứng dụng hiện hành. Các tệp được giữ nguyên byte (`.gitattributes` đặt `-text`), vì bundle `gpt-wiki-v5` ghi SHA-256 của mã bước 2; `tests/test_experiment_sources.py` kiểm các hash đó, kiểm việc import theo `PYTHONPATH` ghi dưới đây và kiểm hàm loss của bước 2 trên một batch nhỏ.

Chạy mọi lệnh từ gốc repo. Dữ liệu, checkpoint và kho tạo ra nằm trong `runs/` (không theo dõi bằng Git). Các bước cần bản xuất Wikipedia `20231101.vi` và dữ liệu `v4-wiki-r3` dựng theo `docs/TRAINING_GUIDE.md`; huấn luyện cần GPU CUDA.

## 1. Mô hình nền (bước 1)

Dữ liệu là nhánh G của `data.core_knowledge`: split train của `v4-wiki-r3`, đã bỏ các đoạn chứa câu nguồn của các bộ đánh giá (lệnh trong docstring của `data/core_knowledge.py`; manifest `outputs/v4-wiki-r4-core/arm-G/manifest-256.json`).

```powershell
.venv\Scripts\python.exe -m scripts.train --config experiments/passage-following/configs/base-g-b128-lr2e-3-d10-e24-s3101.json --run-dir runs/g-b128-lr2e-3-d10-e24-s3101
```

GPT 12 lớp × 384, 6 head, context 256 (`experiments/passage-following/configs/model-d10.json`, dropout 0,1), khởi tạo normal, 24 epoch, batch 128, learning rate 2e-3, seed 3101: 116.112 bước. Checkpoint cuối (SHA-256 `62c70a5d…`, ghi trong cấu hình bước 2) là điểm bắt đầu của bước 2. Tệp `-s3102` là seed đối chứng.

## 2. Tinh chỉnh theo đoạn dẫn (bước 2)

Ứng dụng đặt đoạn mở đầu của bài Wikipedia trước prompt. Bước 2 dạy mô hình viết tiếp đúng với đoạn đó, đồng thời giữ cách viết khi không có đoạn dẫn:

- 50% mục là ví dụ theo đoạn dẫn (`passage-v3`): ngữ cảnh là đoạn mở đầu do `inference.grounding` cắt như ứng dụng, prompt về chủ thể của bài, đáp án là chữ của một câu trong đoạn; loss chỉ tính trên đáp án.
- 10% mục là prompt không có đoạn dẫn (`prompt-only-v1`): đích là toàn bộ phân phối của mô hình nền (cross entropy với teacher), không phải token nó đã chọn.
- Phần còn lại là cửa sổ văn bản thường. Ở mọi vị trí khác, loss là 0,9 × loss từ kế tiếp + 0,1 × cross entropy với mô hình nền (`train/distillation.py`).

```powershell
$env:PYTHONPATH = ".;experiments/passage-following/tools;experiments/passage-following/round3/tools;experiments/passage-following/round4/tools"
.venv\Scripts\python.exe -X utf8 experiments/passage-following/round4/tools/train_soft_prompt.py runs/token-cache --config experiments/passage-following/configs/s10-p50-s3101.json --run-dir runs/s10-p50-s3101
```

4.000 bước, batch 128, learning rate 2e-4. `scripts.export_model` xuất bundle; `gpt-wiki-v5` là bundle của run seed 3101 (`docs/MODEL_CARD.md`). `train_soft_prompt.py` ghi hash của chính nó và của ba module đi kèm vào provenance của checkpoint.

| Tệp | Vai trò |
| --- | --- |
| `round4/tools/train_soft_prompt.py` | Điểm vào của bước 2: kiểm cấu hình, checkpoint, tokenizer; trộn ba loại mục; gọi `train.trainer.train_model`. |
| `round4/tools/soft_prompt_loss.py` | Thay hai hàm loss của trainer trong tiến trình để vị trí của mục prompt-only chỉ học theo teacher. |
| `tools/passage_data.py` | Đọc ví dụ theo đoạn dẫn. |
| `round3/tools/prompt_only_data.py` | Đọc mục prompt-only và trộn ba loại mục theo seed. |

### Dữ liệu của bước 2

Các manifest ghi hash của tệp, bộ dựng và các tệp loại trừ. Khi dựng lại, truyền vào `--exclude-ids` các tệp trong `configs/wiki-eval-v1`, `wiki-eval-v2-test`, `wiki-eval-v3-test`, `wiki-eval-v4-test` (`cloze.jsonl`, `prompts.jsonl`), `outputs/name-lookup/sets.json`, `outputs/name-lookup/confirm-sets.json` và `configs/wiki-core-val-v1/selection.jsonl`; truyền vào `--exclude-split` bốn split val, val_new, test, test_new của `v4-wiki-r3`.

1. `tools/build_passage_v2.py build --index <wiki-reference-v3-alias> --tokenizer-manifest outputs/v4-wiki-r4-core/arm-G/manifest-256.json --train-split outputs/v4-wiki-r4-core/arm-G/splits/train.jsonl --output runs/passage-v2 …`: 91.170 ví dụ train từ bài của split train, 1.000 bài val, 3.000 ID giữ cho test kín.
2. `tools/build_offprobe.py --data runs/passage-v2 --articles 7000 --output runs/offprobe-v1 …`: prompt dẫn ra ngoài đoạn mở đầu, từ bài ngoài split train; chỉ dùng để đo và để loại các bài này khỏi bước 3.
3. `tools/build_elsewhere.py build --data runs/passage-v2 --probe runs/offprobe-v1 --per-article 3 --later-passages 40 --output runs/passage-v3 …`: thêm 10.061 ví dụ mà prompt không được đoạn dẫn tiếp nối; tổng 101.231 ví dụ train.
4. `round3/tools/base_sentences.py` (`titles`, `write`, `check`, `manifest`): câu mô hình nền tự viết sau "<tiêu đề> là" khi không có đoạn dẫn, giải mã như ứng dụng; 36.915 dòng. `check` chạy lại 400 dòng bằng `InferenceEngine.complete` trên CPU (400/400 giống).

## 3. Kho tra cứu `wiki-reference-v8`

1. `scripts.prepare_reference_corpus --shards <bản xuất> --output runs/corpus-old-all`, không dùng `--exclude`.
2. `experiments/reference-v8/prepare_reference_corpus_lead.py --shards <bản xuất> --old runs/corpus-old-all/articles.jsonl --output runs/corpus-v8`: giữ câu mở đầu ngắn mà bộ dựng cũ bỏ (quy tắc trong docstring).
3. `scripts.build_reference_index --corpus runs/corpus-v8/articles.jsonl --output <kho mới>`.
4. `scripts.build_name_store` thêm `names.sqlite` (tên đổi hướng của Wikipedia và bài ngắn; nguồn từ `scripts.prepare_redirects` và `scripts.prepare_short_articles`).
5. `experiments/reference-v8/dump_rows.py <bản xuất> | gzip -1 > runs/viwiki-rows.jsonl.gz`, rồi `experiments/reference-v8/build_deep.py --rows runs/viwiki-rows.jsonl.gz --index <kho mới> --output <kho mới>/deep.sqlite`: câu thân bài mở bằng tên bài, độ dài trang và các nghĩa của tên dùng chung.

Các script trong `experiments/` chạy bằng đường dẫn tệp và đọc module của repo, nên cần `$env:PYTHONPATH = "."`; riêng lệnh huấn luyện bước 2 cần thêm ba thư mục `tools` như ở trên; `dump_rows.py` và bước 1–2 cần `pyarrow` (`requirements-data.txt`). `index.json` của kho ghi hash cơ sở dữ liệu và nguồn của `names.sqlite`; hash của `deep.sqlite` cũng được ghi ở đó.

## Giới hạn

- Lệnh dựng dữ liệu ở mục 2 ghi theo tham số mà manifest lưu; dòng lệnh gốc không được lưu nguyên văn.
- Bước 1 chạy với bản `scripts/train.py` và `data/next_token_dataset.py` có thêm tùy chọn cắt cửa sổ khác nhau ở mỗi epoch (`window_phase`). Cấu hình bước 1 không đặt tùy chọn này, tức dùng cách cắt cố định như repo, nên repo không giữ phần đó.
- Kết quả dựng lại chỉ trùng byte khi dùng cùng GPU, phiên bản thư viện và chế độ deterministic như bản gốc (`docs/ENVIRONMENT.md`).
