# Huấn luyện và tái lập

## Dữ liệu và môi trường

Đọc [ENVIRONMENT.md](ENVIRONMENT.md) và [GROUPED_SPLIT.md](GROUPED_SPLIT.md). Cấu hình thí nghiệm nằm trong `configs/experiments/`. Mỗi cấu hình chỉ định manifest, kiến trúc và tham số huấn luyện. Corpus JSONL, checkpoint và bundle được lưu riêng; cần chuẩn bị đúng đường dẫn và checksum trong manifest trước khi chạy. Không đổi tokenizer hoặc chia lại dữ liệu tại chỗ để tiếp tục checkpoint cũ.

Kiểm tra môi trường và chạy kiểm thử từ thư mục gốc:

```powershell
python -m scripts.doctor
python -m unittest discover -s tests -v
```

Một số kiểm thử cần tokenizer/manifest đi kèm. Các bài kiểm tra CUDA được bỏ qua khi không có GPU; đó không phải kết quả kiểm thử GPU.

## Next-token training

Sau khi có dữ liệu v2 đúng manifest, chạy kiểm tra luồng trên CPU:

```powershell
python -m scripts.train --config configs/experiments/smoke_gpt_v2.json --run-dir runs/check-gpt
```

Cấu hình smoke giới hạn 20 update và không được dùng làm benchmark. Các cấu hình full run nằm cùng thư mục. Mỗi lượt cần thư mục output riêng. `--stop-after-steps` dừng có checkpoint; `--resume` phải trỏ đến checkpoint đúng nguồn, dữ liệu, cấu hình và môi trường.

```powershell
python -m scripts.train --config configs/experiments/gpt_small_v2.json --run-dir runs/gpt-run
python -m scripts.train --config configs/experiments/gpt_small_v2.json --run-dir runs/gpt-run --resume runs/gpt-run/last.pt
```

Chỉ dùng lệnh resume khi đã xác nhận không có trainer đang ghi vào cùng thư mục. Nếu log mới hơn checkpoint, giữ log cũ và dùng quy trình khôi phục của trainer; không xóa bằng chứng để ép chạy tiếp.

## Benchmark v4 (bảng chính của báo cáo)

Dữ liệu là `v4-wiki-r3` (manifest `outputs/v4-wiki-r3/manifest-256.json`, SHA-256 `f9d0d04e77963e007bb7b18b83e58b8a02b5fbc5fbd19b40b3d7f999e2c9fc31`). Các bước dựng: tải bốn shard Wikipedia bằng `python -m scripts.fetch_expanded_wiki` (khoảng 730 MB vào `runs/wiki-shards-v3`, kiểm SHA-256 từng tệp), `data.wiki_v4_scan` (quét và đếm mức được nhắc tới), `data.prepare_wiki_v4`, rồi `data.derive_wiki_version --eval configs/wiki-eval-v2-test`; lệnh mẫu nằm trong docstring của từng module, nội dung từng bản ghi trong [RESULTS_WIKI_EVAL.md](RESULTS_WIKI_EVAL.md). Các module dựng dữ liệu cần `requirements-data.txt`.

Có 12 run: LSTM, GPT-S (4 lớp), GPT-M (8 lớp), GPT-L (12 lớp) × seed 3101, 3102, 3103, cùng 116.124 update (6 epoch). Cấu hình nằm trong `configs/benchmark-v4/runs/`. Hai run GPT-L seed 3101 và 3102 là hai run đã huấn luyện trước đó với cùng công thức; seed 3101 là `gpt-wiki-v4`.

```powershell
python -m scripts.train --config configs/benchmark-v4/runs/gpt-m-s3101.json --run-dir runs/benchmark-v4/runs/gpt-m-s3101
python -m scripts.analysis.heldout_nll --checkpoint runs/benchmark-v4/runs/gpt-m-s3101/last.pt --checkpoint-sha256 <SHA-256 của last.pt> --manifest outputs/v4-wiki-r3/manifest-256.json --manifest-sha256 f9d0d04e77963e007bb7b18b83e58b8a02b5fbc5fbd19b40b3d7f999e2c9fc31 --splits val val_new --device cuda --output runs/benchmark-v4/eval/gpt-m-s3101-val.json
python -m scripts.training.bigram_v4 fit --out runs/benchmark-v4/bigram
python -m scripts.analysis.benchmark_v4_lock --work-dir runs/benchmark-v4
```

`scripts.training.bigram_v4 fit` chọn k của bigram trên val và val_new gộp. Khi cả 12 run đã xong và đã chấm validation, `scripts.analysis.benchmark_v4_lock` ghi `test-open-lock.json` một lần, gồm hash của từng checkpoint và của bigram; nó từ chối khi còn run chưa xong hoặc checkpoint khác bản đã chấm. Chỉ sau đó mới chấm test (`--splits test test_new`, tệp `NAME-test.json`; `scripts.training.bigram_v4 test --out runs/benchmark-v4/bigram --model-sha256 <hash trong lock>`), rồi dựng bảng:

```powershell
python -m scripts.analysis.benchmark_v4 collect --runs runs/benchmark-v4/runs --eval runs/benchmark-v4/eval --bigram runs/benchmark-v4/bigram --output outputs/benchmark-v4-20261208
python -m scripts.analysis.benchmark_v4 tables --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tables
```

`tables` chỉ đọc các tệp đã thu, không huấn luyện hay chấm lại.

## Mô hình của ứng dụng (`gpt-wiki-v5`)

`gpt-wiki-v5` được tạo qua hai bước: huấn luyện từ đầu trên `v4-wiki-r4-core` nhánh G, rồi tinh chỉnh 4.000 bước để viết tiếp theo đoạn mở đầu Wikipedia. Mã, cấu hình, dữ liệu và kho tra cứu `wiki-reference-v8` đi kèm được mô tả trong [experiments/README.md](../experiments/README.md).

## Instruction tuning

`scripts.training.train_instruction` khởi tạo từ trọng số GPT của dự án, tính loss trên token đáp án và EOS, mask phần câu hỏi. Cấu hình trong `configs/experiments/instruction_wiki_v4.json` mô tả thí nghiệm instruction trên base Wikipedia v4. Kiểm các tùy chọn bằng `python -m scripts.training.train_instruction --help` trước khi thiết lập run mới.

Warmstart dùng optimizer, RNG và lịch learning rate mới; không gọi đó là exact resume. Chuyển tokenizer hoặc tăng context chỉ được thực hiện bằng đường khởi tạo có kiểm tra tương ứng. Mọi đổi nguồn/config sau khi khóa run cần một thí nghiệm riêng; snapshot của lượt trước được giữ nguyên.

## Đánh giá

Tổng NLL và tổng số target hợp lệ phải được cộng trên toàn tập rồi mới tính perplexity. Không so trực tiếp perplexity giữa tokenizer/corpus khác nhau. Chọn checkpoint bằng validation; chỉ mở test sau khi khóa lựa chọn. `scripts.analysis.evaluate_instruction` yêu cầu selection lock khi chấm test.

Điểm trùng từ không thay thế kiểm tra tính đúng của đáp án. Giữ cả đầu ra lỗi, kiểm câu hỏi đảo vai trò, thiếu thông tin và dữ liệu ngoài phạm vi. Báo riêng số bước, token, thời gian, nguồn và giới hạn của từng phép đo.

`scripts.export_model` tạo bundle suy luận gồm weights/tokenizer/manifest; bundle không có optimizer và không dùng để resume. Git không chứa các bundle này. Kết quả benchmark v4 (ba seed, bảng chính của báo cáo) nằm trong `outputs/benchmark-v4-tables/`, cách đọc bảng ở [report/README.md](../report/README.md); benchmark v2 trước đó ở [RESULTS_MULTISEED.md](RESULTS_MULTISEED.md).
