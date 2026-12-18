# Kiểm chứng kỹ thuật — Nhóm 14, đề tài 9

Phạm vi là mô hình ngôn ngữ tự huấn luyện, baseline, đánh giá, demo và tái lập kết quả. Không dùng tra cứu để thay đầu ra mô hình.

## Benchmark v4 trong báo cáo hiện hành

Bảng kết quả chính, khảo sát decoding và thí nghiệm lục bát của báo cáo dùng benchmark v4 trên `v4-wiki-r3` (87.018 bài train). Kết quả benchmark v2 trước đó nằm trong [RESULTS_MULTISEED.md](RESULTS_MULTISEED.md).

- 12 run: LSTM, GPT-S, GPT-M, GPT-L × seed 3101–3103, mỗi run 116.124 update và 885.938.088 target. Bigram chọn k trên validation. Test chỉ mở sau khi khóa lựa chọn. Hồ sơ từng run ở `outputs/benchmark-v4-20261208`; bảng và hình ở `outputs/benchmark-v4-tables`.
- Bốn bundle seed 3101 (`lstm-v4`, `gpt-small-v4`, `gpt-medium-v4`, `gpt-wiki-v4`) được chấm lại toàn bộ val (644.994 target) và val_new (1.238.544 target) trên CPU FP32. Sai lệch NLL lớn nhất so với điểm của checkpoint là 2,9e-6 (`outputs/benchmark-v4-20261208/bundle-check`).
- Khảo sát decoding v4: 4 mô hình × 7 profile × 12 prompt, thêm 12 mẫu bigram, tổng 348 mẫu; thiết kế và seed được ghi trước khi sinh (`outputs/course-decoding-v4`).
- Lục bát v4: gate G1, G2 trên toàn bộ test (`gates.json`) và khi bỏ 17 khổ trùng corpus học trước (`gates-clean.json`), trong `outputs/luc-bat-v4-20261209/test`.

Tái lập từ gốc repository; thư mục và tệp đích phải chưa tồn tại:

```powershell
python -m scripts.analysis.benchmark_v4 tables --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tables-new
python -m scripts.analysis.benchmark_v4 tensorboard --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tensorboard-new
python -m scripts.analysis.verify_course_decoding outputs/course-decoding-v4
$T = "outputs/luc-bat-v4-20261209/test"
python -m scripts.analysis.luc_bat_gates --base "$T/gpt-wiki-v4-base-sampling.json" --gpt "$T/gpt-ft-lr0.0003-s1201-sampling.json" "$T/gpt-ft-lr0.0003-s1202-sampling.json" --lstm "$T/lstm-ft-lr0.003-s1201-sampling.json" "$T/lstm-ft-lr0.003-s1202-sampling.json" --output results/luc-bat-gates-new.json
python -m scripts.analysis.luc_bat_gates --base "$T/gpt-wiki-v4-base-sampling.json" --gpt "$T/gpt-ft-lr0.0003-s1201-sampling.json" "$T/gpt-ft-lr0.0003-s1202-sampling.json" --lstm "$T/lstm-ft-lr0.003-s1201-sampling.json" "$T/lstm-ft-lr0.003-s1202-sampling.json" --exclude outputs/luc-bat-v4-20261209/flagged-stanzas.json --output results/luc-bat-gates-clean-new.json
```

Lệnh đầu dựng lại bảng, hình và `verification.json` từ hồ sơ đã lưu, không huấn luyện hay chấm lại. Vẽ hình cần thư viện trong `requirements-report.txt`; thêm `--no-plots` nếu chỉ cần bảng. Lệnh thứ hai ghi đường học của 12 run thành log TensorBoard và đọc lại từng tệp; bản đã xuất nằm trong `outputs/benchmark-v4-tensorboard` (xem mục dưới). Lệnh thứ ba kiểm từng mẫu theo thiết kế viết trước và hash tệp. Hai lệnh `luc_bat_gates` tính lại G1, G2 từ kết quả sinh đã lưu; bootstrap dùng seed cố định. Các lệnh này chỉ đọc tệp có trong repository, không cần tài sản của release; chạy từ gốc repository, các tệp dựng lại trùng từng byte với `outputs/benchmark-v4-tables`, `gates.json` và `gates-clean.json`. Bảng lục bát dựng bằng `scripts.analysis.luc_bat_table` theo lệnh trong [report/README.md](../report/README.md).

Chấm lại bundle cần validation của `v4-wiki-r3` tại `outputs/v4-wiki-r3`. Dữ liệu này không có trong repository hay release; cách dựng ở [TRAINING_GUIDE.md](TRAINING_GUIDE.md). Trong bốn bundle, chỉ `gpt-wiki-v4` có trong release (`assets-gpt-wiki-v4-20261208`); `lstm-v4`, `gpt-small-v4` và `gpt-medium-v4` không có trong release nào. Mỗi bundle cần một `--reference`:

```powershell
python -m scripts.analysis.verify_bundles --reference lstm-v4=outputs/benchmark-v4-20261208/runs/lstm-s3101/val.json --reference gpt-small-v4=outputs/benchmark-v4-20261208/runs/gpt-s-s3101/val.json --reference gpt-medium-v4=outputs/benchmark-v4-20261208/runs/gpt-m-s3101/val.json --reference gpt-wiki-v4=outputs/benchmark-v4-20261208/runs/gpt-l-s3101/val.json --splits val val_new --output results/bundle-check-v4-new
```

Lệnh chấm đủ hai tập validation trên CPU. Nó dừng khi bundle không được xuất từ checkpoint mà tệp tham chiếu đã chấm hoặc khi manifest dữ liệu khác, và từ chối tập test. Kiểm tra này chỉ xác nhận trọng số xuất ra cho lại điểm đã lưu, không đánh giá mô hình.

### Log TensorBoard của benchmark v4

`outputs/benchmark-v4-tensorboard` có một tệp event cho mỗi run trong 12 run của bảng chính, 122 điểm mỗi run (mỗi 1.000 update và cuối mỗi epoch): `train/nll` (NLL của batch train tại update đó), `validation/nll`, `train/learning_rate` và `train/targets_seen`. Event được ghi từ `curve.json` của từng run, tức đường đã kiểm từng update khi thu hồ sơ; `verification.json` ghi SHA-256 từng tệp. Hồ sơ không giữ đồng hồ, nên mọi event có thời gian 0; đọc theo trục Step.

```powershell
python -m pip install -r requirements-report.txt
python -m tensorboard.main --logdir outputs/benchmark-v4-tensorboard --host 127.0.0.1 --port 6006
```

Mở `http://127.0.0.1:6006` trên cùng máy.

Không quảng bá demo này như chatbot đáng tin cậy. Kết quả kỹ thuật xác nhận mô hình và pipeline hoạt động đúng trong phạm vi đã kiểm; chất lượng văn bản vẫn là hạn chế được giữ nguyên trong báo cáo.
