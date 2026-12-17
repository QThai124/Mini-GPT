# Kiểm chứng kỹ thuật — Nhóm 14, đề tài 9

Ngày 29/11/2026. Phạm vi là mô hình ngôn ngữ tự huấn luyện, baseline, đánh giá, demo và tái lập kết quả. Không dùng tra cứu để thay đầu ra mô hình.

## Benchmark v4 trong báo cáo hiện hành

Bảng kết quả chính, khảo sát decoding và thí nghiệm lục bát của báo cáo dùng benchmark v4 trên `v4-wiki-r3` (87.018 bài train). Các mục từ "Bằng chứng chính, đợt 29/11" trở xuống thuộc benchmark v2 và được giữ làm hồ sơ.

- 12 run: LSTM, GPT-S, GPT-M, GPT-L × seed 3101–3103, mỗi run 116.124 update và 885.938.088 target. Bigram chọn k trên validation. Test chỉ mở sau khi khóa lựa chọn. Hồ sơ từng run ở `outputs/benchmark-v4-20261208`; bảng và hình ở `outputs/benchmark-v4-tables`.
- Bốn bundle seed 3101 (`lstm-v4`, `gpt-small-v4`, `gpt-medium-v4`, `gpt-wiki-v4`) được chấm lại toàn bộ val (644.994 target) và val_new (1.238.544 target) trên CPU FP32. Sai lệch NLL lớn nhất so với điểm của checkpoint là 2,9e-6 (`outputs/benchmark-v4-20261208/bundle-check`).
- Khảo sát decoding v4: 4 mô hình × 7 profile × 12 prompt, thêm 12 mẫu bigram, tổng 348 mẫu; thiết kế và seed được ghi trước khi sinh (`outputs/course-decoding-v4`).
- Lục bát v4: gate G1, G2 trên toàn bộ test (`gates.json`) và khi bỏ 17 khổ trùng corpus học trước (`gates-clean.json`), trong `outputs/luc-bat-v4-20261209/test`.

Tái lập từ gốc gói hoặc repo; thư mục và tệp đích phải chưa tồn tại:

```powershell
python -m scripts.analysis.benchmark_v4 tables --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tables-new
python -m scripts.analysis.benchmark_v4 tensorboard --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tensorboard-new
python -m scripts.analysis.verify_course_decoding outputs/course-decoding-v4
$T = "outputs/luc-bat-v4-20261209/test"
python -m scripts.analysis.luc_bat_gates --base "$T/gpt-wiki-v4-base-sampling.json" --gpt "$T/gpt-ft-lr0.0003-s1201-sampling.json" "$T/gpt-ft-lr0.0003-s1202-sampling.json" --lstm "$T/lstm-ft-lr0.003-s1201-sampling.json" "$T/lstm-ft-lr0.003-s1202-sampling.json" --output results/luc-bat-gates-new.json
python -m scripts.analysis.luc_bat_gates --base "$T/gpt-wiki-v4-base-sampling.json" --gpt "$T/gpt-ft-lr0.0003-s1201-sampling.json" "$T/gpt-ft-lr0.0003-s1202-sampling.json" --lstm "$T/lstm-ft-lr0.003-s1201-sampling.json" "$T/lstm-ft-lr0.003-s1202-sampling.json" --exclude outputs/luc-bat-v4-20261209/flagged-stanzas.json --output results/luc-bat-gates-clean-new.json
```

Lệnh đầu dựng lại bảng, hình và `verification.json` từ hồ sơ đã lưu, không huấn luyện hay chấm lại. Vẽ hình cần thư viện trong `requirements-report.txt`; thêm `--no-plots` nếu chỉ cần bảng. Lệnh thứ hai ghi đường học của 12 run thành log TensorBoard và đọc lại từng tệp; bản đã xuất nằm trong `outputs/benchmark-v4-tensorboard` (xem mục dưới). Lệnh thứ ba kiểm từng mẫu theo thiết kế viết trước và hash tệp. Hai lệnh `luc_bat_gates` tính lại G1, G2 từ kết quả sinh đã lưu; bootstrap dùng seed cố định. Chạy từ gói giải nén, các tệp dựng lại trùng từng byte với `outputs/benchmark-v4-tables`, `gates.json` và `gates-clean.json`. Bảng lục bát dựng bằng `scripts.analysis.luc_bat_table` theo lệnh trong [report/README.md](../report/README.md).

Chấm lại bundle cần validation của `v4-wiki-r3` tại `outputs/v4-wiki-r3`. Dữ liệu này không có trong gói; cách dựng ở [TRAINING_GUIDE.md](TRAINING_GUIDE.md). Mỗi bundle cần một `--reference`:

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

## Bằng chứng chính, đợt 29/11 (benchmark v2)

- 12 run, bốn kiến trúc, ba seed: kiểm 67.560 update lịch sử, mỗi run 21.470.230 target. Đối chiếu cấu hình, provenance, checkpoint tốt nhất, validation cuối và công thức NLL/PPL. Scaling và đường validation tổng hợp ba seed với SD mẫu.
- Năm bundle được chấm lại toàn validation bằng CPU FP32. Bốn bundle v2 có 119.909 target mỗi mô hình; v3 có 644.994 target. Tất cả khớp điểm lưu trong ngưỡng NLL tuyệt đối 1e-5; sai lệch lớn nhất 1.820663e-6. Không mở lại test.
- Khảo sát cân bằng: 5 LM × 7 profile × 12 prompt + 12 bigram = 432 mẫu. Cùng context 128, 48 token tối đa và seed theo prompt. Top-k/top-p dùng cùng temperature 1; lưu cả kết quả xấu và thiết kế trước khi sinh.
- Tập đọc 24 mẫu cố định có rubric ngữ pháp/liên hệ prompt/mạch lạc. Đây là phiếu đọc định tính, chưa phải nhãn độc lập. Không mẫu nào được đánh giá liên hệ prompt mức 2. Ít lặp không tương đương nội dung tốt.
- Năm weights có hash khác nhau; greedy token đầu khớp phép forward trực tiếp; đổi phần đầu prompt cùng hậu tố làm logits đổi. Kiểm tra này không chứng minh hiểu ngữ nghĩa.
- 1.419/2.031 bài train v2 chứa nguyên cụm “là một loài”, so với 883/22.043 bài v3. Đây là đếm chuỗi, không phải phân loại chủ đề hoặc bằng chứng nhân quả. V3 vẫn lạc chủ đề.

## Tái lập đợt 29/11 từ gói giải nén

Chạy từ gốc gói. Dùng Python đã cài theo `START_HERE.md`; các thư mục đích phải chưa tồn tại.

```powershell
python -m scripts.packaging.verify_release --root .
python -m unittest discover -s tests -v
python -m scripts.analysis.reproduce_course_tables --output results/tables-new
python -m scripts.analysis.verify_course_decoding outputs/course-decoding-balanced-20261129
python -m scripts.analysis.verify_course_models --reference-dir outputs/course-bundle-validation-20261129/expected --output results/validation-new
```

Lệnh cuối chạy chấm validation thực trên CPU, có thể mất vài phút. Nó kiểm weights/data trước khi so điểm với hồ sơ; không chỉ đọc bảng đã lưu. Gói có validation v3 và manifest tương ứng, không có toàn bộ train/test v3 hoặc checkpoint optimizer lịch sử.

Để dựng lại biểu đồ từ log nén đã đóng gói:

```powershell
python -m pip install -r requirements-report.txt
python -m scripts.analysis.course_training_analysis --log-snapshot-dir outputs/course-training-analysis-20261129-r2/historical-logs --output results/training-analysis-new
```

Biểu đồ lấy mean và SD mẫu của ba seed. Trục đường học là optimizer update: số target tích lũy tại cùng update có thể khác theo thứ tự shuffle, dù ngân sách cuối bằng nhau. Các log gốc nằm dưới `historical-logs`, có cấu hình và hash trong `log-verification.json`.

Thêm `--tensorboard` vào lệnh trên để xuất log TensorBoard của đợt này vào `results/training-analysis-new/tensorboard`; event được xuất lại từ JSONL và đọc ngược kiểm đủ 5.630 điểm train/run, thời gian event là lúc xuất. Không cần TensorBoard cho demo suy luận.

## Tệp bằng chứng đợt 29/11

- `outputs/course-training-analysis-20261129-r2`: bảng, hình và log nén.
- `outputs/course-decoding-balanced-20261129`: thiết kế, bảng tổng hợp 432 mẫu, metric, phiếu đọc và chẩn đoán dữ liệu/model. Các mẫu riêng nằm trong `samples.tar.gz`; lệnh kiểm đọc trực tiếp gói nén và đối chiếu checksum gốc.
- `outputs/course-bundle-validation-20261129`: điểm validation chấm mới, tham chiếu và kiểm tra năm bundle.

Không quảng bá demo này như chatbot đáng tin cậy. Kết quả kỹ thuật xác nhận mô hình và pipeline hoạt động đúng trong phạm vi đã kiểm; chất lượng văn bản vẫn là hạn chế được giữ nguyên trong báo cáo.

## Cài mới đã kiểm

R4 đã cài môi trường Windows/Python 3.13.7 riêng, PyTorch 2.10.0+cpu, numpy 2.3.3, tokenizers 0.23.3; pip check đạt. Trong môi trường mới: 150 tests đạt/4 CUDA bỏ qua, Tk worker với model thật qua sinh/dừng/lưu/đầu vào sai/phục hồi lỗi. Trình cài đã sửa lỗi chọn MSYS Python trong PATH và kiểm không ghi đè môi trường không tương thích. Chưa kiểm thao tác trực quan trên máy trình bày.
