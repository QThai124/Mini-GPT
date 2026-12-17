# Kết quả thực nghiệm

Đọc bảng tổng hợp trước; không cần mở từng mẫu hoặc log để hiểu mô hình.

| Nội dung | Điểm bắt đầu |
|---|---|
| Benchmark v4 của báo cáo: bigram, LSTM, GPT-S/M/L, ba seed | [benchmark-v4-tables/aggregate.json](benchmark-v4-tables/aggregate.json), hồ sơ từng run trong [benchmark-v4-20261208](benchmark-v4-20261208/), log TensorBoard trong [benchmark-v4-tensorboard](benchmark-v4-tensorboard/), [cách kiểm](../docs/COURSE_TECHNICAL.md) |
| Benchmark v2 LSTM/GPT, ba seed | [multiseed-5090/aggregate.json](multiseed-5090/aggregate.json), [kết quả và cách đọc](../docs/RESULTS_MULTISEED.md) |
| So sánh cách sinh | v4: [course-decoding-v4/summary.json](course-decoding-v4/summary.json); bản 29/11: [course-decoding-balanced-20261129/results.json](course-decoding-balanced-20261129/results.json), [sampling-study/samples.md](sampling-study/samples.md) |
| Mô hình viết tiếp đang dùng | [kết quả Wikipedia](../docs/RESULTS_WIKI_EVAL.md), [model card](../docs/MODEL_CARD.md) |
| Dữ liệu mở rộng và hỏi đáp | [v3](../docs/RESULTS_V3.md), [instruction v5](../docs/RESULTS_INSTRUCTION_V5.md) |
| Thơ lục bát | [thiết kế và tiêu chí đánh giá](../docs/w2/W2_DESIGN.md), kết quả test v4 trong [luc-bat-v4-20261209/test](luc-bat-v4-20261209/test/) |

## Hồ sơ chi tiết

Các gói `.tar.gz` giữ nguyên byte của tệp gốc, tên tương đối và số liệu; không sửa hash hoặc nguồn gốc của thí nghiệm.

- `course-decoding-balanced-20261129/samples.tar.gz`: 432 mẫu riêng. `results.json` chứa toàn bộ mẫu dưới dạng một bảng. Lệnh kiểm dưới đây đọc trực tiếp gói nén và đối chiếu từng mẫu với checksum gốc cùng bảng tổng hợp.
- `quality-v3/evidence.tar.gz`: log và cấu hình lịch sử v3. Điểm validation dùng cho `verify_course_models` vẫn là tệp riêng trong `quality-v3/evidence/`.
- `sampling-study/results.json`: đủ 52 mẫu; các bản JSON từng mẫu trùng nội dung đã được gộp vào bảng này.

```powershell
python -m scripts.analysis.reproduce_course_tables --output results/tables-new
python -m scripts.analysis.verify_course_decoding outputs/course-decoding-balanced-20261129
python -m scripts.analysis.benchmark_v4 tables --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tables-new
python -m scripts.analysis.benchmark_v4 tensorboard --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tensorboard-new
python -m scripts.analysis.verify_course_decoding outputs/course-decoding-v4
```

Khi cần đọc log lịch sử, giải nén vào một thư mục mới, ví dụ:

```powershell
mkdir results/v3-evidence
tar -xzf outputs/quality-v3/evidence.tar.gz -C results/v3-evidence
```

Khi tái lập bằng mã lịch sử, giải nén vào thư mục kết quả tương ứng của checkout đó để khôi phục đường dẫn trong hồ sơ. Exact resume còn cần checkpoint đầy đủ, dữ liệu và snapshot mã nguồn đúng khóa; các hồ sơ này không phải trọng số suy luận.

## Phạm vi lưu trữ

Repository giữ kết quả dùng trong báo cáo hiện hành, gồm cả các hướng thử không đạt, cùng dữ liệu cần cho pipeline. Smoke test ban đầu, hồ sơ bàn giao/patch, kiểm GUI cũ và kết quả các vòng instruction v4 riêng nằm trong [snapshot 157910f](https://github.com/QThai124/Mini-GPT/tree/157910fb77d59c784e569f2393d99563928df296/outputs). `instruction-v4-results/robustness-cases.json` vẫn được giữ vì pipeline dựng dữ liệu hỏi đáp sử dụng nó.

Cấu hình, môi trường, summary, validation và test của seed 42 nằm trong `multiseed-5090/<mô-hình>-seed42/`. Các bản sao trùng byte ở `member-c-5090/<mô-hình>/` được bỏ; thư mục đó giữ mẫu sinh, pilot và số liệu riêng của benchmark seed 42. Không thay số liệu, hash hay nguồn gốc trong các hồ sơ được giữ.
