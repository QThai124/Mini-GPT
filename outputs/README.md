# Kết quả thực nghiệm

Đọc bảng tổng hợp trước; không cần mở từng mẫu hoặc log để hiểu mô hình.

| Nội dung | Điểm bắt đầu |
|---|---|
| Benchmark v4 của báo cáo: bigram, LSTM, GPT-S/M/L, ba seed | [benchmark-v4-tables/aggregate.json](benchmark-v4-tables/aggregate.json), hồ sơ từng run trong [benchmark-v4-20261208](benchmark-v4-20261208/), log TensorBoard trong [benchmark-v4-tensorboard](benchmark-v4-tensorboard/), [cách kiểm](../docs/COURSE_TECHNICAL.md) |
| Benchmark v2 LSTM/GPT, ba seed | [multiseed-5090/aggregate.json](multiseed-5090/aggregate.json), [kết quả và cách đọc](../docs/RESULTS_MULTISEED.md) |
| So sánh cách sinh | v4: [course-decoding-v4/summary.json](course-decoding-v4/summary.json); `gpt-wiki-v5`: [course-decoding-v5/summary.json](course-decoding-v5/summary.json) |
| Mô hình viết tiếp đang dùng | [kết quả Wikipedia](../docs/RESULTS_WIKI_EVAL.md), [model card](../docs/MODEL_CARD.md) |
| Bộ test ứng dụng thứ ba, số đếm tự động (Bảng 4, 7 và 10 của báo cáo) | [app-test3-20261212/automatic.json](app-test3-20261212/automatic.json), [cách đọc](app-test3-20261212/README.md) |
| Dữ liệu mở rộng và hỏi đáp | [v3](../docs/RESULTS_V3.md), [instruction v5](../docs/RESULTS_INSTRUCTION_V5.md) |
| Thơ lục bát | [thiết kế và tiêu chí đánh giá](../docs/w2/W2_DESIGN.md), kết quả test v4 trong [luc-bat-v4-20261209/test](luc-bat-v4-20261209/test/) |

## Hồ sơ chi tiết

Các gói `.tar.gz` giữ nguyên byte của tệp gốc, tên tương đối và số liệu; không sửa hash hoặc nguồn gốc của thí nghiệm.

- `quality-v3/evidence.tar.gz`: log và cấu hình lịch sử v3; điểm validation đã chấm lại nằm riêng trong `quality-v3/evidence/`.

```powershell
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

Repository giữ kết quả dùng trong báo cáo hiện hành, gồm cả các hướng thử không đạt, cùng dữ liệu cần cho pipeline. Hồ sơ đợt 29/11 của benchmark v2 (khảo sát decoding, sampling, phân tích đường học, chấm lại bundle) và `passage-detail-dev` nằm trong [snapshot e4bc10f](https://github.com/QThai124/Mini-GPT/tree/e4bc10fd783fabbeb267d73be8d41c37f428466f/outputs). Smoke test ban đầu, hồ sơ bàn giao/patch, kiểm GUI cũ và kết quả các vòng instruction v4 riêng nằm trong [snapshot 157910f](https://github.com/QThai124/Mini-GPT/tree/157910fb77d59c784e569f2393d99563928df296/outputs). `instruction-v4-results/robustness-cases.json` vẫn được giữ vì pipeline dựng dữ liệu hỏi đáp sử dụng nó.

Cấu hình, môi trường, summary, validation và test của seed 42 nằm trong `multiseed-5090/<mô-hình>-seed42/`. Các bản sao trùng byte ở `member-c-5090/<mô-hình>/` được bỏ; thư mục đó giữ mẫu sinh, pilot và số liệu riêng của benchmark seed 42. Không thay số liệu, hash hay nguồn gốc trong các hồ sơ được giữ.
