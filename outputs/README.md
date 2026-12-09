# Kết quả thực nghiệm

Đọc bảng tổng hợp trước; không cần mở từng mẫu hoặc log để hiểu mô hình.

| Nội dung | Điểm bắt đầu |
|---|---|
| Benchmark LSTM/GPT, ba seed | [multiseed-5090/aggregate.json](multiseed-5090/aggregate.json), [kết quả và cách đọc](../docs/RESULTS_MULTISEED.md) |
| So sánh cách sinh | [course-decoding-balanced-20261129/results.json](course-decoding-balanced-20261129/results.json), [sampling-study/samples.md](sampling-study/samples.md) |
| Mô hình viết tiếp đang dùng | [kết quả Wikipedia](../docs/RESULTS_WIKI_EVAL.md), [model card](../docs/MODEL_CARD.md) |
| Dữ liệu mở rộng và hỏi đáp | [v3](../docs/RESULTS_V3.md), [instruction v4](../docs/RESULTS_V4.md), [instruction v5](../docs/RESULTS_INSTRUCTION_V5.md) |
| Thơ lục bát | [thiết kế và tiêu chí đánh giá](../docs/w2/W2_DESIGN.md) |

## Hồ sơ chi tiết

Các gói `.tar.gz` giữ nguyên byte của tệp gốc, tên tương đối và số liệu; không sửa hash hoặc nguồn gốc của thí nghiệm.

- `course-decoding-balanced-20261129/samples.tar.gz`: 432 mẫu riêng. `results.json` chứa toàn bộ mẫu dưới dạng một bảng. Lệnh kiểm dưới đây đọc trực tiếp gói nén và đối chiếu từng mẫu với checksum gốc cùng bảng tổng hợp.
- `instruction-v4-results/evidence.tar.gz`: cấu hình, log, pilot, locks và đáp án của các vòng instruction v4. Bảng, hình và kết quả tổng hợp vẫn ở ngoài gói nén.
- `quality-v3/evidence.tar.gz`: log và cấu hình lịch sử v3. Điểm validation dùng cho `verify_course_models` vẫn là tệp riêng trong `quality-v3/evidence/`.
- `sampling-study/results.json`: đủ 52 mẫu; các bản JSON từng mẫu trùng nội dung đã được gộp vào bảng này.

```powershell
python -m scripts.analysis.reproduce_course_tables --output results/tables-new
python -m scripts.analysis.verify_course_decoding outputs/course-decoding-balanced-20261129
```

Khi cần đọc log lịch sử, giải nén vào một thư mục mới, ví dụ:

```powershell
mkdir results/instruction-evidence
tar -xzf outputs/instruction-v4-results/evidence.tar.gz -C results/instruction-evidence
```

Khi tái lập bằng mã lịch sử, giải nén vào thư mục kết quả tương ứng của checkout đó để khôi phục đường dẫn trong hồ sơ. Exact resume còn cần checkpoint đầy đủ, dữ liệu và snapshot mã nguồn đúng khóa; các hồ sơ này không phải trọng số suy luận.
