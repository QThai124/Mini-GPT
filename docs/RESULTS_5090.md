# Kết quả huấn luyện v2 trên RTX 5090

Cả bốn model hoàn tất 10 epoch, 5.630 update và 21.470.230 target/model; seed 42. Checkpoint được chọn theo validation, khóa hash trước khi chấm test. Test có đủ 123.408 target với cùng tokenizer/split/context 128 như bigram v2.

| Model | Tham số | Bước best-val | Val NLL | Test NLL | Test PPL | Phút trainer | Peak VRAM GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bigram v2 | — | — | — | 5.300861 | 200.5094 | — | — |
| LSTM | 9,977,856 | 5600 | 4.401792 | 4.653807 | 104.9838 | 15.47 | 1.338 |
| GPT-S | 13,439,232 | 5600 | 4.287984 | 4.567050 | 96.2597 | 1.91 | 0.640 |
| GPT-M | 20,537,088 | 5600 | 4.159912 | 4.456899 | 86.2197 | 3.39 | 0.924 |
| GPT-L | 27,634,944 | 5000 | 4.148440 | 4.443478 | 85.0703 | 4.81 | 1.206 |

## Đường học và scaling

![Đường học](../outputs/member-c-5090/learning-curves.png)

![Scaling](../outputs/member-c-5090/gpt-scaling.png)

Đồ thị scaling tách validation tại cùng ngân sách cuối khỏi validation tốt nhất trong ngân sách. Thêm layer làm đổi số tham số và chi phí; cùng token không đồng nghĩa cùng FLOPs. Không suy ra quy luật scaling tổng quát từ ba điểm và một seed.

## Nhận xét từ lần chạy này

- Cả bốn neural LM có test PPL thấp hơn bigram trên đúng benchmark v2. GPT-L đạt PPL 85,0703, thấp hơn bigram khoảng 57.57%; đây là mức giảm PPL, không phải tỷ lệ tăng độ chính xác.
- Tăng GPT-S lên GPT-M giảm PPL rõ hơn bước GPT-M lên GPT-L. GPT-L giảm thêm khoảng 1.33% PPL so với GPT-M, trong khi thời gian trainer tăng khoảng 42.1% ở lần đo này. Lần chạy đầu này chỉ có một seed nên chưa kết luận chênh lệch nhỏ này ổn định.
- GPT-L có validation tốt nhất ở bước 5.000; validation cuối 10 epoch hơi cao hơn. Cả bốn vẫn chạy đủ cùng ngân sách, sau đó chọn checkpoint bằng validation. Không đổi lựa chọn dựa trên test.
- Đã đọc đủ 32 mẫu (4 model × 4 prompt × greedy/sampling). Cả greedy và sampling vẫn lặp, chuyển chủ đề và ghép các mẩu câu thiếu mạch lạc. GPT-S có mẫu tiếp prompt “Hà Nội là” bằng nội dung về bọ cánh cứng; GPT-L vẫn lặp “tỉnh thuộc tỉnh” và “tiếng Việt”. Greedy thường lặp dài hơn trong các ví dụ này. Một mẫu LSTM có ký tự thay thế Unicode. Đây là quan sát định tính trên bộ prompt nhỏ, không phải thang điểm chất lượng hay sự thật.
- Giữ nguyên toàn bộ mẫu trong JSON; không chọn riêng mẫu đẹp. PPL thấp hơn chưa đủ để coi mô hình là trợ lý hội thoại hoặc nguồn tri thức đáng tin cậy.

## Điều kiện đo và giới hạn

- CUDA/BF16 để train, FP32 để validation/test; LSTM native CUDA (cuDNN tắt), GPT theo launcher khóa. Chi tiết trong GPU_TRAINING.md.
- Thời gian là bộ đếm trainer, gồm train/validation nội bộ và phần lớn checkpoint I/O, không gồm khởi động, tải dữ liệu, thời gian nghỉ giữa pilot/resume và evaluation/generation độc lập. VRAM là peak allocated của PyTorch, không phải tổng bộ nhớ GPU.
- Kiểm tra log đủ 5.630 bước liên tiếp, mỗi epoch đủ 2.147.023 target, loss/gradient hữu hạn và tất cả lần validation đủ target. Reload best checkpoint khớp NLL đã chọn trong trainer.
- Đây là lần chạy đầu trên 5090, chỉ seed 42; lần này chưa đo độ dao động, chưa tìm kiếm hyperparameter. Ba seed của benchmark v2 có sau ở [RESULTS_MULTISEED.md](RESULTS_MULTISEED.md); benchmark v4 của báo cáo có ba seed, kết quả ở [`outputs/benchmark-v4-tables`](../outputs/benchmark-v4-tables). Corpus nhỏ, lấy từ các shard Wikipedia theo quy trình đã ghi; split theo nhóm không bảo đảm loại mọi gần trùng ngữ nghĩa.
- Mẫu sinh giữ đủ bốn prompt bằng greedy và sampling temperature 0,8 / top-k 40 / top-p 0,9; đây là minh họa định tính, không phải điểm đo độ đúng sự thật.
- Không dùng smoke/pilot thay cho benchmark. LSTM cuDNN không khớp resume ở pilot nên bị loại khỏi full training; các backend cuối đã đạt so sánh resume ở 20 bước, không phải kiểm chứng bitwise mọi điểm dừng trong toàn run.
- Mã nguồn, cấu hình và dữ liệu của benchmark được xác định bằng hash trong hồ sơ thí nghiệm.

Bằng chứng: outputs/member-c-5090/benchmark-summary.csv, comparison-v2.csv, experiment-lock.json, selection-lock.json và từng thư mục model. Checkpoint cùng log từng update đã lưu ngoài Git ở `runs/5090-v2`. Cả tám file best/last được xác minh SHA-256 sau chuyển; xem `outputs/member-c-5090/checkpoint-verification.json`.

Cấu hình, môi trường, summary, validation và test của từng mô hình dùng bản tại `outputs/multiseed-5090/<mô-hình>-seed42/`; chúng trùng byte với các bản sao seed 42 trước đây. Mẫu sinh, pilot và đường học riêng vẫn nằm trong `outputs/member-c-5090/`.
