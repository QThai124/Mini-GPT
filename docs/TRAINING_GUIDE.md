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

## Instruction tuning

`scripts.training.train_instruction` khởi tạo từ trọng số GPT của dự án, tính loss trên token đáp án và EOS, mask phần câu hỏi. Cấu hình trong `configs/experiments/instruction_wiki_v4.json` mô tả thí nghiệm instruction trên base Wikipedia v4. Kiểm các tùy chọn bằng `python -m scripts.training.train_instruction --help` trước khi thiết lập run mới.

Warmstart dùng optimizer, RNG và lịch learning rate mới; không gọi đó là exact resume. Chuyển tokenizer hoặc tăng context chỉ được thực hiện bằng đường khởi tạo có kiểm tra tương ứng. Mọi đổi nguồn/config sau khi khóa run cần một thí nghiệm riêng; snapshot của lượt trước được giữ nguyên.

## Đánh giá

Tổng NLL và tổng số target hợp lệ phải được cộng trên toàn tập rồi mới tính perplexity. Không so trực tiếp perplexity giữa tokenizer/corpus khác nhau. Chọn checkpoint bằng validation; chỉ mở test sau khi khóa lựa chọn. `scripts.analysis.evaluate_instruction` yêu cầu selection lock khi chấm test.

Điểm trùng từ không thay thế kiểm tra tính đúng của đáp án. Giữ cả đầu ra lỗi, kiểm câu hỏi đảo vai trò, thiếu thông tin và dữ liệu ngoài phạm vi. Báo riêng số bước, token, thời gian, nguồn và giới hạn của từng phép đo.

`scripts.export_model` tạo bundle suy luận gồm weights/tokenizer/manifest; bundle không có optimizer và không dùng để resume. Git không chứa các bundle này. Kết quả benchmark và điều kiện so sánh nằm trong [RESULTS_MULTISEED.md](RESULTS_MULTISEED.md).
