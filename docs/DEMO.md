# Demo viết tiếp văn bản — Nhóm 14

Đề tài 9: mô hình ngôn ngữ tiếng Việt với bigram, LSTM và GPT decoder-only. Nguyễn Đức Mạnh (24022394) phụ trách dữ liệu, tokenizer và baseline; Tống Quang Thái (24022450) phụ trách kiến trúc LSTM/GPT; Nguyễn Thiên Trường (24022480) phụ trách trainer, đánh giá, thí nghiệm và tích hợp. Tỉ lệ đóng góp dự kiến: mỗi người 1/3.

## Giao diện

Cài môi trường theo [START_HERE.md](../START_HERE.md), rồi mở `RUN_COURSE_DEMO.cmd` hoặc:

```powershell
.venv\Scripts\python.exe -m scripts.demo_gui --course
```

Chọn LSTM, GPT-S/M/L v2 hoặc GPT-L v3; nhập đoạn mở đầu và bấm **Viết tiếp**. V3 tiếp tục học từ GPT-L tự huấn luyện của nhóm. GUI cho đổi mô hình, cách sinh, số token mới, seed và temperature. Chế độ ít lặp cố định top-k=40, top-p=0.9; CLI cho đặt đầy đủ tham số.

## Chạy dòng lệnh

```powershell
.venv\Scripts\python.exe -m scripts.demo --bundle artifacts/models/gpt-quality-v3 --prompt "Trong tương lai" --tokens 48 --temperature 0.8 --top-k 40 --top-p 0.9 --seed 42 --output results/course-v3.json
.venv\Scripts\python.exe -m scripts.demo --bundle artifacts/models/gpt-large-v2 --prompt "Trong tương lai" --tokens 48 --greedy --raw --output results/course-v2-greedy.json
```

`--raw` tắt ràng buộc giảm lặp/UTF-8 của demo. Logits tại mỗi vị trí gồm 8.192 giá trị; softmax tạo phân phối xác suất rồi greedy hoặc sampling chọn token tiếp theo. Temperature, top-k/top-p và giảm lặp ảnh hưởng văn bản sinh, không thay NLL/PPL đã đo bằng teacher forcing.

Kết quả JSON giữ prompt, tham số, token sinh và hash mô hình. Dùng cùng prompt, seed, độ dài và cấu hình khi đối chiếu. Không chỉ giữ các mẫu đẹp: mô hình còn sai kiến thức, chuyển chủ đề và lặp.

## Tái tạo kết quả

```powershell
.venv\Scripts\python.exe -m scripts.doctor --require-models --require-gui
.venv\Scripts\python.exe -m scripts.reproduce_course_tables --output results/course-tables-new
```

Bảng được tính lại từ 12 hồ sơ đã lưu, kiểm dữ liệu, số target, ngân sách, lựa chọn checkpoint và NLL/PPL. Lệnh này không chạy lại huấn luyện. [COURSE_TECHNICAL.md](COURSE_TECHNICAL.md) hướng dẫn kiểm validation từ năm bundle và tái tạo biểu đồ.

[Báo cáo](../report/README.md), [benchmark nhiều seed](RESULTS_MULTISEED.md), [dữ liệu](GROUPED_SPLIT.md) và [sampling](SAMPLING_STUDY.md) trình bày kết quả, điều kiện so sánh và giới hạn. Weights/corpus lớn được phân phối riêng; một bản clone mã nguồn không có sẵn đầy đủ mô hình.
