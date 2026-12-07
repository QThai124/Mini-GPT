# Cài đặt và chạy Mini-GPT

## Cài trên Windows

1. Giải nén gói sản phẩm vào thư mục có quyền ghi. Gói môn học cần năm bundle: `lstm-v2`, `gpt-small-v2`, `gpt-medium-v2`, `gpt-large-v2`, `gpt-quality-v3`, đặt trong `artifacts/models/`.
2. Cài Python 3.12 hoặc 3.13 có Tcl/Tk. Mở PowerShell tại thư mục gốc và chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_cpu.ps1
```

Tùy chọn trên chỉ áp dụng cho tiến trình cài đặt, không đổi chính sách hệ thống. Cần mạng để tải thư viện; suy luận chạy cục bộ. Nếu không được chạy script, dùng các lệnh trong [ENVIRONMENT.md](docs/ENVIRONMENT.md).

Trình cài ưu tiên Python Launcher để tránh chọn nhầm MSYS Python. Có thể chỉ định Python bằng `-PythonExecutable "C:\duong-dan\python.exe"`. Nếu môi trường `.venv` không tương thích, trình cài báo lỗi thay vì ghi đè.

## Viết tiếp văn bản

Mở `RUN_COURSE_DEMO.cmd`. Nhập đoạn mở đầu, chọn mô hình và cách sinh rồi bấm **Viết tiếp**. Có thể đổi số token mới, temperature và seed, dừng sinh, sao chép hoặc lưu kết quả. Xem [DEMO.md](docs/DEMO.md) để chạy từ dòng lệnh và so sánh các cách lấy mẫu.

V2 dùng context 128 token; v3 dùng 256. Prompt quá dài được cắt theo cửa sổ cuối và có thông báo. Chế độ ít lặp thay đổi phân phối lấy mẫu, không thay trọng số hoặc PPL benchmark. Văn bản sinh vẫn có thể sai, lạc chủ đề hoặc thiếu mạch lạc.

Kết quả lưu trong `results/` gồm prompt, token, cấu hình và hash mô hình. Ứng dụng chỉ lưu khi bấm lưu; không gửi prompt ra mạng. Mỗi bundle được kiểm SHA-256 khi nạp. Nếu checksum sai, lấy lại gói đúng hoặc xuất lại từ checkpoint gốc; không sửa hash để bỏ qua lỗi.

```powershell
.\.venv\Scripts\python.exe -m scripts.doctor --require-models --require-gui
.\.venv\Scripts\python.exe -m scripts.demo_gui --course
```

Trên Linux không có màn hình, dùng `python -m scripts.demo`; Tkinter chỉ cần cho GUI. Không cần API key hoặc tài khoản dịch vụ để suy luận.

## Báo cáo và kiểm chứng

[Báo cáo](report/README.md) mô tả kiến trúc, dữ liệu, kết quả và giới hạn. [COURSE_TECHNICAL.md](docs/COURSE_TECHNICAL.md) hướng dẫn tính lại bảng, kiểm mẫu sinh và chấm validation từ bundle. Gói demo không chứa optimizer; để tiếp tục huấn luyện cần checkpoint đầy đủ và môi trường phù hợp theo [TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).

Ứng dụng chung `RUN_DEMO.cmd` hỗ trợ thêm bundle instruction v4 và kho tra cứu khi đã cài riêng. Nếu có bundle `gpt-wiki-v4` trong `artifacts/models/`, ứng dụng chung và CLI `scripts.demo` dùng nó để viết tiếp thay cho `gpt-quality-v3` ([MODEL_CARD.md](docs/MODEL_CARD.md)). Gói môn học chỉ cần năm mô hình viết tiếp; đọc [RESULTS_V4.md](docs/RESULTS_V4.md) và [REFERENCE_SEARCH.md](docs/REFERENCE_SEARCH.md) nếu dùng các phần mở rộng.
