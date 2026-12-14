# Cài đặt và chạy Mini-GPT

## Cài trên Windows

1. Giải nén gói sản phẩm vào thư mục có quyền ghi. Mỗi bundle mô hình nằm trong `artifacts/models/<tên-mô-hình>/`. Ứng dụng dùng `gpt-wiki-v5` cùng kho tra cứu `artifacts/knowledge/wiki-reference-v8`; nếu gói không có bundle này thì dùng `gpt-wiki-v4`, rồi `gpt-quality-v3`, rồi `gpt-large-v2`. Nếu lấy mã bằng `git clone`, repository không có trọng số. Tải `Mini-GPT-gpt-wiki-v5-assets-20261214.zip` từ [release `assets-gpt-wiki-v5-20261214`](https://github.com/QThai124/Mini-GPT/releases/tag/assets-gpt-wiki-v5-20261214) vào thư mục gốc repository, kiểm bằng `Get-FileHash` (SHA-256 phải là `442c85e3a3fc8c6689e9e8ef5e690f23e8618dc9e5ef3fa3b7de86b0956fc5e8`) rồi giải nén tại chỗ bằng `Expand-Archive -Path .\Mini-GPT-gpt-wiki-v5-assets-20261214.zip -DestinationPath .`. Gói chứa `gpt-wiki-v5` và `wiki-reference-v8`. [Release `assets-gpt-wiki-v4-20261208`](https://github.com/QThai124/Mini-GPT/releases/tag/assets-gpt-wiki-v4-20261208) chứa mô hình trước, `gpt-wiki-v4`, và kho trước, `wiki-reference-v3-alias`; ứng dụng chạy được với chúng, nhưng thiếu mô hình bám đoạn văn và các bảng tên của kho mới ([DEMO.md](docs/DEMO.md#khi-thiếu-mô-hình-hoặc-kho-hiện-hành)).
2. Cài Python 3.12 hoặc 3.13 có Tcl/Tk. Mở PowerShell tại thư mục gốc và chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_cpu.ps1
```

Tùy chọn trên chỉ áp dụng cho tiến trình cài đặt, không đổi chính sách hệ thống. Cần mạng để tải thư viện; suy luận chạy cục bộ. Nếu không được chạy script, dùng các lệnh trong [ENVIRONMENT.md](docs/ENVIRONMENT.md).

Trình cài ưu tiên Python Launcher để tránh chọn nhầm MSYS Python. Có thể chỉ định Python bằng `-PythonExecutable "C:\duong-dan\python.exe"`. Nếu môi trường `.venv` không tương thích, trình cài báo lỗi thay vì ghi đè.

## Viết tiếp văn bản

Mở `RUN_DEMO.cmd`. Ứng dụng làm một việc là viết tiếp văn bản bằng `gpt-wiki-v5`. Nhập đoạn mở đầu rồi bấm **Viết tiếp**. Có thể đổi độ dài tối đa, chọn dừng ở cuối câu, dừng sinh, sao chép hoặc lưu kết quả. Cách sinh cố định và không lấy mẫu, nên cùng đoạn mở đầu cho cùng văn bản. Nếu gói có kho tra cứu `artifacts/knowledge/wiki-reference-v8` (khoảng 1,3 GB), ứng dụng tìm bài Wikipedia của chủ thể và đặt đoạn đầu bài, hoặc một câu của bài, trước đoạn mở đầu; thanh trạng thái ghi tên bài và phần đã dùng. Không có kho, hoặc không tìm được bài, thì mô hình tự viết. Xem [DEMO.md](docs/DEMO.md) để biết cách sinh, cách tra bài và cách chạy từ dòng lệnh.

V2 dùng context 128 token; v3, `gpt-wiki-v4` và `gpt-wiki-v5` dùng 256. Prompt quá dài được cắt theo cửa sổ cuối và có thông báo. Các luật giải mã chỉ đổi cách chọn token khi sinh, không thay trọng số hoặc PPL benchmark. Văn bản sinh vẫn có thể sai, lạc chủ đề hoặc thiếu mạch lạc.

Kết quả lưu trong `results/` gồm prompt, token, cấu hình và hash mô hình. Ứng dụng chỉ lưu khi bấm lưu; không gửi prompt ra mạng. Mỗi bundle được kiểm SHA-256 khi nạp. Nếu checksum sai, lấy lại gói đúng hoặc xuất lại từ checkpoint gốc; không sửa hash để bỏ qua lỗi.

```powershell
.\.venv\Scripts\python.exe -m scripts.doctor --require-models --require-gui
.\.venv\Scripts\python.exe -m scripts.demo_gui
```

Trên Linux không có màn hình, dùng `python -m scripts.demo`; Tkinter chỉ cần cho GUI. Không cần API key hoặc tài khoản dịch vụ để suy luận.

## Báo cáo và kiểm chứng

[Báo cáo](report/README.md) mô tả kiến trúc, dữ liệu, kết quả và giới hạn. [COURSE_TECHNICAL.md](docs/COURSE_TECHNICAL.md) hướng dẫn tính lại bảng, kiểm mẫu sinh và chấm validation từ bundle. Gói demo không chứa optimizer; để tiếp tục huấn luyện cần checkpoint đầy đủ và môi trường phù hợp theo [TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).

Tra cứu đoạn Wikipedia nguyên văn để đối chiếu câu sinh là công cụ dòng lệnh `scripts.ask` ([REFERENCE_SEARCH.md](docs/REFERENCE_SEARCH.md)); kiểm kho bằng `scripts.doctor --require-knowledge`. `gpt-wiki-v5` và `gpt-wiki-v4` được mô tả trong [MODEL_CARD.md](docs/MODEL_CARD.md). Bundle hỏi đáp (`gpt-instruction-v4`, `gpt-instruction-v5`) không hiện trong ứng dụng; nếu cần thử, dùng CLI `scripts.answer` ([RESULTS_INSTRUCTION_V5.md](docs/RESULTS_INSTRUCTION_V5.md)).
