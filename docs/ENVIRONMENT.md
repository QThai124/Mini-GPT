# Môi trường chạy và tái lập

## Demo / kiểm thử CPU

Đã kiểm thử Windows, Python 3.13.7, PyTorch 2.10.0+cpu, NumPy 2.3.3, tokenizers 0.23.3, Tk 8.6. Dùng môi trường riêng, không cài đè thư viện CUDA đang phục vụ huấn luyện.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.doctor --require-models
.\.venv\Scripts\python.exe -m scripts.demo_gui
```

Python hỗ trợ: 3.12–3.13; môi trường thực tế đã kiểm thử ghi trong hồ sơ nghiệm thu. CLI cũng chạy trên Linux có đủ dependencies; giao diện cần Tk và màn hình. `requirements-report.txt` chỉ dành dựng biểu đồ và xem log huấn luyện; không cần để demo. Báo cáo LaTeX lịch sử cần XeLaTeX và style ACL đi kèm, không nằm trong dependency suy luận.

## Benchmark CUDA lịch sử

RTX 5090, WSL2 Ubuntu 24, driver 595.76, Python 3.12.3, PyTorch 2.10.0+cu128, CUDA 12.8, cuDNN 91002, NumPy 2.5.4, tokenizers 0.23.3. Hai CPU thread, deterministic algorithms, TF32 tắt, CUBLAS_WORKSPACE_CONFIG=:4096:8. LSTM dùng native CUDA, cuDNN tắt; GPT cuDNN bật. Xem `outputs/member-c-5090/environment.json` và từng run.

Không cam kết bitwise giữa CPU/CUDA, phiên bản thư viện, loại GPU hoặc số thread khác nhau. Pilot đã kiểm tra dừng 8/resume 20 update; không diễn giải thành chứng minh mọi điểm ngắt của full run.

## Nguồn mới và checkpoint cũ

Các benchmark 42/43/44 dùng snapshot nguồn đóng băng trước cải thiện sản phẩm, hash `25a02812a5ca667c1c0b1eff8f2b43f4ecb1ba988c66d3b66d4e5d13922e606f`. Bản mới ghi checkpoint format 2 và kiểm tra runtime chi tiết hơn. Nó **từ chối resume checkpoint format 1**, nhưng vẫn nạp được để chấm, sinh và xuất gói suy luận. Muốn tiếp tục run lịch sử phải dùng snapshot đó và môi trường CUDA ở mục trên.

Với thí nghiệm mới, trainer tự khóa backend qua config `deterministic`, `allow_tf32`, `cudnn_enabled`; LSTM CUDA từ chối cuDNN do pilot không đạt exact resume. Không đổi nguồn/config/runtime giữa hai đoạn resume. Log dở, thiếu bước hoặc lệch checkpoint phải được giữ nguyên và resume sang thư mục mới.


## V3 và kho tham khảo

V3 dùng cùng môi trường CUDA ở trên, nguồn frozen SHA256 `c3715b77896072a6548ec0260bb8b2ae2006b8d2972634fefb0734e26ad1210b`. Dùng môi trường data riêng với pyarrow 21 để chuẩn bị bốn shard, không cài đè môi trường huấn luyện. Mã sản phẩm lúc đó đạt 51 unit test trên Windows Python 3.13.7 và Linux Python 3.12.3; mã hiện hành có 506 unit test (`python -m unittest discover -s tests`), 4 test cần CUDA được bỏ qua khi không có GPU. Xem [outputs/quality-v3/linux-tests.json](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/quality-v3/linux-tests.json) và hồ sơ nghiệm thu bản sạch.

Kho tra cứu dùng SQLite FTS5 có trong Python đã kiểm thử, không cần dịch vụ ngoài. Lần nạp kiểm hash các tệp của kho, tổng khoảng 1,4 GB với `wiki-reference-v8`; tránh đặt kho trên ổ mạng chậm. Gói chạy trên CPU, không bắt buộc GPU. Thư mục cài phải có quyền ghi nếu muốn lưu kết quả.

Báo cáo dựng bằng XeLaTeX theo `report/README.md`. `requirements-report.txt` chỉ cần khi dựng lại hình (matplotlib) hoặc đọc log TensorBoard; chạy demo không cần các thư viện này. Trình dựng PDF v3 và trình đóng gói các bản phát hành cũ nằm trong [snapshot edcca8e](https://github.com/QThai124/Mini-GPT/tree/edcca8e4e32c4e9dd7a6cb1a301bcdcb42dcc165/scripts/packaging). Gói sản phẩm hiện hành dùng `python -m scripts.packaging.build_course_package --output dist/course-new`.


## Báo cáo v4 — 16/11/2026

Biểu đồ v4 đã dựng bằng matplotlib 3.11.2 trên Python 3.13.7, NumPy 2.3.3, torch 2.10.0+cpu. Matplotlib là thư viện báo cáo tùy chọn, không cần cho inference; đặt MPLCONFIGDIR tại runs/report-cache khi dựng biểu đồ. Không thay môi trường CUDA frozen (Python 3.12.3, torch 2.10.0+cu128, CUDA 12.8, NumPy 2.5.4). Runtime từng run nằm trong checkpoint/pilot/evidence. Các gói CPU và CUDA khác nhau đã được kiểm bằng suite tương ứng; không gọi đây là môi trường bitwise giống nhau giữa hai hệ điều hành.


Trong hồ sơ phân phối, đường dẫn checkpoint được ghi tương đối với gốc dự án; tên trình thông dịch được ghi là `python`. Việc chuẩn hóa đường dẫn không thay số đo, cấu hình hay SHA-256 của dữ liệu và trọng số. Checksum trong chỉ mục bằng chứng mô tả các tệp được phân phối.
