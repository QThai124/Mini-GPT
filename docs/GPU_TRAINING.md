# Vận hành huấn luyện GPU

## Môi trường đã kiểm tra

RTX 5090 32GB, WSL2 Ubuntu, Python 3.12.3, PyTorch 2.10.0+cu128. Các thí nghiệm sử dụng cấu hình deterministic, TF32 tắt và hai CPU thread. Runtime thực tế được ghi trong checkpoint/pilot.

1. Kiểm tra GPU và tiến trình bằng `nvidia-smi`; không dừng công việc khác để lấy GPU.
2. Dùng môi trường riêng. Không cập nhật thư viện của một lượt đang chạy.
3. Kiểm checksum nguồn, dữ liệu, tokenizer, cấu hình và checkpoint khởi đầu.
4. Chạy pilot với cấu hình thực để so weights, optimizer, metric và validation giữa chạy liên tục và dừng/resume.
5. Chỉ chạy full training khi pilot đạt. Dùng thư mục riêng, lưu log và tiến trình.
6. Sau training, kiểm lại ngân sách thực, validation và toàn bộ bằng chứng trước khi chọn hoặc xuất mô hình.

LSTM CUDA cần backend đã được kiểm exact resume; không dùng cuDNN mặc định cho các checkpoint lịch sử đã khóa native CUDA. GPT BF16 dùng backend được ghi trong cấu hình. Không cam kết bitwise giữa CPU/GPU, thiết bị hoặc phiên bản thư viện khác nhau.

Khi kết nối SSH bị ngắt, tiến trình huấn luyện có thể vẫn hoạt động. Kiểm tiến trình và checkpoint trước khi chạy lại. Không mở hai trainer cùng ghi một run, không ghi đè nguồn frozen và không xóa log lỗi.

Thời gian trainer không bao gồm toàn bộ khâu chuẩn bị/chấm bên ngoài. Peak memory do PyTorch ghi không phải toàn bộ VRAM của hệ thống. Kiểm GPU rảnh trước chạy không chứng minh có khóa sử dụng GPU độc quyền trong suốt benchmark.

Xem [TRAINING_GUIDE.md](TRAINING_GUIDE.md), [RESULTS_5090.md](RESULTS_5090.md).
