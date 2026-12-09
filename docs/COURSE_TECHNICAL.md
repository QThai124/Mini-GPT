# Kiểm chứng kỹ thuật — Nhóm 14, đề tài 9

Ngày 29/11/2026. Phạm vi là mô hình ngôn ngữ tự huấn luyện, baseline, đánh giá, demo và tái lập kết quả. Không dùng tra cứu để thay đầu ra mô hình.

## Bằng chứng chính

- 12 run, bốn kiến trúc, ba seed: kiểm 67.560 update lịch sử, mỗi run 21.470.230 target. Đối chiếu cấu hình, provenance, checkpoint tốt nhất, validation cuối và công thức NLL/PPL. Scaling và đường validation tổng hợp ba seed với SD mẫu.
- Năm bundle được chấm lại toàn validation bằng CPU FP32. Bốn bundle v2 có 119.909 target mỗi mô hình; v3 có 644.994 target. Tất cả khớp điểm lưu trong ngưỡng NLL tuyệt đối 1e-5; sai lệch lớn nhất 1.820663e-6. Không mở lại test.
- Khảo sát cân bằng: 5 LM × 7 profile × 12 prompt + 12 bigram = 432 mẫu. Cùng context 128, 48 token tối đa và seed theo prompt. Top-k/top-p dùng cùng temperature 1; lưu cả kết quả xấu và thiết kế trước khi sinh.
- Tập đọc 24 mẫu cố định có rubric ngữ pháp/liên hệ prompt/mạch lạc. Đây là phiếu đọc định tính, chưa phải nhãn độc lập. Không mẫu nào được đánh giá liên hệ prompt mức 2. Ít lặp không tương đương nội dung tốt.
- Năm weights có hash khác nhau; greedy token đầu khớp phép forward trực tiếp; đổi phần đầu prompt cùng hậu tố làm logits đổi. Kiểm tra này không chứng minh hiểu ngữ nghĩa.
- 1.419/2.031 bài train v2 chứa nguyên cụm “là một loài”, so với 883/22.043 bài v3. Đây là đếm chuỗi, không phải phân loại chủ đề hoặc bằng chứng nhân quả. V3 vẫn lạc chủ đề.

## Tái lập từ gói giải nén

Chạy từ gốc gói. Dùng Python đã cài theo `START_HERE.md`; các thư mục đích phải chưa tồn tại.

```powershell
python -m scripts.packaging.verify_release --root .
python -m unittest discover -s tests -v
python -m scripts.analysis.reproduce_course_tables --output results/tables-new
python -m scripts.analysis.verify_course_decoding outputs/course-decoding-balanced-20261129
python -m scripts.analysis.verify_course_models --reference-dir outputs/course-bundle-validation-20261129/expected --output results/validation-new
```

Lệnh cuối chạy chấm validation thực trên CPU, có thể mất vài phút. Nó kiểm weights/data trước khi so điểm với hồ sơ; không chỉ đọc bảng đã lưu. Gói có validation v3 và manifest tương ứng, không có toàn bộ train/test v3 hoặc checkpoint optimizer lịch sử.

Để dựng lại biểu đồ từ log nén đã đóng gói:

```powershell
python -m pip install -r requirements-report.txt
python -m scripts.analysis.course_training_analysis --log-snapshot-dir outputs/course-training-analysis-20261129-r2/historical-logs --output results/training-analysis-new
```

Biểu đồ lấy mean và SD mẫu của ba seed. Trục đường học là optimizer update: số target tích lũy tại cùng update có thể khác theo thứ tự shuffle, dù ngân sách cuối bằng nhau. Các log gốc nằm dưới `historical-logs`, có cấu hình và hash trong `log-verification.json`.

Xem TensorBoard đã xuất:

```powershell
python -m tensorboard.main --logdir outputs/course-training-analysis-20261129-r2/tensorboard --host 127.0.0.1 --port 6006
```

Mở `http://127.0.0.1:6006` trên cùng máy. Event được xuất lại từ JSONL và đọc ngược kiểm đủ 5.630 điểm train/run. Thời gian event là lúc xuất ngày 29/11, không phải thời gian chạy lịch sử hoặc bằng chứng đã chia sẻ. Có thể thêm `--tensorboard` vào lệnh tái tạo để xuất bản mới. Không cần TensorBoard cho demo suy luận.

## Tệp bằng chứng

- `outputs/course-training-analysis-20261129-r2`: bảng, hình, log nén và TensorBoard.
- `outputs/course-decoding-balanced-20261129`: thiết kế, bảng tổng hợp 432 mẫu, metric, phiếu đọc và chẩn đoán dữ liệu/model. Các mẫu riêng nằm trong `samples.tar.gz`; lệnh kiểm đọc trực tiếp gói nén và đối chiếu checksum gốc.
- `outputs/course-bundle-validation-20261129`: điểm validation chấm mới, tham chiếu và kiểm tra năm bundle.

Không quảng bá demo này như chatbot đáng tin cậy. Kết quả kỹ thuật xác nhận mô hình và pipeline hoạt động đúng trong phạm vi đã kiểm; chất lượng văn bản vẫn là hạn chế được giữ nguyên trong báo cáo.

## Cài mới đã kiểm

R4 đã cài môi trường Windows/Python 3.13.7 riêng, PyTorch 2.10.0+cpu, numpy 2.3.3, tokenizers 0.23.3; pip check đạt. Trong môi trường mới: 150 tests đạt/4 CUDA bỏ qua, Tk worker với model thật qua sinh/dừng/lưu/đầu vào sai/phục hồi lỗi. Trình cài đã sửa lỗi chọn MSYS Python trong PATH và kiểm không ghi đè môi trường không tương thích. Chưa kiểm thao tác trực quan trên máy trình bày.
