# W2 — huấn luyện LSTM và kiểm tra validation

Thiết kế và thước đo đã khóa ngày 03/12/2026 được lưu tại
`W2_DESIGN.md` và `evaluate/luc_bat.py`. Manifest Kiều không bị sửa; trường
`pending` trong manifest là trạng thái lịch sử lúc đóng gói dữ liệu.
Kết quả huấn luyện và kiểm tra validation được lưu ở `outputs/w2-followup-20261203/`.

## Huấn luyện LSTM

`scripts/training/train_luc_bat.py` nạp strict trọng số LSTM-v2 đã kiểm SHA-256,
tạo optimizer mới và dùng shared `TrainConfig`/trainer. Không resume optimizer
của mô hình Wikipedia. Cả hash checkpoint tiền huấn luyện và hash tệp trọng số
thực tế được ghi riêng. 20 epoch, 1.640 update, 558.600 target/lượt;
val mỗi 41 update, token-weighted NLL, có EOS, bỏ padding.

Demo và pilot CPU dùng `.venv`. Huấn luyện LSTM dùng môi trường CUDA riêng.
PyTorch CUDA lấy từ index chính thức, chọn build CUDA 11.8 tương thích driver
hiện có; xem [hướng dẫn PyTorch](https://pytorch.org/get-started/previous-versions/)
và [tài liệu tương thích NVIDIA](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
Phiên bản thư viện được lưu cùng mỗi run; kết quả chưa được đối chiếu bitwise giữa các môi trường.

Môi trường này đã nhận RTX 2050 4 GB, BF16 khả dụng, PyTorch 2.7.1+cu118.
Pilot CUDA 41 update và lượt dừng ở bước 2 rồi resume tới 41 cho trọng số và
optimizer giống hệt. Dùng môi trường CUDA này cho LSTM W2. Bản Windows hiện
có không biên dịch Flash Attention: test GPT SDPA half/BF16 yêu cầu kernel đó
không chạy được. Môi trường CPU/demo và cấu hình GPT gốc vẫn được giữ nguyên.
Khi chạy test CUDA, đặt
`CUBLAS_WORKSPACE_CONFIG=:4096:8` trước lúc khởi tạo CUDA.

Script sweep của lượt W2 này, `scripts/training/luc_bat_lstm_sweep.py`, nằm trong [snapshot 90daa1b](https://github.com/QThai124/Mini-GPT/tree/90daa1be56f429d1fe7be9f5e39b5f03c620d9d6). Từ checkout đó, sau khi kích hoạt môi trường CUDA, chạy lệnh sau với thư mục kết quả mới:

```powershell
python -B -m scripts.training.luc_bat_lstm_sweep --run-root runs/w2/formal --output outputs/w2-validation-new/lstm-selection.json
```

Sweep chạy ba LR với seed 1201, chọn val NLL thấp nhất (chênh dưới 0,001 nat
thì lấy LR nhỏ), rồi chạy seed 1202 với LR đã chọn. Receipt lưu hash best.pt,
step/target tới checkpoint đó và cờ best ở cuối ngân sách. Không lấy last.pt
thay best.pt. Khi gián đoạn, chạy lại lệnh với cùng nguồn/runtime; trainer
kiểm tra checkpoint trước khi resume. Khi selection JSON đã tồn tại, không chạy
lại hoặc ghi đè. Không sửa mã nguồn giữa các run chính thức.

Pilot phải có `--pilot --stop-after-steps N` (N không quá 82). CPU pilot dùng
FP32 và được đánh dấu `w2_pilot_not_experiment`; không đưa vào chọn LR hoặc gate.

## Sinh validation

Dùng `scripts/analysis/luc_bat_generate.py` đã khóa với best.pt,
split val, cả sampling và greedy. Đặt `torch.set_num_threads(2)` khi gọi từ
Python để tránh quá nhiều CPU thread; không đổi bộ giải mã.

`scripts/analysis/luc_bat_ngram.py` gọi đúng `NGram.generate`: categorical từ phân phối
bigram k=20, alpha=0,1, che BOS/PAD, ba seed 2026–2028, tối đa 24 token mới.
Không áp temperature/top-k hoặc UTF-8 filter của nhánh neural lên n-gram;
đây là cách hiểu dòng categorical riêng của n-gram trong thiết kế, được ghi
rõ trong JSON kết quả để đối chiếu trước khi mở test.

## Điều kiện mở test và giới hạn kiểm chứng

Chờ đủ 4 run LSTM và 4 run GPT, hash checkpoint đã chọn, kết quả val và
decoder/metric đóng băng. Chỉ khi đó mới chạy một đợt test chung. Cờ
`--open-test` của script sinh là thao tác xác nhận thủ công, không tự kiểm tra
đủ tám run; người chạy phải đối chiếu các receipt. Không dùng kết quả pilot
hoặc tỷ lệ val để tuyên bố gate test đạt. Chỉ xuất demo GPT lục bát khi G1 đạt.

Metric được tái lập độc lập trên toàn bộ 157 khổ val. Đối chứng news-floor
chỉ được kiểm lại phép tổng hợp từ kết quả đã lưu. Việc tái lập từ tin gốc
cần tệp `outputs/continuation-news-v4b/splits/val.jsonl`; phép kiểm này chưa
được thực hiện.
