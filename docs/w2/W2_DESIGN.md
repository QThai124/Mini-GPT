# Thiết kế thí nghiệm W2 — sinh câu 8 lục bát (đã khóa 03/12/2026)

Tất cả giá trị dưới đây được cố định trước khi huấn luyện. Sau khi mở test, không chỉnh lại giá trị nào. Mọi phân tích làm thêm sau đó được ghi rõ là phân tích hậu kiểm.

## 1. Dữ liệu và thước đo

| Hạng mục | Giá trị |
|---|---|
| Dữ liệu | `datasets/luc-bat-20261202/prepared/` (manifest `luc-bat-kieu-20261202-v1`) |
| Số khổ | train 1.299, val 157, test 161 |
| Tokenizer | v2 `491bd90f…`, không huấn luyện lại |
| Mẫu huấn luyện | `<bos>` + câu 6 + `\n` + câu 8 + `<eos>`; context 128; khổ dài nhất 25 token nội dung |
| Thước đo | `evaluate/luc_bat.py`, commit `5b55295`. Không sửa sau khi khóa |
| Mức tham chiếu (câu thật) | val 93,0% đạt. Test chấm cùng lúc với các mô hình |

## 2. Các nhánh

| Nhánh | Khởi tạo | Huấn luyện | Người chạy |
|---|---|---|---|
| N-gram | k=20, α=0,1, chọn trên val (val PPL 166,28) | không | Thái |
| GPT-L v2 không tinh chỉnh | `artifacts/models/gpt-large-v2` (27,63 triệu tham số) | không | Trường |
| LSTM v2 tinh chỉnh | `artifacts/models/lstm-v2` (9,98 triệu tham số) | có | Thái |
| GPT-L v2 tinh chỉnh | `artifacts/models/gpt-large-v2` | có | Trường |

Tinh chỉnh chỉ nạp trọng số, dùng optimizer mới và ghi lại hash checkpoint gốc.

## 3. Huấn luyện (giống nhau cho LSTM và GPT, trừ LR)

| Tham số | Giá trị |
|---|---|
| Seed huấn luyện | 1201, 1202 |
| Batch | 16 khổ, `grad_accumulation` 1, 82 bước/epoch |
| Ngân sách target | 20 epoch × 27.930 = 558.600 target/lượt, 1.640 bước |
| Optimizer | AdamW, β = (0,9; 0,999), weight decay 0,01, clip 1,0 |
| Lịch LR | warmup 41 bước, cosine về 0,1 × LR |
| Độ chính xác | bf16, `deterministic` true, `allow_tf32` false |
| Padding | `dynamic_padding` true, `loss_reduction` token_mean |
| Dropout | giữ 0,1 theo cấu hình mô hình |

**Chọn LR:**
- Lưới GPT {3e-5; 1e-4; 3e-4}, lưới LSTM {3e-4; 1e-3; 3e-3}.
- Mỗi giá trị chạy với seed 1201. LR được chọn là LR cho val NLL tốt nhất. Nếu chênh dưới 0,001 nat thì lấy LR nhỏ hơn.
- Sau đó chạy seed 1202 với LR đã chọn. Mỗi họ có 4 lượt.

**Chọn checkpoint:**
- Đo val NLL (trung bình theo token, tính cả EOS, bỏ padding) sau mỗi 41 bước và ở bước cuối.
- Giữ checkpoint có val NLL nhỏ nhất; nếu bằng nhau thì lấy bước sớm hơn.
- Ghi số target đã học tới checkpoint đó.
- Nếu checkpoint tốt nhất rơi vào bước cuối thì ghi là ngân sách có thể chưa đủ, nhưng không kéo dài lượt chạy.

## 4. Sinh và chấm

| Hạng mục | Giá trị |
|---|---|
| Prompt | `<bos>` + câu 6 + `\n`. Token prompt khớp tiền tố của khổ đã mã hóa ở cả 157/157 khổ val |
| Câu 8 | Dòng không rỗng đầu tiên của phần sinh; dừng ở `<eos>` hoặc 24 token mới (câu 8 thật dài tối đa 15 token) |
| Bộ giải mã chính | temperature 0,8, top-k 40, top-p 1,0, không phạt lặp, `valid_utf8` true, không dùng KV cache |
| Seed sinh | 3 mẫu/prompt với seed 2026, 2027, 2028 |
| Bộ giải mã phụ | greedy, 1 mẫu/prompt; báo kèm, không dùng cho gate |
| N-gram | lấy mẫu categorical theo phân phối của n-gram, 3 seed như trên |
| Chép nguyên văn | `--training-lines` lấy đủ 2.598 dòng của train |

## 5. Chỉ số và gate

**Chỉ số chính:** tỷ lệ câu 8 đạt luật (`passed`) và không chép từ train. Lấy trung bình trên 3 mẫu × số prompt, rồi trung bình trên 2 seed huấn luyện.

Báo kèm:
- từng luật: độ dài, thanh, vần nghiêm, vần nới;
- tỷ lệ chép, số tiếng lỗi;
- PPL test (theo token BPE, có EOS);
- từng seed riêng.

**Gate**, chỉ tính trên test:
- **G1 — tinh chỉnh có ích:** chỉ số chính của GPT-L tinh chỉnh cao hơn GPT-L không tinh chỉnh. Cần đủ hai điều kiện:
  - khoảng tin cậy 95% của hiệu (bootstrap ghép cặp theo prompt, 10.000 lần lấy mẫu, seed 0) có cận dưới > 0;
  - cả hai seed đều cho hiệu dương.
- **G2 — GPT so với LSTM:** dùng cùng kiểm định. Chỉ kết luận GPT tốt hơn hoặc kém hơn khi khoảng tin cậy không chứa 0 và hai seed cùng chiều. Ngược lại, ghi là không phân biệt được.
- **G3 — PPL:** so PPL test của GPT tinh chỉnh với LSTM tinh chỉnh và n-gram. Đây là số báo cáo, không có ngưỡng.
- Chỉ xuất bundle demo `gpt-luc-bat` khi G1 đạt.
- Kết quả không đạt vẫn ghi vào báo cáo.

## 6. Thời điểm mở test

Test chỉ được mở khi đủ ba điều kiện:
1. đã chạy xong cả 8 lượt và ghi hash các checkpoint đã chọn;
2. bộ giải mã và thước đo đã khóa;
3. đã ghi xong kết quả val.

Chạy test một lần cho mọi nhánh, gồm cả việc chấm câu thật của test để làm mức tham chiếu, rồi lưu toàn bộ kết quả.

## 7. Còn phải chuẩn bị trước khi chạy

- **GPT:** `scripts/train_quality.py` đã hỗ trợ nạp trọng số GPT. Cần kiểm script đọc được manifest Kiều bằng một lượt chạy ngắn (`--stop-after-steps`), không tính lượt này vào kết quả.
- **LSTM:** `train_quality.py` chỉ hỗ trợ GPT. Cần một đường nạp trọng số LSTM dùng cùng `TrainConfig`, cùng lịch LR và cùng cách chọn checkpoint.
- **Sinh và chấm:** cần một script chạy theo bảng mục 4. Script ghi ra JSON gồm `prompt` và `continuation`, sau đó chấm bằng `evaluate.luc_bat`.
