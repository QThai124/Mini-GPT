# Kết quả ba seed trên RTX 5090

Seed 42, 43, 44; mỗi run 10 epoch, 5.630 update và 21.470.230 target. Checkpoint chọn bằng validation; mọi test đủ 123.408 target. Không chọn seed tốt nhất theo test. SD mẫu dùng mẫu số n−1; n=3 nhỏ, không kết luận ý nghĩa thống kê.

| Model | Test NLL (mean ± SD) | Test PPL (mean ± SD) | Phút trainer (mean ± SD) |
|---|---:|---:|---:|
| LSTM | 4.6580 ± 0.0188 | 105.442 ± 1.984 | 15.42 ± 0.09 |
| GPT-S | 4.5584 ± 0.0093 | 95.432 ± 0.889 | 1.90 ± 0.01 |
| GPT-M | 4.4661 ± 0.0111 | 87.021 ± 0.969 | 3.37 ± 0.02 |
| GPT-L | 4.4501 ± 0.0109 | 85.635 ± 0.936 | 4.81 ± 0.01 |

PPL mean là trung bình PPL của từng run, không phải exp(trung bình NLL). Bigram cố định: 200,5094; không nhân thành ba seed giả. GPT-L có PPL trung bình thấp nhất trong tập cấu hình đã đo; GPT-M/L sát nhau, không suy ra quy luật scaling hay lợi thế tổng quát từ ba seed. Thời gian LSTM bị ảnh hưởng lựa chọn native CUDA để đạt resume, không đại diện tốc độ LSTM cuDNN tối ưu.

## Từng run

| Model | Seed | Best step | Val NLL | Test PPL |
|---|---:|---:|---:|---:|
| LSTM | 42 | 5600 | 4.401792 | 104.983849 |
| GPT-S | 42 | 5600 | 4.287984 | 96.259690 |
| GPT-M | 42 | 5600 | 4.159912 | 86.219747 |
| GPT-L | 42 | 5000 | 4.148440 | 85.070335 |
| LSTM | 43 | 5630 | 4.426835 | 107.614502 |
| GPT-S | 43 | 5600 | 4.280246 | 95.545061 |
| GPT-M | 43 | 5630 | 4.192835 | 88.097409 |
| GPT-L | 43 | 5000 | 4.158995 | 86.715919 |
| LSTM | 44 | 5600 | 4.367563 | 103.727229 |
| GPT-S | 44 | 5630 | 4.267004 | 94.492096 |
| GPT-M | 44 | 5630 | 4.164894 | 86.744627 |
| GPT-L | 44 | 5067 | 4.136539 | 85.119034 |

Toàn bộ 24 checkpoint best/last đã kiểm tra SHA-256; hash best khớp validation/test. Nguồn benchmark đóng băng riêng với mã demo/runtime mới. Các số đo là huấn luyện thật, không phải pilot. Không thay siêu tham số sau khi xem test seed42; seed43/44 là phép lặp thiết kế cố định đã khóa trước khi chạy.
