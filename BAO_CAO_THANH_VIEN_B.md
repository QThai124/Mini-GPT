# Kết quả thực hiện - Thành viên B

## Mô hình đã cài đặt

- **LSTM baseline:** token embedding 256 chiều, LSTM hai tầng với hidden size 512, dropout 0,1 giữa các tầng và linear head dự đoán token kế tiếp. Mỗi lần `forward` khởi tạo trạng thái mới cho cửa sổ độc lập. Cấu hình `configs/lstm_v1.json` có 9.977.856 tham số.
- **Mini-GPT:** token embedding và positional embedding học được; bốn decoder block gồm pre-LayerNorm, multi-head causal self-attention, residual và feed-forward GELU. Mỗi block có sáu head, embedding 384 chiều, feed-forward 1536 chiều, dropout 0,1. Linear head đầu ra không dùng chung trọng số với token embedding. Context tối đa 128, vocab 8192. Cấu hình `configs/gpt_v1.json` có 13.439.232 tham số.
- **Giao diện chung:** `model(input_ids)` nhận tensor `torch.long` dạng `[B,T]` và trả logits `[B,T,8192]`. `models/factory.py` khởi tạo model từ cấu hình JSON. Target đã dịch một token và dùng `-100` ở vị trí đệm.

## Kết quả kiểm thử

| Kiểm tra | Kết quả |
|---|---|
| Bộ kiểm thử `python -B -m unittest discover -s tests -v` | 7/7 test đạt: shape, causal mask, padding bên phải, backward, loss giảm trên batch nhỏ và lưu/nạp `state_dict`. |
| Batch v1 của nhóm (`outputs/ngay-3/batch-v1.json`) | LSTM và GPT trả logits `[2,128,8192]`; 131 target hợp lệ; loss hữu hạn. Gradient của attention GPT hữu hạn. |
| LSTM trên batch nhỏ tự tạo | Loss giảm sau 12 bước Adam; dùng để xác nhận luồng học. |
| GPT trên một batch v1 | Với seed 42 và AdamW `lr=0.001`, loss giảm từ 9,260110 xuống 0,952 sau 8 bước. Đây là kiểm tra overfit một batch, không phải perplexity trên validation/test. |

## Mã nguồn và cấu hình

- `models/lstm.py`: LSTM baseline.
- `models/gpt.py`: causal attention, decoder blocks và mini-GPT.
- `models/factory.py`: khởi tạo model từ cấu hình.
- `configs/lstm_v1.json`, `configs/gpt_v1.json`: cấu hình cố định.
- `tests/test_lstm.py`, `tests/test_gpt.py`, `tests/test_model_handoff.py`: kiểm thử model và lưu/nạp.
