# Kiểm tra tokenizer v1 và thống kê corpus

Đã nạp lại tokenizer v1 và kiểm tra giải mã trên **2.281 bài**. Tất cả khớp văn bản chuẩn hóa NFC/LF và 0 bài phát sinh ID dành riêng trong nội dung.

| Tập | Số bài | Byte UTF-8 của text | Token nội dung | Target dự kiến có EOS |
|---|---:|---:|---:|---:|
| train | 2.052 | 9.951.276 | 2.072.373 | 2.074.425 |
| val | 114 | 1.017.350 | 210.981 | 211.095 |
| test | 115 | 495.536 | 104.624 | 104.739 |
| **Tổng** | 2.281 | 11.464.162 | 2.387.978 | 2.390.259 |

Byte chỉ tính trường `text`. Token nội dung được đếm trước khi chèn token đặc biệt. Mỗi bài thêm một EOS làm target. BOS cung cấp ngữ cảnh đầu bài. Số target trên dùng để đối chiếu DataLoader ngày 3.

Đã thử thêm câu tiếng Việt có tên riêng và dấu câu, dấu Unicode dạng tách rời, xuống dòng CRLF và văn bản chứa các chuỗi `<bos>`, `<eos>`, `<pad>`. Mọi trường hợp đều giải mã khớp văn bản sau chuẩn hóa.

## Nạp tokenizer để mã hóa văn bản và prompt

Dùng `load_text_tokenizer` để xử lý các chuỗi như `<pad>` trong văn bản dưới dạng ký tự thông thường. Hàm đặt `encode_special_tokens=True` sau khi nạp vì cờ này thuộc cấu hình lúc chạy. Pipeline chủ động chèn ID BOS, EOS và PAD theo hợp đồng batch. [API Hugging Face Tokenizers](https://github.com/huggingface/tokenizers/blob/main/bindings/python/src/tokenizer.rs).

```python
from data.vi_tokenizer import load_text_tokenizer
tokenizer = load_text_tokenizer("outputs/ngay-2/tokenizer-v1/tokenizer.json")
ids = tokenizer.encode("Đà Nẵng có nắng.", add_special_tokens=False).ids
```

SHA-256 tokenizer `cecb0b65f3c13e737ec83526bae135cc877fd81b48bbd0034a352dc06a2a0b3e`. [Thống kê dạng JSON và ID của các ví dụ](thong-ke-corpus-v1.json).

Chạy lại từ thư mục dự án.

```powershell
.\.venv\Scripts\python.exe -B .\data\audit_vi_tokenizer.py
```
