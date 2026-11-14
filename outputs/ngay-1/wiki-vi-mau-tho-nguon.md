# Mẫu thô Wikipedia tiếng Việt

- Nguồn gồm `wikimedia/wikipedia`, cấu hình `20231101.vi`, split `train` của kho nguồn.
- Revision đã ghim là [`859a94672c6c0a0cfd1c19c5506d02e0e4604cda`](https://huggingface.co/datasets/wikimedia/wikipedia/commit/859a94672c6c0a0cfd1c19c5506d02e0e4604cda).
- Tệp nguồn là [`20231101.vi/train-00000-of-00004.parquet`](https://huggingface.co/datasets/wikimedia/wikipedia/blob/859a94672c6c0a0cfd1c19c5506d02e0e4604cda/20231101.vi/train-00000-of-00004.parquet).
- Tệp mẫu `wiki-vi-mau-tho.jsonl` chứa 30 bài và 2,122,303 byte UTF-8.
- SHA-256 của tệp mẫu là `8e73b94489f5d9072f27a88d445cf519ad99e2a0d58a8109319d22b1372c28e6`.
- Các trường gồm `id`, `url`, `title`, `text`. Nội dung `text` giữ nguyên từ Parquet. URL từng bài dùng để truy nguồn và ghi công.
- Dataset card ghi CC BY-SA 3.0 và GFDL. [Thông tin bộ dữ liệu](https://huggingface.co/datasets/wikimedia/wikipedia).

Duyệt 512 bản ghi đầu của shard đầu tiên và lấy 10 bài đầu khớp mỗi nhóm theo thứ tự bên dưới. Một ID chỉ xuất hiện một lần. Đây là mẫu có chủ đích để kiểm tra pipeline. Nhãn `train` bên trên là nhãn của kho nguồn. Việc chia tập cho dự án sẽ thực hiện ở ngày 2.

| Nhóm dùng để chọn | Số bài | Khoảng ký tự | Ví dụ để mở kiểm tra |
|---|---:|---:|---|
| Bài ngắn (≤ 2.000 ký tự) | 10 | 842–1,975 | [Internet Society](https://vi.wikipedia.org/wiki/Internet%20Society) (ID `4`) |
| Bài dài (≥ 10.000 ký tự) | 10 | 16,858–154,886 | [Tiếng Việt](https://vi.wikipedia.org/wiki/Ti%E1%BA%BFng%20Vi%E1%BB%87t) (ID `13`) |
| Bài có dấu hiệu markup | 10 | 28,359–274,480 | [Quang Trung](https://vi.wikipedia.org/wiki/Quang%20Trung) (ID `116`) |

Kiểm tra trên toàn mẫu phát hiện 12/30 bài có ít nhất một dấu hiệu template, bảng hoặc thẻ wiki và 0/30 bài có văn bản ngoài NFC. Các dấu hiệu này dùng để chọn trường hợp cần xem khi làm sạch.

Chạy lại từ thư mục dự án với `huggingface-hub` và `pyarrow` đã cài trong `.venv`.

```powershell
.\.venv\Scripts\python.exe .\data\sample_vi_wikipedia.py
```
