# Bàn giao của manhnguyen · Mini-GPT tiếng Việt

## Tích hợp vào repo chung

Nhánh `manhnguyen` bàn giao pipeline dữ liệu, tokenizer v1, Dataset/DataLoader, baseline bigram và phần báo cáo. Dùng [hướng dẫn chuẩn bị dữ liệu](../README-manhnguyen.md#chuẩn-bị-dữ-liệu-từ-bản-clone) để đặt ba split đúng đường dẫn. Tokenizer v1 có vocab 8.192, `T=128`, `BOS=0`, `EOS=1`, `PAD=2` và `ignore_index=-100`.

Bigram test có PPL 189,567 trên 104.739 target. Bốn prompt trong [ví dụ sinh](ngram-v1/generation.json) là đề xuất dùng chung khi so sánh với LSTM và GPT.

## Kết quả có thể ghép báo cáo

- [Dữ liệu v1 và cấu hình](ngay-2/manifest-v1.json), [batch v1](ngay-3/batch-v1.json), [đối chiếu vị trí chấm](ngay-3/doi-chieu-target.json).
- [Chọn smoothing](ngram-v1/validation.json), [kết quả test](ngram-v1/test.json), [bốn ví dụ sinh](ngram-v1/generation.json).
- [Introduction, Dataset, Preprocessing và nhận xét văn bản sinh](bao-cao-manhnguyen.md).

## Nghiệm thu chung khi nhận đầu ra

| Đầu ra cần nhận | Thao tác đối chiếu |
|---|---|
| Model và cấu hình | Xác nhận vocab 8.192, context 128, số tham số GPT theo đề bài. Chạy `forward` trên batch v1 và kiểm tra logits `[2,128,8192]`. Kiểm tra LSTM khởi tạo lại trạng thái cho các cửa sổ độc lập và GPT áp dụng causal mask. |
| Trainer và lệnh chạy ngắn | Truyền DataLoader từ README, chạy 20–50 bước. Lưu log loss hữu hạn, số bước, số token đã chấm, seed, tốc độ và lỗi phát sinh. |
| Mã evaluate hoặc PR | Kiểm tra `eval()` và chế độ không gradient. Ghép logits trực tiếp với target đã dịch, bỏ `-100`, giữ batch cuối. Tổng `sum_nll` và số token trên cả tập rồi tính `exp(sum_nll/n_scored_tokens)`. Validation phải có 211.095 target và test phải có 104.739 target. |
| Log và checkpoint LSTM/GPT | Đối chiếu hash tokenizer và split với manifest v1, chạy đánh giá lại bằng checkpoint và so sánh log. Ghép PPL và ví dụ sinh vào báo cáo sau khi xác minh. |
