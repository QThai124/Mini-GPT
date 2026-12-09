# Phần báo cáo của manhnguyen

## Introduction

Mô hình ngôn ngữ tự hồi quy dự đoán token kế tiếp từ các token đã quan sát. Dự án Mini-GPT tiếng Việt khảo sát bài toán này bằng ba phương pháp, gồm baseline n-gram, LSTM và Transformer decoder. Mục tiêu là so sánh mức độ phù hợp của mô hình với văn bản giữ riêng và quan sát chất lượng văn bản sinh. Các mô hình được thiết kế để dùng cùng bộ dữ liệu, tokenizer và tập vị trí tính loss. Chúng tôi báo cáo negative log-likelihood (NLL) theo token, perplexity và ví dụ sinh trên cùng prompt khi nhóm đã chốt bộ prompt. [Transformer của Vaswani và cộng sự](https://arxiv.org/abs/1706.03762).

## Dataset

Nguồn là bản dump Wikipedia tiếng Việt ngày 01/11/2023, cấu hình `20231101.vi` của `wikimedia/wikipedia`, ghim tại revision `859a94672c6c0a0cfd1c19c5506d02e0e4604cda`. Từ 1.024 dòng đầu của mỗi shard trong bốn shard, chúng tôi lấy tập con theo thứ tự SHA-256 có seed `42` của ID bài, cho tới khi tổng dung lượng text đạt ngân sách đã định. Tập thô có 2.289 bài. Sau lọc độ dài, còn 2.281 bài. Corpus lưu ID, URL, tiêu đề và nội dung để truy nguồn và ghi công người đóng góp Wikipedia. Tập con dùng các phần đầu shard và có nhiều bài ngắn theo mẫu, nên kết quả cần được đọc trong phạm vi mẫu này. [Revision nguồn](https://huggingface.co/datasets/wikimedia/wikipedia/commit/859a94672c6c0a0cfd1c19c5506d02e0e4604cda), [manifest chọn mẫu](ngay-2/wiki-vi-tap-con-nguon.json).

| Tập | Bài | Byte UTF-8 của text | Token nội dung | Target được chấm, gồm EOS |
|---|---:|---:|---:|---:|
| Train | 2.052 | 9.951.276 | 2.072.373 | 2.074.425 |
| Validation | 114 | 1.017.350 | 210.981 | 211.095 |
| Test | 115 | 495.536 | 104.624 | 104.739 |

## Preprocessing

Chúng tôi chuẩn hóa Unicode NFC và xuống dòng, bỏ ký tự điều khiển đã nhận diện, chú thích và các khối markup có ranh giới rõ. Chúng tôi giữ dấu tiếng Việt, chữ hoa, chữ số và ngắt đoạn của văn bản. Có 8 bài dưới 80 ký tự sau làm sạch bị loại. Mẫu đối chiếu 30 bài và các đoạn markup chưa rõ ranh giới được ghi trong báo cáo kiểm tra. [Báo cáo làm sạch](ngay-2/bao-cao-lam-sach.md).

Chúng tôi lọc trùng theo ID và SHA-256 của nội dung sau NFC và chuẩn hóa khoảng trắng, sau đó chia train/validation/test khoảng 90/5/5 theo bài bằng một thứ tự hash độc lập với bước lấy mẫu. Kiểm tra xác nhận không có ID hoặc nội dung trùng chính xác giữa các tập. Các bài ngắn khác thực thể vẫn có thể dùng chung mẫu câu. [Manifest chia tập](ngay-2/splits/manifest-chia-tap.json).

Byte-level BPE được học riêng trên 2.052 bài train và có vocab 8.192 token. Chúng tôi dùng cùng tokenizer cố định cho cả ba tập. Mỗi bài được mã hóa thành `[BOS, ..., EOS]`, sau đó cắt thành cửa sổ tối đa 129 token với bước 128. Đầu vào và nhãn lệch nhau một token. Phần đệm bên phải dùng `PAD=2` ở đầu vào và `-100` ở nhãn. Khi đánh giá, EOS được chấm một lần mỗi bài và padding được loại khỏi cả tổng loss lẫn mẫu số. Cách cắt cửa sổ đặt lại ngữ cảnh ở mỗi cửa sổ, nên vị trí đầu cửa sổ sử dụng ít ngữ cảnh hơn. [BPE của Sennrich và cộng sự](https://aclanthology.org/P16-1162/), [kiểm tra DataLoader](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/ngay-3/doi-chieu-target.json).

## Kết quả baseline

Unigram dùng add-alpha với `alpha=0,1`. Bigram trộn phân phối tần suất cặp với unigram đã làm trơn. Chọn `k` theo NLL validation trước khi mở test. Cả ba ứng viên dùng cùng bộ đếm train và cùng 211.095 target validation. [Chen và Goodman](https://aclanthology.org/P96-1041/).

| Mô hình | Tập | NLL trung bình | PPL |
|---|---|---:|---:|
| Unigram | Validation | 7,209227 | 1.351,847 |
| Bigram `k=1` | Validation | 5,653730 | 285,354 |
| Bigram `k=5` | Validation | 5,426590 | 227,373 |
| Bigram `k=20` | Validation | 5,258762 | 192,243 |
| Bigram `k=20` đã chốt | Test | 5,244744 | 189,567 |

Run test dùng 104.739 target, `sum_nll=549329,224390` và seed `42`. Đây là số đo cho baseline trên split v1. Bảng so sánh liên mô hình cần kết quả LSTM và GPT theo đúng mẫu số và hash tokenizer của run này. [Validation](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/ngram-v1/validation.json), [test](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/ngram-v1/test.json).

## Nhận xét văn bản sinh

Bốn prompt đề xuất được chạy bằng lấy mẫu theo xác suất, seed lần lượt 42–45 và giới hạn 48 token mới. Cả bốn lượt dừng ở giới hạn. Sau “Tiếng Việt có”, mẫu chuyển chủ đề sang thám hiểm Sao Hỏa. Hai mẫu chứa dòng “Tham khảo” giữa phần sinh, và mẫu mở đầu “Hà Nội là” kết thúc bằng nhiều dòng trống liên tiếp. Một số cụm từ cục bộ dễ đọc, nhưng cả đoạn thường mất mạch, chuyển chủ đề và có dấu câu thiếu tự nhiên. Các ví dụ phù hợp với giới hạn của bigram chỉ dùng token liền trước. Dùng lại cùng prompt và giới hạn sinh khi nhóm chốt bộ so sánh. [Văn bản sinh đầy đủ và seed](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/ngram-v1/generation.json).

**Đóng góp của manhnguyen.** Chọn nguồn, chuẩn hóa và chia corpus, xây tokenizer, Dataset/DataLoader, kiểm tra đối chiếu vị trí chấm, cài đặt và đánh giá baseline n-gram, chuẩn bị dữ liệu tái lập và viết các phần trên.
