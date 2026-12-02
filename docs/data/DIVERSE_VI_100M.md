# Dữ liệu tiếng Việt của manhnguyen

Nhóm thống nhất giữ kho này làm **nguồn nền**. Nó không thay thế [hai pool VnExpress văn kể/đối chứng](../../datasets/paired-news-20261202/README.md). Wikibooks, Wikivoyage, Tatoeba, văn bản dân sự Wikisource và truyện dịch được giữ để bảo toàn phiên bản nền và sự đa dạng ngôn ngữ/thể loại; chỉ dùng kho nền trong thí nghiệm khác nếu nhóm chốt riêng. Không quy kết tác dụng sửa lỗi viết tiếp cho các nguồn này khi chưa có kết quả.

Bản train ngày 02/12/2026 có **99.999.991 token đích** trong **410.888 đoạn/câu**. Số token gồm EOS, loại BOS và padding. Phần bổ sung so với bản 90.158.715 token có 9.841.276 token và 38.507 đoạn Wikipedia. Toàn bộ corpus dùng tokenizer BPE 8.192 token của nhóm, SHA-256 `491bd90f00cab53cd7909ffee6f595c488faa5a5069190396913c56a763ef305`.

## Khôi phục trên nhánh manhnguyen

[Tải ZIP dữ liệu](https://github.com/QThai124/Mini-GPT/releases/download/data-manhnguyen-20261202/mini-gpt-manhnguyen-data-100m.zip) từ [bản phát hành](https://github.com/QThai124/Mini-GPT/releases/tag/data-manhnguyen-20261202). Link tải dùng quyền truy cập của repo. ZIP đã được tải lại qua GitHub và xác minh SHA-256.

Gói `mini-gpt-manhnguyen-data-100m.zip` chứa các phần nén của dữ liệu. Repo lưu `distribution.json` và mã khôi phục; hash ZIP nằm trong [archive-100m.json](archive-100m.json). Giải nén ZIP vào thư mục gốc repo trước khi chạy lệnh khôi phục. Các phần nén được đặt vào `datasets/diverse-vi-100m/`.

```powershell
python -m zipfile -e mini-gpt-manhnguyen-data-100m.zip .
```

Từ thư mục gốc repo, Python 3.12 trở lên chạy được lệnh khôi phục bằng thư viện chuẩn.

```powershell
python -m data.restore_diverse_vi
```

Dữ liệu được ghép từ các phần gzip trong `datasets/diverse-vi-100m/` đã giải nén từ ZIP. Lệnh kiểm SHA-256 từng phần và từng tệp đầu ra. Chạy lại lệnh để đối chiếu tệp đã có. Nếu tệp cũ khác hash, lệnh dừng để người chạy chọn phiên bản cần giữ.

| Đầu ra trong `outputs/diverse-vi-100m/` | Nội dung |
|---|---|
| `manifest.json` | Đường dẫn, hash từng tập, tokenizer và hợp đồng batch |
| `tokenizer.json` | Tokenizer đóng băng của nhóm |
| `splits/train.jsonl` | Văn bản và metadata nguồn theo dòng |
| `splits/val.jsonl`, `splits/test.jsonl` | Bản sao đúng byte hai tập v3 |
| `stats.json` | Cơ cấu nguồn, chủ đề, token, cửa sổ, padding và phần mở rộng |
| `audit.json` | Bằng chứng đếm toàn bộ corpus và thử gradient CPU trên máy dựng |
| `extension-samples.jsonl` | 20 đoạn đầu của đợt bổ sung để đọc soát |

`distribution.json` ghi kích thước và hash các tệp gốc cũng như từng phần nén. Gói còn giữ bản xuất Tatoeba và hồ sơ bốn truyện Wikisource đang chờ hiệu đính ở `artifacts/diverse-vi-sources/`. Bốn truyện này nằm ngoài train.

## Nguồn và cơ cấu

| Nguồn | Đoạn/câu | Token đích |
|---|---:|---:|
| Wikipedia tiếng Việt | 369.540 | 96.827.679 |
| Wikibooks tiếng Việt | 4.938 | 1.196.174 |
| Wikivoyage tiếng Việt | 5.894 | 1.469.139 |
| Tatoeba tiếng Việt | 27.977 | 346.694 |
| Wikisource, văn bản dân sự | 2.533 | 158.143 |
| Global African Storybook | 6 | 2.162 |
| **Tổng** | **410.888** | **99.999.991** |

Wikipedia chiếm khoảng 96,83% token. Chủ đề được ước lượng bằng từ khóa ở nhan đề/đầu bài. Nhãn nghệ thuật–văn hóa có 11.778.827 token, địa lý–du lịch 8.291.083 token, khoa học–công nghệ 5.302.763 token. Có 35.645.137 token thuộc nhãn chưa phân loại. Dữ liệu rộng bổ sung kiến thức nền; mức cải thiện lỗi viết tiếp cần được kiểm bằng thí nghiệm của Trường.

Nguồn Wikipedia khóa ở snapshot `20231101.vi`, revision `859a94672c6c0a0cfd1c19c5506d02e0e4604cda`. Manifest ghi bốn shard và SHA-256 tương ứng, cùng URL từng bài trong dữ liệu. Giữ ghi công người đóng góp và điều kiện CC BY-SA 3.0/GFDL theo hồ sơ nguồn. [Snapshot Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia/tree/859a94672c6c0a0cfd1c19c5506d02e0e4604cda/20231101.vi)

Wikibooks/Wikivoyage dùng dump ngày 01/11/2026, giữ liên kết phiên bản `oldid` từng dòng và thông tin ghi công theo CC BY-SA 4.0. Wikisource chọn đoạn pháp luật dân sự từ trang gắn nhãn nguồn `PVCC-CPVN`, có cả văn bản lịch sử. Hash và địa chỉ dump nằm trong manifest và [khóa nguồn](diverse-source-lock.json). [Điều khoản Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content)

Tatoeba giữ ID, URL và người đóng góp từng câu, theo CC BY 2.0 FR của bản xuất văn bản. Mỗi câu là một dòng độc lập. Các truyện Global African Storybook giữ tác giả, người dịch, URL, revision và giấy phép CC BY 3.0 theo từng dòng. [Tatoeba](https://tatoeba.org/en/downloads) · [Mục lục truyện đã khóa](https://github.com/global-asp/global-asp/blob/788ac05f83790a9fda27dfa8f2d449808ed1825e/vi/README.md)

## Làm sạch và giới hạn kiểm nội dung

Các đoạn trích giữ thứ tự câu/đoạn, chuẩn hóa NFC và khoảng trắng, loại phần đánh dấu theo mã nguồn. Wikipedia lấy văn xuôi và giới hạn lượng trích từ mỗi trang. Chọn thêm trang chưa có trong bản 90 triệu, kiểm ID, URL và fingerprint văn bản/đoạn chuẩn hóa. Bộ bảo vệ gồm các tập đánh giá công khai v1/v2/v3 và prompt hiện có trong repo. Val/test giữ nguyên hash. Những bản kể lại bằng từ khác, nhóm câu chuyện và tập nghiệm thu riêng vẫn cần đối chiếu với Trường.

Các mẫu trong `wiki-review.tsv` và `story-review.tsv` có quyết định đọc riêng. Phần mở rộng được chọn bằng quy tắc tự động; 20 mẫu đầu được lưu để đọc soát. [Lô văn kể](../../datasets/reviewed-narrative-20261202/README.md) có hồ sơ đọc, quyết định và đối chiếu nội dung riêng.

## Dataset và tích hợp

Đã thử dữ liệu với code nhóm ở commit `9ebae2e`: khôi phục và chạy lại khớp hash toàn bộ tệp, nạp đủ val, nạp bốn dòng train thực qua Dataset/DataLoader, kiểm dịch target và padding, rồi forward/backward CPU. Batch [4,256] cho logits [4,256,8192], loss và gradient hữu hạn. Bằng chứng nằm trong [integration-check.json](integration-check.json). Số liệu kiểm toàn bộ train nằm trong `audit.json` của gói. Các mô-đun dữ liệu/mô hình liên quan khớp mã đã chạy kiểm toàn corpus, ghi hash mã chuẩn hóa xuống dòng trong hồ sơ tích hợp.

[profile-100m.json](profile-100m.json) ghi độ dài, token/1.000 ký tự, nhóm quan sát theo group_id hoặc URL, cùng mẫu phân mảnh tên và hội thoại. Trung vị 177 target/dòng, phân vị 95 là 682, tối đa 2.061; bình quân 277,10 token thân bài/1.000 ký tự. Có 201.778 URL nguồn. Nhóm theo URL chưa xác nhận mọi quan hệ cốt truyện. Tái tạo hồ sơ này bằng `python -m data.profile_diverse_vi`.

`NextTokenDataset` nhận manifest riêng qua tham số `manifest_path`. Cách gọi cũ tiếp tục dùng manifest v1. Bản 100 triệu có context 256, BOS=0, EOS=1, PAD=2, target padding=-100. Target dịch một token, mỗi văn bản có EOS riêng. Train tạo 604.603 cửa sổ, 410.888 EOS và 54.778.377 vị trí padding bị bỏ qua khi tính loss. Val có 644.994 target, test có 749.144 target.

Dùng môi trường PyTorch/tokenizers của nhóm để kiểm lại đầy đủ. Lệnh đọc và mã hóa lại toàn corpus nên cần RAM và thời gian; `loader-audit.json` ghi kết quả kiểm mới.

```powershell
python -m data.audit_diverse_vi
```

Khi ghép với code của Thái/Trường và có `train.common`, có thể kiểm thêm một batch forward/backward bằng mô hình khởi tạo ngẫu nhiên.

```powershell
python -m data.audit_diverse_vi --model-config configs/continuation/model.json
```

Manifest chuẩn dùng đường dẫn `outputs/diverse-vi-100m/manifest.json`. Trường chốt model/parent, cấu hình train, tỷ lệ trộn, ngân sách và thiết kế đối chứng. Bộ dữ liệu này dùng lại tokenizer và val/test hiện hành. Baseline n-gram lịch sử được giữ theo bản cũ; benchmark mới cần được nhóm chốt trước khi tính baseline tương ứng.

## Tái tạo và đóng gói

Lệnh khôi phục gzip phía trên tái tạo chính xác các tệp đã bàn giao bằng checksum. Mã chọn/làm sạch nguồn gồm `build_narrative_corpus`, `build_diverse_vi`, `add_diverse_civic` và `extend_diverse_vi`. Dựng lại từ raw cần đủ bốn shard Wikipedia, dump phụ, bản nguồn truyện, hồ sơ ứng viên và các split tham chiếu đúng hash trên máy chuẩn bị. Các phụ thuộc trích nguồn gồm PyArrow 26.0.1, mwparserfromhell 0.7.2 và pyahocorasick 2.3.1. Gói khôi phục cung cấp dữ liệu đã dựng để nhóm sử dụng trực tiếp.

Tại máy đã có dữ liệu và bằng chứng kiểm, tạo lại gói mới trong thư mục chưa tồn tại.

```powershell
python -m data.shard_diverse_vi
```
