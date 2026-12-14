# Hai pool VnExpress cho đối chứng dữ liệu

| Đại lượng | Văn kể (`narrative`) | Thuyết minh/nghị luận (`control`) |
|---|---:|---:|
| Bài nhận | 32 | 28 |
| Document targets, gồm EOS | 32.808 | 32.811 |
| Target thực sau packing | **32.768** | **32.768** |
| Block 256 target | 128 | 128 |
| Target đuôi bỏ khi packing | 71 | 70 |
| Target BOS / EOS còn lại | 31 / 31 | 27 / 27 |
| Target padding được tính loss | 0 | 0 |
| Trung vị target/bài | 971 | 1.150,5 |
| Trung vị ngày đăng | 12/10/2026 | 27/02/2026 |
| Bài có cờ lỗi nguồn được ghi nhận | 0 | 0 |

Số target packing gồm các BOS ở ranh giới giữa bài, khác số document targets loại BOS. Mỗi thân bài được giữ nguyên. Loader ghép `[BOS, thân, EOS]`, dịch nhãn một token, chia block 256 rồi bỏ đuôi ngắn. Packing chỉ dùng cho train. Hai pool dùng tokenizer BPE 8.192, SHA-256 `491bd90f00cab53cd7909ffee6f595c488faa5a5069190396913c56a763ef305`, BOS=0, EOS=1, PAD=2, ignore_index=-100.

## Hồ sơ và quyết định

Đầu vào là ZIP riêng `VnExpress_100bai_42ungvien_20261202.zip`, SHA-256 `d939a0a1dcd426a09e8f3fda57033bb329ac04cf13dd3bbd99fe30fcce137864`. Đã xác minh 120 bản chụp, trích lại khớp 100 bài và đối chiếu hash với hồ sơ đọc toàn thân của Trường. Hai tệp metadata trong gói được người gửi biên tập trước khi chia sẻ; hash của bản thực nhận được giữ trong hồ sơ xác minh. Không gọi đây là chấm chất lượng độc lập.

Trong **42 ứng viên**: nhận **32**, giữ **9**, loại **1**. Bài Quốc Tuấn/Bôm thuộc họ tiểu sử đã có trong train và có đoạn trùng. Các bài Grant Wilson, Iryna Yang và Đoàn Phước Trường kể sự kiện khác nhưng tạm giữ để tránh tái dùng nhân vật train. Bài Sarah/Billy giữ vì đầu mối với chỉ mục bảo vệ chưa được C giải quyết. Năm bài còn lại dự phòng do cờ chữ nguồn hoặc dạng nhiều tiểu cảnh xen phân tích. Không sửa tên, câu chữ hoặc mốc thời gian của nguồn để đưa vào train.

`family-review.jsonl` ghi kết luận cho đủ 49 nhóm được gửi kèm, bao gồm nhóm 9 phải xem lại và nhóm 25–48 còn dở. Phạm vi là nhan đề và ngữ cảnh truy hồi từ toàn bộ nhóm; hai nhóm tiểu sử Bôm được đọc thêm toàn phần. Không tuyên bố đã đọc chất lượng toàn thân mọi bài Wikipedia cũ. Trùng tên, địa danh, nhãn hiệu hoặc từ thông thường được phân biệt với cùng người/cùng chuyện.

Mỗi thư mục pool có `sources.jsonl`, `review.jsonl`, `train.jsonl`, `manifest.json`, `stats.json`. Nguồn và quyết định bao phủ 100 bài trích được; 20 bố cục còn lỗi nằm ngoài train, có danh sách riêng. `selection.json` khóa quyết định, `reference-check.json` giữ các phép loại trừ, `matching.json` ghi khác biệt, `loader-check.json` ghi đếm thực. `error-source-map.json` chỉ giữ hash, nhãn và vai trò nguồn từ bảng 28 ca; không đưa prompt hay câu trả lời sinh vào corpus.

## Dựng lại từ gói nguồn riêng

Mã dựng, kiểm và đối chiếu hai pool (`data.build_paired_news`, `data.prepare_paired_news`, `data.audit_paired_news`, `data.profile_paired_news`, `tools/check_paired_news_group.py` và các bộ trích nguồn) không còn trong repository hiện hành. Các lệnh trong mục này chạy trên checkout của [snapshot 90daa1b](https://github.com/QThai124/Mini-GPT/tree/90daa1be56f429d1fe7be9f5e39b5f03c620d9d6).

Chạy tại gốc repo, trong môi trường nhóm đã có PyTorch. Gói nguồn cần được chia sẻ riêng trong nhóm; HTML và `train.jsonl` dẫn xuất không đưa vào Git/Release công khai. Repo lưu mã và metadata để dựng lại. Bộ trích tái sử dụng nguyên bản từ commit nhóm `9ebae2e` (`newspaper_narrative`, `vnexpress_prose`, `news_html` và các module phụ thuộc).

```powershell
python -m pip install -r requirements-data.txt
python -X utf8 -m data.build_paired_news --archive "C:\duong-dan\VnExpress_100bai_42ungvien_20261202.zip"
python -X utf8 -m data.build_paired_news --verify-only
python -m unittest discover -s tests
```

Trên máy đã dựng cả hai pool, chạy riêng `python -X utf8 -m data.build_paired_news --verify-only` để kiểm checksum và đếm lại qua loader. Chỉ cần ZIP khi dựng dữ liệu lần đầu.

Kiểm thêm bằng checkout code nhóm đang dùng (chạy từ gốc repo dữ liệu):

```powershell
python -X utf8 tools/check_paired_news_group.py --group-root "C:\duong-dan\Mini-GPT-code-nhom"
```

Đã thử trên commit `6c04105`: hai source loader khớp số liệu, sampler trình bày mỗi block đúng hai lượt và replay plan bằng nhau. Phần replay ở phép kiểm này là fixture tổng hợp; không phải replay thật của parent. Một batch văn kể `[2,256]` chạy forward/backward qua GPT khởi tạo ngẫu nhiên 27.684.096 tham số, logits `[2,256,8192]`, loss/gradient hữu hạn. Không nạp checkpoint đã train và không chạy optimizer. `group-loader-check.json` giữ hash code, seed, cấu hình và phạm vi phép kiểm.

Lệnh dựng kiểm hash ZIP, từng capture, kết quả trích, hồ sơ đọc, quyết định và audit đã ghi; sau đó chạy hết hai loader để đếm lại. Nếu `train.jsonl` đã tồn tại, lệnh dừng trước khi ghi đè. Để kiểm dựng lại, dùng `--output artifacts/paired-news-rebuild`; nội dung train phải trùng hash bản chính. Manifest của bản dựng thử có đường dẫn khác nên hash manifest khác.

Muốn chạy lại phép kiểm tham chiếu đầy đủ, cần các tập v1/v2/v3 và nền 100M đúng hash như `reference-check.json`. Đường dẫn dưới đây là ví dụ tới các checkout có sẵn dữ liệu; không tải hay thay đổi tập đánh giá.

```powershell
python -X utf8 -m data.prepare_paired_news --archive "C:\duong-dan\VnExpress_100bai_42ungvien_20261202.zip"
python -X utf8 -m data.audit_paired_news --reference-root "..\repo-chung-mini-gpt" --group-root "..\repo-mini-gpt-integration-100m" --samples "C:\duong-dan\development-regression-samples.json"
python -X utf8 -m data.profile_paired_news --errors "C:\duong-dan\error-analysis-v2.json" --samples "C:\duong-dan\development-regression-samples.json"
```

Chạy audit trước khi dựng ở máy chuẩn bị nếu cần làm mới hồ sơ tham chiếu. `--reuse-scan` chỉ dành cho việc hoàn tất cùng lần scan, yêu cầu input cohort không đổi. File `audit_reviewed_batch` cung cấp bộ dò đoạn 16 từ, quét nghiêm hơn đầu mối 32 từ trong gói cũ. Prefix đánh giá đủ 6 từ được loại theo quy tắc sẵn của nhóm; những prefix hồi quy chung dài 2–3 từ được ghi riêng, không tự coi là sao chép một ví dụ đánh giá.

## Ghép đối chứng và giới hạn

Hai bên khớp chính xác nhà xuất bản, tokenizer, hợp đồng batch, ngân sách packed target và số cờ lỗi nguồn. Control chọn các bài thuyết minh sạch chủ yếu 2025–2026; thay bài chính sách 1.755 target tháng 5/2025 bằng bài văn hóa 1.272 target tháng 11/2024 để khớp 128 block mà vẫn giữ nguyên bài.

Ngày đăng và độ dài chỉ ghép gần đúng. Văn kể có 15 bài Tổ ấm, 15 Dấu chân, 2 Góc nhìn; control có 9, 1 và 18 bài tương ứng. Bốn bài văn kể còn xen phân tích/thuyết minh. Các khác biệt về chủ đề, thời điểm, mật độ nhân vật và giọng phóng viên hạn chế kết luận nhân quả; nhóm cần chấp nhận mức lệch này hoặc chọn lại control trước khi chạy. Proxy về đại từ/vai gia đình trong `matching.json` không phải số nhân vật đo bằng NER.

Với thiết kế 128 update × batch 32, `source_every=16`, một epoch đưa 256 block nguồn vào mỗi nhánh: 65.536 target được trình bày từ 32.768 vị trí nguồn, mỗi block đúng hai lượt. Đây là dự báo theo kế hoạch, chưa phải log huấn luyện. Trường khóa thiết kế, seed và số liệu thực khi chạy.

Kiểm cục bộ không thấy xung đột đoạn/văn bản với các tham chiếu v1/v2/v3/nền có sẵn, không phát hiện đoạn 16 từ chung giữa các bài trong cohort theo phép dò lấy mẫu mỗi 8 vị trí, và không có block target trùng giữa hai pool. Đã quét thêm 328 dòng thuộc 49 nhóm train được gửi. Bộ train parent đủ 320.942 dòng và các heldout/chỉ mục riêng hiện hành chưa có ở máy này: **Trường cần xác nhận độc lập các phần đó**, cùng họ bài, mức lặp và khả năng nạp; Thái kiểm tokenizer/interface. Manifest để `experiment_ready=false`, không tự tạo admission hay chạy train.

Kho nền 100M giữ nguyên theo thống nhất nhóm, chỉ dùng cho thí nghiệm khác nếu chốt riêng. Lô 12 truyện Global African Storybook là nguồn phụ, không ghép vào hai pool VnExpress này.
