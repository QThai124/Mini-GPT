# Lô văn kể đã đọc ngày 02/12/2026

Lô khảo sát gồm toàn bộ 25 mục CC BY còn ở trạng thái chưa chọn trong mục lục tiếng Việt Global African Storybook, khóa tại revision `788ac05f83790a9fda27dfa8f2d449808ed1825e`. Danh sách được ghi vào `survey-plan.json` trước khi đọc thân bài. Mỗi truyện đã được đọc đầy đủ và ghi quyết định trong `docs/data/reviewed-narrative-decisions.json`.

| Quyết định | Truyện | Token đích gồm EOS |
|---|---:|---:|
| Nhận vào lô này | 12 | 6.060 |
| Giữ chờ | 4 | 2.755 |
| Loại khỏi lô này | 9 | 1.181 |

Tỷ lệ nhận là 48%, giữ chờ 16%, loại 36%. Lô nhận có 12 nhóm cốt truyện quan sát được sau đối chiếu nội dung với các tham chiếu được cung cấp. Truyện ngắn nhất có 82 target, trung vị 296,5 và dài nhất 1.299. Bình quân 304,67 token thân bài/1.000 ký tự. Thời gian khảo sát và chuẩn bị được ghi trong `accepted/stats.json`, gồm thời gian đọc, ghi hồ sơ và chạy công cụ.

## Chọn và giữ chờ

Các truyện được nhận có chủ thể, diễn biến và kết quả nối tiếp rõ. Những truyện chỉ gọi tên hình hoặc liệt kê hoạt động được ghi lý do loại. Các lỗi chữ nhẹ được giữ nguyên và ghi trong review. Simbegwire giữ chờ vì chăn/khăn kỷ niệm bị đổi cách gọi. Truyện đi xe buýt giữ chờ vì nhan đề nói rời thành phố còn thân bài kể từ làng tới thành phố. Zama và Những quả chuối của bà giữ chờ do khớp chỉ mục prompt công khai; hồ sơ lưu hash đối chiếu.

Truyện Wangari Maathai được loại khỏi phần nội dung mới độc lập vì đối chiếu thấy cùng họ tiểu sử với ba đoạn `widewiki-269271-0/1/2` đã có trong kho 100 triệu. Các trường hợp trùng tên Khalai, Apiyo, Vusi và Tingi được đọc theo ngữ cảnh và ghi riêng trong `docs/data/reviewed-family-crosswalk.json`.

## Tệp bàn giao

- `raw/*.md` và `source_index.md` giữ đúng byte nguồn đã khóa, gồm ghi công tác giả, người dịch và giấy phép.
- `sources.jsonl` ghi URL, revision, hash raw/nội dung, tác giả/người dịch, thời điểm đọc từ bản lưu và trạng thái ngày xuất bản. Các mốc thời gian nguồn chưa cung cấp được ghi null kèm lý do.
- `candidates.jsonl` chứa đủ 25 ứng viên. `accepted/review.jsonl` ghi quyết định và lý do của từng ứng viên.
- `reference-check.json` ghi hash các tập tham chiếu, đối chiếu văn bản và các xung đột với chỉ mục công khai.
- `accepted/train.jsonl` chứa riêng 12 truyện được nhận, giữ nguyên thứ tự trang và toàn bộ lời thoại. Các bản giữ chờ/loại nằm trong hồ sơ ứng viên.
- `accepted/manifest.json`, `tokenizer.json`, `stats.json`, `loader-check.json` ghi cấu hình, số liệu và bằng chứng nạp toàn bộ lô.

## Sử dụng

Manifest của lô là `datasets/reviewed-narrative-20261202/accepted/manifest.json`. Tokenizer và hợp đồng batch dùng cùng chuẩn của nhóm. Val/test trỏ tới bản v3 được khôi phục từ ZIP 100 triệu. Từ thư mục gốc repo, dựng lại ở thư mục đầu ra mới để kiểm nội dung khớp bằng lệnh sau.

```powershell
python -m data.build_reviewed_batch --output tmp/reviewed-rebuild
```

Lô theo từng tài liệu có 31 cửa sổ context 256, giữ đủ 6.060 target, 12 EOS và 1.876 vị trí padding bỏ qua. Nếu dùng cách packing yêu cầu đủ batch 32 × context 256, toàn lô chỉ có 6.071 target khả dụng, tương ứng **0 batch đầy đủ**. Trường cần chọn cách nạp và tỷ lệ trộn theo thiết kế thí nghiệm trước khi sử dụng; cấu hình kiểm theo tài liệu đã nạp đủ toàn bộ lô.

Lô được bàn giao riêng để nhóm quyết định thí nghiệm. Kho 99.999.991 token giữ vai trò nguồn nền. Bước xác nhận các họ bài/biến thể trong tập nghiệm thu riêng và kiểm độc lập của nhóm vẫn đang chờ.

## Tái tạo khảo sát từ nguồn

Mã `data.prepare_reviewed_batch` lấy các Git object theo revision đã khóa từ một bản clone Global African Storybook. `data.audit_reviewed_batch` quét các split v1/v2/v3, train 100 triệu và chỉ mục prompt công khai ở code nhóm. Cần đủ các bản tham chiếu đúng hash để chạy lại đối chiếu. Các nguồn đã lưu và quyết định được bàn giao đủ để dựng lại lô nhận từ những tệp có trong repo.

```powershell
python -m data.prepare_reviewed_batch --stories artifacts/global-asp --output tmp/reviewed-survey
python -m data.audit_reviewed_batch --reference-root /path/to/reference-checkout --group-root /path/to/group-checkout
```
