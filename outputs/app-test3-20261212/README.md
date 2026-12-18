# Bộ test ứng dụng thứ ba — số đếm tự động

`automatic.json` là tệp do chương trình chấm ghi khi mở bộ test ngày 12/12/2026, giữ nguyên byte (SHA-256 `925dbf43513f380ee1a217c01771750e3634db76f35f686de51c49c1a9601b19`). Tệp chứa các số đếm tự động của Bảng 4, Bảng 7 và các điều kiện A1–A5, C1, D1–D4 của Bảng 10 trong báo cáo.

Số của hai lượt đọc (ba cột đọc của Bảng 4, các điều kiện B1–B4 và C2 của Bảng 10) không nằm trong tệp này. Prompt, câu sinh của từng prompt và chương trình chấm không có trong repo.

## Tên ô

Mỗi ô có tên `<mô hình>-<kho>-<decoding>`.

- Mô hình: `v4` là `gpt-wiki-v4`; `s10-p50-s3101` là `gpt-wiki-v5` (seed 3101); `s10-p50-s3102` là mô hình cùng cách huấn luyện với seed 3102.
- Kho: `old` là kho tra cứu cũ; `new` là kho mới tại thời điểm test, trước các bổ sung nêu ở mục Limitations của báo cáo; `none` là không có đoạn trích.
- Decoding: `app` là decoding cũ; `banpc+numc3+follow2s+cap64` là decoding mới; `app+cap64` là decoding cũ với giới hạn 64 token.

Trong tệp, "today's app" là ô `v4-old-app`: ứng dụng cũ với `gpt-wiki-v4`, kho cũ và decoding cũ.

## Nhóm prompt

- `titles`: 600 prompt "<tên bài> là", trong đó 339 prompt có câu định nghĩa tham chiếu (`gold`).
- `known`: 150 prompt của các chủ thể phổ biến, trong đó 89 prompt có câu tham chiếu.
- `probe`: 328 prompt lệch nguồn.

## Trường

- `verbatim`, `abridged`: câu chép nguyên văn hoặc rút gọn câu tham chiếu; `right` là tổng hai số này (câu khớp định nghĩa).
- `bad`: câu lỗi, gồm prompt có câu tham chiếu nhưng chưa khớp và prompt bị cắt ở giới hạn token.
- `unsupported_detail`: câu có chi tiết ngoài nguồn.
- `repeats_beyond_the_passage`: câu có cụm bốn từ lặp nhiều hơn trong đoạn trích.
- `length_stops`: câu bị cắt ở giới hạn token.
- `join_mean`, `bad_joins`: điểm nối trung bình và số câu nối kém.

## Đối chiếu với báo cáo

| Báo cáo | Vị trí trong tệp |
|---|---|
| Bảng 4, dòng v4 (7, 335, 385) | `tables.titles["v4-old-app"]`: `right`, `bad`, `unsupported_detail` |
| Bảng 4, dòng v5 seed 3101 (328, 11, 11) | `tables.titles["s10-p50-s3101-new-banpc+numc3+follow2s+cap64"]`; 328 gồm 315 `verbatim` và 13 `abridged` |
| Bảng 4, dòng v5 seed 3102 (324, 18, 9) | `tables.titles["s10-p50-s3102-new-banpc+numc3+follow2s+cap64"]` |
| Bảng 7, cột v4 (7, 10, 76, 99) | `right` của `v4-old-app`, `v4-new-app`, `v4-old-banpc+numc3+follow2s+cap64`, `v4-new-banpc+numc3+follow2s+cap64` trong `tables.titles` |
| Bảng 7, cột v5 (231, 275, 280, 328) | `right` của bốn ô `s10-p50-s3101-…` tương ứng trong `tables.titles` |
| Bảng 10, A1–A5, C1, D1–D4 | mảng `conditions`: `new` là seed 3101, `new_second_seed` là seed 3102 |
