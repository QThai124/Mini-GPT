THƯỚC ĐO LỤC BÁT — KẾT QUẢ TRÊN VALIDATION TRUYỆN KIỀU (03/12/2026)

Giải nén vào gốc repo Mini-GPT, giữ nguyên cấu trúc thư mục.
evaluate/luc_bat.py và tests/test_luc_bat.py thuộc commit 5b55295, nhánh
truong/train-experiments. Mức sàn văn xuôi tính bằng scripts/analysis/luc_bat_prose_floor.py.

LUẬT
- Độ dài: câu 6 có 6 tiếng, câu 8 có 8 tiếng. Tiếng là chuỗi chữ/số liền
  nhau sau NFC và chữ thường; bỏ dấu câu.
- Thanh: tiếng 2, 4, 6 câu 6 là B, T, B; tiếng 2, 4, 6, 8 câu 8 là B, T, B, B.
  Bằng là thanh ngang hoặc huyền; sắc, hỏi, ngã, nặng là trắc. Vị trí lẻ tự do.
  Tiếng có hai dấu thanh bị đánh dấu malformed và không thuộc B hay T.
- Vần: tiếng 6 câu 6 với tiếng 6 câu 8.
  rhyme_strict: phần vần (bỏ phụ âm đầu và thanh) giống hệt.
  rhyme_lenient (vần thông): bỏ âm đệm o/u; âm cuối cùng loại (không có,
  i/y, o/u, m, n, ng/nh, p, t, c/ch) và âm chính cùng nhóm (a/ă/â/ơ/ư;
  e/ê/i/y; o/ô/u).
- passed = độ dài đúng và thanh đúng và rhyme_lenient.
- copied: câu 8 trùng nguyên văn (sau chuẩn hóa) một dòng train; cần
  --training-lines.

QUÁ TRÌNH HIỆU CHỈNH
Chỉ dùng val.jsonl; test.jsonl chưa mở. Bản vần nới đầu tiên (gộp a/ă/â,
e/ê, o/ô/ơ, u/ư, i/y) cho passed 68,2%. Bản hiện tại dùng nhóm vần thông
ở trên. Không nới thêm để tránh khớp riêng với val. Từ nay luật được giữ
nguyên cho mọi nhánh và cho tập test.

KẾT QUẢ TRÊN val.jsonl (157 khổ, SHA-256 c45ec5fc…78537)
  length_ok      100,0%
  tones_ok        96,8%
  rhyme_strict    50,3%
  rhyme_lenient   96,2%
  passed          93,0% (146/157)
Chi tiết từng khổ: outputs/luc-bat-metric-20261202/val-real.json

11 KHỔ KHÔNG ĐẠT HOẶC CÓ TIẾNG LỖI (để đối chiếu; dữ liệu không bị sửa)
Lệch thanh tiếng 2 câu 6 trong nguyên văn:
  kieu-2667-2668 (nạn), kieu-2685-2686 (một), kieu-2829-2830 (một),
  kieu-2841-2842 (yểu)
Tiếng có hai dấu thanh, nghi lỗi chép nguồn, cần đối chiếu revision 206607:
  kieu-2919-2920, câu 8 kết thúc bằng "ngườị"; vì vậy tones_ok sai.
Vần thông khác nhóm âm chính, luật chưa nhận:
  âm cuối -i: kieu-2617-2618 (đoài/ngồi), kieu-2633-2634 (rồi/trời),
    kieu-2689-2690 (người/bồi), kieu-2819-2820 (lời/sùi)
  âm cuối -nh: kieu-2905-2906 (binh/thành), kieu-2915-2916 (minh/danh)
Đây là giới hạn của thước đo: tỷ lệ của câu thật trên val là khoảng 93%,
không phải 100%. Kết quả mô hình nên đọc so với mức này.

ĐỐI CHỨNG ÂM: CÂU TIN TỨC
Nguồn outputs/continuation-news-v4b/splits/val.jsonl (1.151 bài, SHA-256
027a56e0…6649), cắt liên tiếp thành cặp 6+8 tiếng, 5.170 cặp.
  tones_ok 0,7%; rhyme_strict 2,6%; rhyme_lenient 6,9%; passed 0,06%
Chi tiết: outputs/luc-bat-metric-20261202/news-floor.json

LỆNH (chạy từ gốc repo, PYTHONPATH trỏ vào gốc repo)
python -X utf8 -m unittest tests.test_luc_bat -v
python -X utf8 -m evaluate.luc_bat datasets/luc-bat-20261202/prepared/val.jsonl --output <tệp mới>.json
python -X utf8 -m scripts.analysis.luc_bat_prose_floor outputs/continuation-news-v4b/splits/val.jsonl --output <tệp mới>.json
Với kết quả sinh (JSON list có prompt và continuation), câu 8 là dòng không
rỗng đầu tiên của continuation:
python -X utf8 -m evaluate.luc_bat <kết quả sinh>.json --training-lines <dòng train>.txt --output <tệp mới>.json

Kiểm hash: SHA256SUMS trong gói; tệp .sha256 bên ngoài dùng kiểm cả ZIP.
