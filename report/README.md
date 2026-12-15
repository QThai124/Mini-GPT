# Dựng báo cáo

Nguồn `mini-gpt.tex`, XeLaTeX, Times New Roman/Arial/Consolas. Style ACL và BibTeX lấy từ https://github.com/acl-org/acl-style-files (16/11/2026); giữ nguyên chú thích và nguồn gốc. Dùng chế độ `final` không ẩn danh theo đề môn học; không tuyên bố đây là bài được ACL chấp nhận.

Từ thư mục report chạy XeLaTeX, BibTeX, XeLaTeX hai lần. PDF nhóm 14 là `output/pdf/Nhom14_DeTai09.pdf`; PDF cũ được giữ riêng. Báo cáo dài 14 trang; nội dung chính kết thúc trang 8, phần sau gồm giới hạn, đóng góp, khai báo công cụ, nguồn dữ liệu, tài liệu tham khảo và phụ lục. Giới hạn 8 trang chỉ tính nội dung chính.

Bảng `results-table.tex`, `per-seed.tex` và hai hình `validation-curves.png`, `scaling-three-seeds.png` của benchmark v4 dựng lại từ hồ sơ đã lưu, không huấn luyện lại:

```powershell
python -m scripts.analysis.benchmark_v4 tables --source outputs/benchmark-v4-20261208 --output outputs/benchmark-v4-tables
```

Thư mục đích phải chưa tồn tại; báo cáo đọc hình từ `outputs/benchmark-v4-tables` và chép hai bảng `.tex` vào thư mục này. Dòng `gpt-wiki-v5` cuối `results-table.tex` không do lệnh trên sinh ra: lấy `mean` và `sd` của `test_nll` (bốn chữ số) và `test_ppl` (ba chữ số) trong mục `aggregates` "gpt-wiki-v5 recipe (fine-tuned), seeds 3101-3103" của `outputs/gpt-wiki-v5-heldout/summary.json`; bảng của Phụ lục D lấy từng seed trong `models` và hai trung bình trong `aggregates` của cùng tệp.

Bảng `decoding-table.tex` lấy cột `repetition_mean` (nhân 100, hai chữ số) của năm profile greedy, `temperature_1.0`, `top_k_40`, `top_p_0.9`, `demo_combined` trong `outputs/course-decoding-v4/summary.json`, dòng `v5` trong `outputs/course-decoding-v5/summary.json`; kiểm khảo sát bằng `python -m scripts.analysis.verify_course_decoding outputs/course-decoding-v4` (và `outputs/course-decoding-v5`). Khảo sát v5 dựng bằng `python -m scripts.analysis.course_decoding_study --models gpt-wiki-v5 --bigram outputs/ngram-v4-r3/bigram.json.gz --context-length 256 --output outputs/course-decoding-v5`.

Bảng lục bát `w2-table.tex` dựng bằng `scripts.analysis.luc_bat_table` từ kết quả test trong `outputs/luc-bat-v4-20261209/test/`; ba dòng câu thật, văn tin tức và bigram giữ từ `outputs/w2-luc-bat-20261203/test/` và `outputs/luc-bat-metric-20261202/news-floor.json` vì dữ liệu, prompt và thước đo không đổi. Đầu tệp ghi SHA-256 của từng tệp nguồn. Gate nằm trong `gates.json` (toàn bộ test) và `gates-clean.json` (bỏ 17 khổ trùng corpus học trước). Lệnh dựng lại từ gốc repo:

```powershell
$T = "outputs/luc-bat-v4-20261209/test"
$W = "outputs/w2-luc-bat-20261203/test"
python -m scripts.analysis.luc_bat_table --row "Câu thật" "–" "$W/test-real.json" --row "Văn tin tức" "–" outputs/luc-bat-metric-20261202/news-floor.json --rule --row Bigram "lấy mẫu" "$W/ngram-bigram-sampling.json" --row "GPT-L chưa tinh chỉnh" "lấy mẫu" "$T/gpt-wiki-v4-base-sampling.json" --row "GPT-L tinh chỉnh" "lấy mẫu" "$T/gpt-ft-lr0.0003-s1201-sampling.json" "$T/gpt-ft-lr0.0003-s1202-sampling.json" --row "GPT-L tinh chỉnh" greedy "$T/gpt-ft-lr0.0003-s1201-greedy.json" "$T/gpt-ft-lr0.0003-s1202-greedy.json" --row "LSTM tinh chỉnh" "lấy mẫu" "$T/lstm-ft-lr0.003-s1201-sampling.json" "$T/lstm-ft-lr0.003-s1202-sampling.json" --row "LSTM tinh chỉnh" greedy "$T/lstm-ft-lr0.003-s1201-greedy.json" "$T/lstm-ft-lr0.003-s1202-greedy.json" --output outputs/w2-table-new.tex
```

Không thay số thủ công để làm đẹp kết quả. Khi cập nhật run phải chạy lại kiểm tra và dựng lại bảng/hình. Nguồn tham khảo chính được ghi trong `references.bib`.

Slide Beamer nằm trong `slides/slides.tex` (XeLaTeX hai lần; bản kèm ghi chú người nói dựng theo lệnh ở đầu tệp). PDF là `output/presentation/Nhom14_DeTai09-slides-beamer.pdf`.

Số liệu benchmark v2 (2.031 bài) và v3 (22.043 bài) cùng khảo sát decoding 29/11 không còn trong báo cáo; chúng được giữ trong `docs/RESULTS_MULTISEED.md` (v2), `docs/RESULTS_V3.md` (v3), `docs/COURSE_TECHNICAL.md` (khảo sát 29/11) và các thư mục kết quả tương ứng.
