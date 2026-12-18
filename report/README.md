# Dựng báo cáo

Nguồn `mini-gpt.tex`, XeLaTeX, Times New Roman/Arial/Consolas. Style ACL và BibTeX lấy từ https://github.com/acl-org/acl-style-files (16/11/2026); giữ nguyên chú thích và nguồn gốc. Dùng chế độ `final` không ẩn danh theo đề môn học; không tuyên bố đây là bài được ACL chấp nhận.

Từ thư mục report chạy XeLaTeX, BibTeX, XeLaTeX hai lần. Bản PDF nộp có tên `Nhom14_DeTai09.pdf` và không lưu trong repo. Báo cáo dài 15 trang; nội dung chính kết thúc trang 8, phần sau gồm Limitations, đóng góp, khai báo công cụ và nguồn dữ liệu. Tài liệu tham khảo (trang 10) và hai phụ lục (từ trang 11) mỗi phần bắt đầu ở trang mới. Giới hạn 8 trang chỉ tính nội dung chính.

Mọi bảng nằm ngay trong `mini-gpt.tex`. Hình kiến trúc, đường validation (Hình 2) và hình theo số lớp (Hình 3) vẽ bằng TikZ; Hình 4 (attention, Phụ lục B) đọc `outputs/member-c-attention-20261202/attention-map.png`. Số liệu lấy từ hồ sơ đã lưu, không huấn luyện lại:

- Bảng 3, Bảng 11 và Hình 3: `mean` và `sd` (độ lệch chuẩn mẫu của ba seed) trong `outputs/benchmark-v4-tables/aggregate.json`. Hình 2: trung bình và độ lệch chuẩn mẫu của `val_nll` trong `curve.json` ba seed của từng mạng, thư mục `outputs/benchmark-v4-20261208/runs/`. Lệnh dưới dựng lại `aggregate.json`, hai bảng `results-table.tex`, `per-seed.tex` và hai hình PNG để đối chiếu:

```powershell
python -m scripts.analysis.benchmark_v4 tables --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tables-new
```

- Số của `gpt-wiki-v5` (test PPL 15,104 ± 0,037, validation PPL và test NLL ở Phụ lục A.2): mục `aggregates` "gpt-wiki-v5 recipe (fine-tuned), seeds 3101-3103" trong `outputs/gpt-wiki-v5-heldout/summary.json`; từng seed nằm trong `models` của cùng tệp.
- Bảng 6: cột `repetition_mean` (nhân 100, hai chữ số) của bảy profile trong `outputs/course-decoding-v4/summary.json`, cột `v5` trong `outputs/course-decoding-v5/summary.json`; kiểm khảo sát bằng `python -m scripts.analysis.verify_course_decoding outputs/course-decoding-v4` (và `outputs/course-decoding-v5`). Khảo sát v5 dựng bằng `python -m scripts.analysis.course_decoding_study --models gpt-wiki-v5 --bigram runs/benchmark-v4/bigram/bigram.json.gz --context-length 256 --output outputs/course-decoding-v5`; bigram này do `python -m scripts.training.bigram_v4 fit --out runs/benchmark-v4/bigram` tạo (xem `docs/TRAINING_GUIDE.md`), SHA-256 `42f04944e47940fa53a1c5ddb732119a31e21661e4956f49a0329b82bf20b34f` như trong `outputs/benchmark-v4-20261208/bigram/validation.json`.
- Điểm đọc từng mô hình (Phụ lục B.2): cộng `grammar`, `prompt_connection` và `coherence` trong `outputs/course-decoding-v4/reading-assessment.json` theo mô hình, ghép mã mẫu với `outputs/course-decoding-v4/reading-map.json`.
- Dữ liệu fine-tune ở mục 3.5 (101.231 ví dụ từ 44.376 bài, 10.061 ví dụ có câu đích ngoài đoạn trích, 79% câu đích nguyên văn): manifest và audit của bộ `runs/passage-v3` dựng theo `experiments/README.md`.
- Bảng 4, Bảng 7 và các điều kiện A1–A5, C1, D1–D4 của Bảng 10 (bộ test ứng dụng thứ ba): số đếm tự động trong `outputs/app-test3-20261212/automatic.json`; tên ô và các trường giải thích ở `outputs/app-test3-20261212/README.md`. Số của hai lượt đọc không nằm trong tệp này.
- Bảng 5 (lục bát): xem đoạn dưới.

Bảng 5 lấy từ bảng do `scripts.analysis.luc_bat_table` dựng từ kết quả test trong `outputs/luc-bat-v4-20261209/test/`; ba dòng câu thật, văn tin tức và bigram giữ từ `outputs/w2-luc-bat-20261203/test/` và `outputs/luc-bat-metric-20261202/news-floor.json` vì dữ liệu, prompt và thước đo không đổi. Đầu tệp ghi SHA-256 của từng tệp nguồn. Gate nằm trong `gates.json` (toàn bộ test) và `gates-clean.json` (bỏ 17 khổ trùng corpus học trước). Lệnh dựng lại từ gốc repo:

```powershell
$T = "outputs/luc-bat-v4-20261209/test"
$W = "outputs/w2-luc-bat-20261203/test"
python -m scripts.analysis.luc_bat_table --row "Câu thật" "–" "$W/test-real.json" --row "Văn tin tức" "–" outputs/luc-bat-metric-20261202/news-floor.json --rule --row Bigram "lấy mẫu" "$W/ngram-bigram-sampling.json" --row "GPT-L chưa tinh chỉnh" "lấy mẫu" "$T/gpt-wiki-v4-base-sampling.json" --row "GPT-L tinh chỉnh" "lấy mẫu" "$T/gpt-ft-lr0.0003-s1201-sampling.json" "$T/gpt-ft-lr0.0003-s1202-sampling.json" --row "GPT-L tinh chỉnh" greedy "$T/gpt-ft-lr0.0003-s1201-greedy.json" "$T/gpt-ft-lr0.0003-s1202-greedy.json" --row "LSTM tinh chỉnh" "lấy mẫu" "$T/lstm-ft-lr0.003-s1201-sampling.json" "$T/lstm-ft-lr0.003-s1202-sampling.json" --row "LSTM tinh chỉnh" greedy "$T/lstm-ft-lr0.003-s1201-greedy.json" "$T/lstm-ft-lr0.003-s1202-greedy.json" --output results/w2-table-new.tex
```

Fine-tuning lục bát dùng `scripts.training.run_w2_gpt` trên GPU CUDA. Mỗi lệnh thử ba learning rate với seed 1201, chọn theo validation NLL rồi chạy lại seed 1202 (`selection.json` trong thư mục `--root`). Nhánh GPT-L khởi tạo từ `artifacts/models/gpt-wiki-v4/model.pt`, có trong [release `assets-gpt-wiki-v4-20261208`](https://github.com/QThai124/Mini-GPT/releases/tag/assets-gpt-wiki-v4-20261208) (`Mini-GPT-gpt-wiki-v4-assets-20261208.zip`, SHA-256 `0cf9aa15ffb834868752656ebdc1a45d5756d353116de66eff91c504a6e9f19e`); bundle này cũng là dòng "GPT-L chưa tinh chỉnh" của Bảng 5. Nhánh LSTM khởi tạo từ `last.pt` của run `lstm-s3101` trong benchmark v4; checkpoint huấn luyện không phân phối kèm repo.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
python -m scripts.training.run_w2_gpt --config configs/experiments/w2_gpt_kieu_v4.json --init artifacts/models/gpt-wiki-v4/model.pt --root runs/luc-bat-v4/gpt
python -m scripts.training.run_w2_gpt --config configs/experiments/w2_lstm_kieu_v4.json --init runs/benchmark-v4/runs/lstm-s3101/last.pt --root runs/luc-bat-v4/lstm --grid 0.0003 0.001 0.003
```

Dòng bigram của Bảng 5 (`$W/ngram-bigram-sampling.json`) là đầu ra của `scripts.analysis.luc_bat_ngram` với mô hình mặc định `outputs/luc-bat-baseline-20261202/bigram.json.gz`; trường `model` trong tệp đã lưu ghi đường dẫn trên máy chạy, SHA-256 trùng với tệp này. Bảng 13 lấy `prompt_dependence.distinct_share` (cột tỷ lệ) và `shares_4_syllable_run_with_train` nhân số mẫu (cột cuối) của từng run sampling trong `outputs/luc-bat-v4-20261209/test/diagnostics.json`. Hai lệnh dưới cho lại các tệp này:

```powershell
$T = "outputs/luc-bat-v4-20261209/test"
python -m scripts.analysis.luc_bat_ngram --split test --open-test --profile sampling --output results/luc-bat-bigram-sampling-new.json
python -m scripts.analysis.luc_bat_diagnostics --split datasets/luc-bat-20261202/prepared/test.jsonl --train datasets/luc-bat-20261202/prepared/train.jsonl "$T/gpt-wiki-v4-base-sampling.json" "$T/gpt-ft-lr0.0003-s1201-sampling.json" "$T/gpt-ft-lr0.0003-s1202-sampling.json" "$T/lstm-ft-lr0.003-s1201-sampling.json" "$T/lstm-ft-lr0.003-s1202-sampling.json" "$T/gpt-ft-lr0.0003-s1201-greedy.json" "$T/gpt-ft-lr0.0003-s1202-greedy.json" "$T/lstm-ft-lr0.003-s1201-greedy.json" "$T/lstm-ft-lr0.003-s1202-greedy.json" "$T/gpt-wiki-v4-base-greedy.json" --flagged outputs/luc-bat-v4-20261209/flagged-stanzas.json --output results/luc-bat-diagnostics-new.json
```

Số attention ở Phụ lục B nằm trong `outputs/member-c-attention-20261202/attention-summary.json`, kèm hình `attention-map.png`. Tệp này là đầu ra của `scripts.analysis.attention_map --bundle <bundle> --samples <mẫu> --packet <gói đọc mù> --mapping <bảng giải mã nhãn> --reviews <phiếu đọc A> <phiếu đọc B> --output <thư mục mới>` trên GPT 6 lớp `gpt-continuation-6x512` và 56 mẫu đã đọc. Bundle, mẫu và phiếu đọc không có trong repo hay release; tệp kết quả ghi SHA-256 của từng đầu vào.

Không thay số thủ công để làm đẹp kết quả. Khi cập nhật run phải chạy lại kiểm tra và dựng lại bảng/hình. Nguồn tham khảo chính được ghi trong `references.bib`.

Slide Beamer nằm trong `slides/slides.tex` (XeLaTeX hai lần; bản kèm ghi chú người nói dựng theo lệnh ở đầu tệp). Bản PDF `Nhom14_DeTai09-slides-beamer.pdf` không lưu trong repo.

Số liệu benchmark v2 (2.031 bài) và v3 (22.043 bài) không còn trong báo cáo; chúng được giữ trong `docs/RESULTS_MULTISEED.md` (v2), `docs/RESULTS_V3.md` (v3) và các thư mục kết quả tương ứng.
