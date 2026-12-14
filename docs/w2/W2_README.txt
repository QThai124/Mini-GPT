W2 — THIẾT KẾ ĐÃ KHÓA VÀ SCRIPT SINH/CHẤM (03/12/2026)

Chạy các lệnh tại thư mục gốc repository. Thước đo nằm trong
`evaluate/luc_bat.py`.

W2_DESIGN.md: toàn bộ giá trị huấn luyện, sinh, chọn checkpoint, gate và thời
điểm mở test. Không chỉnh sau khi bắt đầu huấn luyện.

scripts/analysis/luc_bat_generate.py: sinh câu 8 theo mục 4 của thiết kế và chấm bằng
evaluate.luc_bat. Chạy được với checkpoint GPT và LSTM (best.pt của trainer
hoặc model.pt trong artifacts/models). Kiểm hash tokenizer, split, train
trước khi chạy; từ chối split test nếu thiếu --open-test; không ghi đè tệp
kết quả có sẵn.

Lệnh (gốc repo, PYTHONPATH trỏ vào gốc repo):
python -X utf8 -m unittest tests.test_luc_bat tests.test_luc_bat_generate -v
python -X utf8 -m scripts.analysis.luc_bat_generate --checkpoint <best.pt> --split val --output <tệp mới>.json
python -X utf8 -m scripts.analysis.luc_bat_generate --checkpoint <best.pt> --split val --profile greedy --output <tệp mới>.json
So sánh hai lượt trên cùng prompt: scripts.analysis.luc_bat_generate.paired_bootstrap
với summary.per_prompt của hai tệp kết quả.

Đã kiểm cơ chế trên CPU với 5 prompt val: GPT-L v2 gốc, LSTM v2 gốc và một
checkpoint huấn luyện 2 bước đều nạp và sinh được. Đây chỉ là kiểm cơ chế,
không phải kết quả val.

GPT tinh chỉnh dùng scripts/train_quality.py (nạp trọng số, optimizer mới);
đã chạy 2 bước trên CPU với manifest Kiều: val chấm đủ 3.300 target.
train_quality.py chỉ hỗ trợ GPT; LSTM cần đường nạp trọng số riêng với cùng
TrainConfig, lịch LR và cách chọn best.pt.
