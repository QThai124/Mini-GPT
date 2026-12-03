DỮ LIỆU LỤC BÁT — PHẦN A, 02/12/2026

Nguồn: Truyện Kiều, Nguyễn Du, Wikisource tiếng Việt, revision 206607.
https://vi.wikisource.org/w/index.php?oldid=206607
Trang nguồn đánh dấu tác phẩm gốc PD-old (phạm vi công cộng).
Bản chép/đóng góp Wikisource: ghi công Nguyễn Du và cộng đồng Wikisource;
giấy phép liên kết ở chân trang là CC BY-SA 4.0:
https://creativecommons.org/licenses/by-sa/4.0/
Phần văn bản xử lý ở đây được chia sẻ theo CC BY-SA 4.0 cho các quyền áp dụng.
Không đưa chú giải hoặc bản biên soạn hiện đại khác vào dữ liệu.

Thay đổi: chỉ lấy phần poem; bỏ số câu; NFC; chuẩn hóa khoảng trắng trong
dòng; giữ dấu câu/nguyên văn; ghép từng cặp 6/8 thành một mẫu hai dòng.
Giữ raw JSON, URL revision và SHA-256 trong prepared/manifest.json.

Chia theo thứ tự câu gốc 80/10/10 TRƯỚC lọc; không shuffle câu.
Bỏ hai cặp mỗi phía của hai ranh giới (8 khổ); bỏ 2 khổ validation có dòng
trùng chuẩn hóa với train. Không có dòng chuẩn hóa trùng giữa các tập.
Train: 1.299 khổ, 26.631 token nội dung, 27.930 target kể cả EOS.
Val: 157 khổ, 3.143 token nội dung, 3.300 target kể cả EOS.
Test: 161 khổ, 3.223 token nội dung, 3.384 target kể cả EOS.
Tokenizer v2 giữ nguyên 8.192 token, SHA-256 491bd90f00cab53cd7909ffee6f595c488faa5a5069190396913c56a763ef305.
Context128; NextTokenDataset thêm BOS/EOS mỗi khổ; target padding=-100.

Tái tạo từ raw đã lưu (chọn thư mục output mới):
python -m data.prepare_luc_bat --output tmp/luc-bat-rebuild
Huấn luyện baseline, không mở test (chọn output mới):
python -m data.run_ngram_baseline --manifest datasets/luc-bat-20261202/prepared/manifest.json --output-dir outputs/luc-bat-baseline-new --validation-only
Kiểm cơ chế dữ liệu:
python -m unittest tests.test_luc_bat_data tests.test_ngram_validation_only -v
Cần requirements-data.txt để đọc lại nguồn wikitext.

Baseline đã lưu tại outputs/luc-bat-baseline-20261202: alpha0,1;
chọn k20 trong [1,5,20] bằng validation; PPL validation166,2832.
Đây là PPL theo token BPE, không phải điểm vần/thanh hay PPL test.

Chưa mở thí nghiệm LSTM/GPT: cần Trường chốt thước đo vần/thanh,
decoder, 2 seed, target budget và checkpoint LSTM-v2/GPT-L-v2.
Không tự đánh dấu experiment_ready. Việc kiểm dữ liệu không thay việc
khóa metric/gate theo kế hoạch W2. Test đã chuẩn bị nhưng chưa chấm.

Giới hạn: mới có một tác phẩm; split theo khối đo khả năng tiếp tục trong
cùng tác phẩm, không chứng minh khái quát sang tác giả khác. Đã đối chiếu
với corpus v2 nhận từ Trường: không thấy dòng/cặp thơ trùng chuẩn hóa.
Chi tiết và phạm vi: outputs/ab-followup-20261202/kieu-pretrain-overlap.json.
Manifest giữ nguyên byte của lúc dựng để bảo toàn provenance baseline;
trạng thái pending trong manifest cần đọc cùng biên bản kiểm mới này.
Chưa dùng luật vần/thanh để lọc mẫu; không khẳng định metric đạt gần100%.
