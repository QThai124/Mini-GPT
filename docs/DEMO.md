# Demo viết tiếp văn bản — Nhóm 14

Đề tài 9: mô hình ngôn ngữ tiếng Việt với bigram, LSTM và GPT decoder-only. Nguyễn Đức Mạnh (24022394) phụ trách dữ liệu, tokenizer và baseline; Tống Quang Thái (24022450) phụ trách kiến trúc LSTM/GPT; Nguyễn Thiên Trường (24022480) phụ trách trainer, đánh giá, thí nghiệm và tích hợp. Tỉ lệ đóng góp dự kiến: mỗi người 1/3.

## Giao diện

Cài môi trường theo [START_HERE.md](../START_HERE.md), rồi mở `RUN_DEMO.cmd` hoặc:

```powershell
.venv\Scripts\python.exe -m scripts.demo_gui
```

Ứng dụng làm một việc: viết tiếp đoạn mở đầu bằng một mô hình, `gpt-wiki-v5`. Nhập đoạn mở đầu và bấm **Viết tiếp**. Có thể đổi độ dài tối đa (1–256 token mới, mặc định 64), bỏ chọn **Dừng ở cuối câu** để viết đủ độ dài, bấm **Dừng** khi đang sinh, sao chép hoặc lưu kết quả.

`gpt-wiki-v5` có cùng kiến trúc với `gpt-wiki-v4` (12 lớp, 27,7 triệu tham số). Nó được train lại từ đầu trên cùng tập Wikipedia với batch lớn hơn, rồi tinh chỉnh để viết tiếp theo một đoạn văn đặt trước đoạn mở đầu. Cách train, kết quả ba bộ test kín và giới hạn nằm ở [MODEL_CARD](MODEL_CARD.md#gpt-wiki-v5--mô-hình-viết-tiếp-của-ứng-dụng).

**Cách sinh.** Ứng dụng không lấy mẫu, nên cùng đoạn mở đầu luôn cho cùng văn bản.

- Khi có đoạn nguồn: greedy (mỗi bước chọn token có điểm cao nhất), phạt lặp 1,15, cấm lặp 3-gram token, chỉ nhận ký tự UTF-8 trọn vẹn. Ba luật giữ cho câu chép từ đoạn nguồn không bị hỏng: một 3-gram được viết đúng số lần đoạn nguồn có; một con số chỉ được viết khi nó đứng sau cùng ba token trong đoạn nguồn; token nối tiếp đúng chuỗi của đoạn nguồn được cộng điểm. Khi đoạn nguồn là một câu mở bằng chính đoạn mở đầu, mức cộng điểm cao hơn và chỉ tính ở chỗ đang chép.
- Khi không có đoạn nguồn: beam search rộng 4 trên cùng mô hình, vẫn với phạt lặp và cấm lặp.

Greedy có phạt lặp được chọn từ bản trước. Với `gpt-wiki-v4`, trên 30 prompt dev của bộ đo viết tiếp bách khoa, cách này lạc khuôn ở 20% câu sinh, so với 35,6% khi lấy mẫu T=0,8 (top-k 40, top-p 0,9, ba seed) và 28,9% khi T=0,5; greedy không có hai ràng buộc lặp rơi vào vòng lặp ở 3/30 prompt. Chi tiết và khoảng tin cậy ở [RESULTS_WIKI_EVAL.md](RESULTS_WIKI_EVAL.md#cách-sinh-của-ứng-dụng).

**Đoạn nguồn Wikipedia.** Khi có kho tra cứu `artifacts/knowledge/wiki-reference-v8` (227.086 bài), ứng dụng tìm bài Wikipedia của chủ thể trong đoạn mở đầu trước khi sinh. Đoạn tìm được đặt trước đoạn mở đầu, cách một dòng trống. Mô hình đọc nó như một đoạn văn trước đó, còn văn bản sinh chỉ gồm đoạn mở đầu và phần viết tiếp. Thanh trạng thái ghi «dựa trên đoạn đầu bài Wikipedia …» hoặc «dựa trên một câu của bài Wikipedia …», hoặc báo lý do không tra được và «mô hình tự viết».

Chủ thể được nhận theo các cách sau.

- Phần trước chữ "là": "Magnus Carlsen là". Vài từ nhỏ đứng giữa tên và "là" được bỏ khi tra: "Hà Nội hiện nay là".
- Tên ngắn, tên gọi khác và tên đổi hướng của Wikipedia: "Messi là" lấy bài Lionel Messi, "Sài Gòn là" lấy bài Thành phố Hồ Chí Minh, "London là" lấy bài Luân Đôn. Kho có bảng 318.902 tên đổi hướng và tên của 934.061 bài ngắn.
- Tên đứng sau từ chỉ loại: "Thành phố Hà Nội là" lấy bài Hà Nội.
- Tên gõ không dấu khi cả câu không có dấu: "Ha Noi la".
- Đoạn mở đầu không có "là" mà các từ đầu là tên một bài: "Bún chả gồm". Văn bản chỉ được giữ khi nó chép đúng đoạn nguồn; nếu không, ứng dụng viết như khi không có bài.

Đoạn được đặt trước là đoạn đầu bài. Khi đoạn mở đầu hỏi điều không có ở đoạn đầu, ứng dụng lấy một câu trong thân bài mở bằng chính các từ đó: "Sao Thổ có" cho câu về hệ thống vành đai của bài Sao Thổ. Khi không nhận ra chủ thể nhưng kho có một câu mở bằng đúng cả đoạn mở đầu, câu đó được dùng và thanh trạng thái ghi tên bài chứa nó: "Trong tương lai" cho một câu của bài Công nghệ pico. Câu như vậy đúng với bài của nó, nhưng có thể nói về một việc người gõ không định hỏi.

Tên của nhiều bài mà không bài nào được nhắc nhiều hơn hẳn thì không tra, và thanh trạng thái nêu vài bài cùng tên: "Python là". Câu có chủ thể là đại từ, như "Anh là người tốt" hay "Mẹ tôi là", không tra.

Ví dụ "Magnus Carlsen là" cho "một đại kiện tướng cờ vua người Na Uy, nguyên là nhà vô địch cờ vua nhanh thế giới và đương kim vô địch cờ vua chớp thế giới."; không có đoạn nguồn, mô hình viết "một nhà toán học người Thụy Điển."

**Kết quả đo.** Trên bộ test kín thứ ba (600 đoạn mở đầu "<tên bài> là" từ bài chưa dùng, rút không xét dạng đoạn đầu bài, luật niêm trước khi mở), bản hiện hành chép đúng câu định nghĩa ở 328/339 đoạn mở đầu có câu chuẩn, so với 7/339 của bản trước (`gpt-wiki-v4`, kho cũ, cách sinh cũ). Câu hỏng giảm từ 335 xuống 11 trên 600, câu có chi tiết ngoài đoạn nguồn từ 385 xuống 11. Trong 120 câu được đọc che nhãn mô hình, 112 câu được đọc là đúng ở cả hai lượt, so với 12 và 7 của bản trước; việc đọc này chưa phải người chấm độc lập. Số đo đầy đủ ở [MODEL_CARD](MODEL_CARD.md#gpt-wiki-v5--mô-hình-viết-tiếp-của-ứng-dụng). Bản trước, đo trên bộ test thứ ba của bộ đo bách khoa, ở [RESULTS_WIKI_EVAL.md](RESULTS_WIKI_EVAL.md#xác-nhận-trên-bộ-test-thứ-ba).

**Giới hạn cần biết khi trình diễn.**

- Phần đúng hơn là câu chép từ Wikipedia; mô hình không nhớ thêm gì. Không có đoạn nguồn thì mô hình vẫn viết sai: trong 60 câu viết không có đoạn nguồn được đọc, không câu nào đúng, giống `gpt-wiki-v4`. Ví dụ "Hôm nay trời" cho "mưa là một ngày trong năm của lịch Gregory."
- Bài không có câu mở giống đoạn mở đầu thì mô hình ghép và có thể bịa: "Lý Thái Tổ dời đô" cho "từ kinh đô Thăng Long đến thành phố Đà Nẵng ngày nay."; "Hà Nội có diện tích" cho một câu có số dân sai. Cần đối chiếu với bài ghi trên thanh trạng thái.
- Các cách nhận chủ thể ngoài dạng "<tên bài> là" (từ nhỏ trước "là", từ chỉ loại, câu trong thân bài, đoạn mở đầu không có "là") chỉ được kiểm trên đoạn mở đầu dev chưa dùng, chưa có test kín. Cách cuối chọn đúng bài ở 10/11 đoạn mở đầu theo nhãn, dưới ngưỡng 95% đã đặt.
- Tên gõ tự nhiên vẫn có thể ra bài khác, nên cần xem tên bài trên thanh trạng thái.
- Ứng dụng nạp bảng tên ngầm khi mở, mất khoảng 6–10 giây; trong lúc đó tên bài đúng vẫn tra được ngay.

### Khi thiếu mô hình hoặc kho hiện hành

Gói thiếu `gpt-wiki-v5` thì ứng dụng mở `gpt-wiki-v4`, rồi GPT-L v3, rồi GPT-L v2. Thiếu kho `wiki-reference-v8` thì ứng dụng đọc kho trước, `wiki-reference-v3-alias` (226.145 bài, không có bảng tên đổi hướng và kho câu thân bài). Thiếu cả hai kho thì mô hình tự viết. Với `gpt-wiki-v4` và kho trước, ứng dụng thiếu mô hình bám đoạn văn và các bảng tên của kho mới. Số đo có sẵn là của bản ứng dụng trước: trên bộ test thứ ba của bộ đo bách khoa, câu điền đúng tăng từ 49,0% lên 100% nhờ đoạn nguồn, nhưng 33/60 câu sinh có ít nhất một lỗi rõ so với chính đoạn nguồn. Tổ hợp mã hiện hành với mô hình và kho trước chỉ được kiểm là chạy được, chưa đo chất lượng.

## Viết đoạn mở đầu

Mô hình viết tiếp văn bản, không trả lời câu hỏi. Các mô hình của dự án học chủ yếu từ Wikipedia tiếng Việt, nên đoạn mở đầu hợp nhất là câu mở đầu kiểu bài bách khoa: tên chủ thể rồi "là", ví dụ "Nhà Hán là". Có thể nêu sẵn loại thực thể để chọn hướng viết tiếp, ví dụ "Sao Thổ là hành tinh" hay "Phở là một món ăn". Câu hỏi, lời chào hay câu tiếng Anh nằm ngoài kiểu văn bản mô hình đã học. Đoạn mở đầu có tên một chủ thể có bài Wikipedia cho kết quả tốt nhất, vì khi đó mô hình có đoạn nguồn để bám.

Khi không có đoạn nguồn, câu sinh hay mô tả chủ thể bằng khuôn mở đầu phổ biến của bài sơ khai: "là một xã thuộc…", "là một loài…", "là một bộ phim…". Trên 30 prompt dev của [bộ đo viết tiếp bách khoa](RESULTS_WIKI_EVAL.md), khi lấy mẫu T=0,8, GPT-L v3 rơi vào các khuôn này ở khoảng 60% câu sinh, `gpt-wiki-v4` ở khoảng 36%; với greedy có phạt lặp, `gpt-wiki-v4` còn 20%. `gpt-wiki-v5` sau tinh chỉnh nghiêng về khuôn địa danh hành chính nhiều hơn mô hình trước tinh chỉnh ([MODEL_CARD](MODEL_CARD.md#gpt-wiki-v5--mô-hình-viết-tiếp-của-ứng-dụng)).

**Cảnh báo ngoài miền.** Trước khi sinh, GUI và CLI tính NLL trung bình trên các token của chính đoạn mở đầu dưới mô hình đang dùng. Thanh trạng thái (CLI: stderr) hiện cảnh báo khi đoạn mở đầu khó đoán hơn 95% đoạn văn cùng nhóm độ dài cắt từ tập val của mô hình, hoặc khi có từ ba từ viết thường trở lên mà không có chữ tiếng Việt có dấu. Văn bản vẫn được sinh. Ngưỡng của từng mô hình nằm trong `inference/prompt_thresholds.json`, gắn với SHA-256 trọng số; mô hình không có ngưỡng thì không có cảnh báo. Trên nửa val không dùng để đặt ngưỡng, cảnh báo bật nhầm ở 5,4–8,3% đoạn văn thật, tùy mô hình.

## Chạy dòng lệnh

CLI dùng cùng mô hình và cùng cách sinh với ứng dụng. `--sample` chuyển sang lấy mẫu với `--temperature`, `--top-k`, `--top-p` và `--seed`; `--full-length` không dừng ở cuối câu; `--raw` tắt phạt lặp, cấm lặp và lọc UTF-8; `--next-token 10` in 10 token đứng đầu ngay sau đoạn mở đầu, theo xác suất thô (T=1) và sau xử lý. `--bundle` chọn bundle khác để đối chiếu. Như ứng dụng, CLI đặt đoạn nguồn trước đoạn mở đầu khi có kho và in tên bài, phần đã dùng và URL ra stderr; `--no-reference` tắt bước này, `--reference` chọn kho khác. Khi chủ thể không phải tên bài đúng, mỗi lần chạy CLI nạp lại bảng tên, mất khoảng 6–10 giây. Bảng của `--next-token` tính trên đoạn mở đầu, chưa có đoạn nguồn.

```powershell
.venv\Scripts\python.exe -m scripts.demo --prompt "Sao Thổ là hành tinh" --output results/wiki-v5.json
.venv\Scripts\python.exe -m scripts.demo --prompt "Sao Thổ là hành tinh" --sample --temperature 0.8 --top-k 40 --top-p 0.9 --seed 42 --output results/wiki-v5-sample.json
.venv\Scripts\python.exe -m scripts.demo --bundle artifacts/models/gpt-large-v2 --prompt "Trong tương lai" --full-length --raw --output results/course-v2-greedy.json
.venv\Scripts\python.exe -m scripts.demo --prompt "Sao Thổ là hành tinh" --next-token 10 --output results/wiki-v5-next-token.json
.venv\Scripts\python.exe -m scripts.demo --prompt "Magnus Carlsen là" --no-reference --output results/wiki-v5-no-passage.json
.venv\Scripts\python.exe -m scripts.demo --bundle artifacts/models/gpt-wiki-v4 --prompt "Magnus Carlsen là" --output results/wiki-v4.json
```

Logits tại mỗi vị trí gồm 8.192 giá trị; softmax tạo phân phối xác suất rồi greedy hoặc sampling chọn token tiếp theo. Temperature, top-k/top-p và giảm lặp ảnh hưởng văn bản sinh, không thay NLL/PPL đã đo bằng teacher forcing.

Kết quả JSON giữ prompt, tham số, token sinh và hash mô hình. Dùng cùng prompt, seed, độ dài và cấu hình khi đối chiếu. Không chỉ giữ các mẫu đẹp: mô hình còn sai kiến thức, chuyển chủ đề và lặp.

## Tái tạo kết quả

```powershell
.venv\Scripts\python.exe -m scripts.doctor --require-models --require-gui
.venv\Scripts\python.exe -m scripts.analysis.benchmark_v4 tables --source outputs/benchmark-v4-20261208 --output results/benchmark-v4-tables-new
.venv\Scripts\python.exe -m scripts.analysis.verify_course_decoding outputs/course-decoding-v4
.venv\Scripts\python.exe -m scripts.analysis.reproduce_course_tables --output results/course-tables-new
```

Lệnh thứ hai dựng lại bảng và hình chính của báo cáo (benchmark v4: bigram, LSTM, GPT-S/M/L, mỗi mạng ba seed) từ 12 hồ sơ đã lưu; vẽ hình cần `requirements-report.txt`, thêm `--no-plots` nếu chỉ cần bảng. Lệnh thứ ba kiểm 348 mẫu của khảo sát decoding v4 theo thiết kế viết trước và hash tệp. Lệnh cuối tính lại bảng benchmark v2, kiểm dữ liệu, số target, ngân sách, lựa chọn checkpoint và NLL/PPL. Các lệnh này không chạy lại huấn luyện. [COURSE_TECHNICAL.md](COURSE_TECHNICAL.md) có lệnh tính lại gate lục bát, chấm lại bundle v4 trên CPU, kiểm validation năm bundle v2 và tái tạo biểu đồ.

[Báo cáo](../report/README.md), [benchmark nhiều seed](RESULTS_MULTISEED.md), [dữ liệu](GROUPED_SPLIT.md) và [sampling](SAMPLING_STUDY.md) trình bày kết quả, điều kiện so sánh và giới hạn. Weights/corpus lớn được phân phối riêng; một bản clone mã nguồn không có sẵn đầy đủ mô hình.
