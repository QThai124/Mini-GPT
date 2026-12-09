# Demo viết tiếp văn bản — Nhóm 14

Đề tài 9: mô hình ngôn ngữ tiếng Việt với bigram, LSTM và GPT decoder-only. Nguyễn Đức Mạnh (24022394) phụ trách dữ liệu, tokenizer và baseline; Tống Quang Thái (24022450) phụ trách kiến trúc LSTM/GPT; Nguyễn Thiên Trường (24022480) phụ trách trainer, đánh giá, thí nghiệm và tích hợp. Tỉ lệ đóng góp dự kiến: mỗi người 1/3.

## Giao diện

Cài môi trường theo [START_HERE.md](../START_HERE.md), rồi mở `RUN_DEMO.cmd` hoặc:

```powershell
.venv\Scripts\python.exe -m scripts.demo_gui
```

Ứng dụng làm một việc: viết tiếp đoạn mở đầu bằng một mô hình, `gpt-wiki-v4`. Nhập đoạn mở đầu và bấm **Viết tiếp**. Có thể đổi độ dài tối đa (1–256 token mới), bỏ chọn **Dừng ở cuối câu** để viết đủ độ dài, bấm **Dừng** khi đang sinh, sao chép hoặc lưu kết quả. Gói thiếu `gpt-wiki-v4` thì ứng dụng mở GPT-L v3, rồi GPT-L v2.

`gpt-wiki-v4` có cùng kiến trúc với v3 nhưng học từ đầu trên tập Wikipedia mở rộng. Trên [bộ đo viết tiếp bách khoa](RESULTS_WIKI_EVAL.md), mô hình này chọn đúng sự thật nhiều hơn v3 ([MODEL_CARD](MODEL_CARD.md)).

**Cách sinh.** Ứng dụng dùng greedy (mỗi bước chọn token có xác suất cao nhất), phạt lặp 1,15, cấm lặp 3-gram token và chỉ nhận ký tự UTF-8 trọn vẹn. Cùng đoạn mở đầu luôn cho cùng văn bản. Trên 30 prompt dev của bộ đo viết tiếp bách khoa, cách này lạc khuôn ở 20% câu sinh, so với 35,6% khi lấy mẫu T=0,8 (top-k 40, top-p 0,9, ba seed) và 28,9% khi T=0,5. Câu đầu nêu đúng loại chủ thể ở 41,4% câu, so với 26,4% và 33,3%. Greedy không có hai ràng buộc lặp rơi vào vòng lặp ở 3/30 prompt, ví dụ "nhà soạn nhạc, nhà soạn nhạc, …"; có ràng buộc thì cả 30 câu kết thúc trong 48 token và tỷ lệ lạc khuôn giữ nguyên. Chi tiết và khoảng tin cậy ở [RESULTS_WIKI_EVAL.md](RESULTS_WIKI_EVAL.md#cách-sinh-của-ứng-dụng).

**Đoạn nguồn Wikipedia.** Khi có kho tra cứu `artifacts/knowledge/wiki-reference-v3-alias`, ứng dụng tìm bài Wikipedia của chủ thể trong đoạn mở đầu trước khi sinh. Chủ thể là phần trước chữ "là", hoặc các từ viết hoa ở đầu câu. Đoạn đầu bài được đặt trước đoạn mở đầu, cách một dòng trống. Mô hình đọc nó như một đoạn văn trước đó, còn văn bản sinh chỉ gồm đoạn mở đầu và phần viết tiếp. Thanh trạng thái ghi tên bài đã dùng, hoặc báo không tìm được bài và mô hình tự viết. Ngoài tên bài đúng, ứng dụng nhận tên ngắn ("Messi là" lấy bài Lionel Messi), tên gọi khác ghi ở câu đầu bài ("Sài Gòn là" lấy bài Thành phố Hồ Chí Minh) và tên gõ không dấu khi cả câu không có dấu ("Ha Noi la"). Tên có nhiều bài mà không bài nào được nhắc nhiều hơn hẳn thì bỏ qua. Câu có chủ thể là đại từ, như "Anh là người tốt" hay "Mẹ tôi là", không tra. Ví dụ "Magnus Carlsen là" cho "một trong những kỳ thủ cờ vua có nhiều thành tích nhất thế giới."; không có đoạn nguồn, mô hình viết "một nhà soạn nhạc, nghệ sĩ dương cầm người Đức."

Trên dev, đoạn nguồn tăng tỷ lệ câu điền đúng từ 68,3% lên 98,3% và giảm lạc khuôn từ 20% xuống 0%. Bộ test thứ ba, mở một lần theo bản khóa, xác nhận kết quả này: câu điền đúng tăng từ 49,0% lên 100%, lạc khuôn giảm từ 21,7% xuống 0%, câu nêu đúng loại chủ thể tăng từ 34,5% lên 77,6% ([chi tiết](RESULTS_WIKI_EVAL.md#xác-nhận-trên-bộ-test-thứ-ba)). Đáp án của các câu điền nằm sẵn trong đoạn nguồn. Phần đúng hơn đến từ đoạn Wikipedia; mô hình không nhớ thêm gì. Câu sinh vẫn có thể ngược đoạn nguồn hoặc bịa số liệu: trên bộ test, 33/60 câu có ít nhất một lỗi rõ so với đoạn nguồn, nên cần đối chiếu với bài đã ghi. Tên gõ tự nhiên có thể ra bài khác, ví dụ "London là" ra nhà văn Jack London, nên cần xem tên bài trên thanh trạng thái ([cách tra và kết quả đo](RESULTS_WIKI_EVAL.md#tra-tên-chủ-thể-gõ-tự-nhiên)). Ứng dụng dựng bảng tên của mọi bài ngầm khi mở, mất khoảng 6–10 giây; trong lúc đó tên bài đúng vẫn tra được ngay. Không có kho thì ứng dụng viết như trước.

## Viết đoạn mở đầu

Mô hình viết tiếp văn bản, không trả lời câu hỏi. GPT v2/v3 và `gpt-wiki-v4` học chủ yếu từ Wikipedia tiếng Việt, nên đoạn mở đầu hợp nhất là câu mở đầu kiểu bài bách khoa: tên chủ thể rồi "là", ví dụ "Nhà Hán là". Có thể nêu sẵn loại thực thể để chọn hướng viết tiếp, ví dụ "Sao Thổ là hành tinh" hay "Phở là một món ăn". Câu hỏi, lời chào hay câu tiếng Anh nằm ngoài kiểu văn bản mô hình đã học.

Câu sinh vẫn hay mô tả chủ thể bằng khuôn mở đầu phổ biến của bài sơ khai: "là một xã thuộc…", "là một loài…", "là một bộ phim…". Trên 30 prompt dev của [bộ đo viết tiếp bách khoa](RESULTS_WIKI_EVAL.md), khi lấy mẫu T=0,8, GPT-L v3 rơi vào các khuôn này ở khoảng 60% câu sinh, `gpt-wiki-v4` ở khoảng 36%; với cách sinh của ứng dụng, `gpt-wiki-v4` còn 20%. Với v3, greedy lạc khuôn nhiều hơn lấy mẫu; với `gpt-wiki-v4` thì ngược lại.

**Cảnh báo ngoài miền.** Trước khi sinh, GUI và CLI tính NLL trung bình trên các token của chính đoạn mở đầu dưới mô hình đang dùng. Thanh trạng thái (CLI: stderr) hiện cảnh báo khi đoạn mở đầu khó đoán hơn 95% đoạn văn cùng nhóm độ dài cắt từ tập val của mô hình, hoặc khi có từ ba từ viết thường trở lên mà không có chữ tiếng Việt có dấu. Văn bản vẫn được sinh. Ngưỡng của từng mô hình nằm trong `inference/prompt_thresholds.json`, gắn với SHA-256 trọng số; mô hình không có ngưỡng thì không có cảnh báo. Trên nửa val không dùng để đặt ngưỡng, cảnh báo bật nhầm ở 5,4–8,3% đoạn văn thật, tùy mô hình.

## Chạy dòng lệnh

CLI dùng cùng mô hình và cùng cách sinh với ứng dụng. `--sample` chuyển sang lấy mẫu với `--temperature`, `--top-k`, `--top-p` và `--seed`; `--full-length` không dừng ở cuối câu; `--raw` tắt phạt lặp, cấm lặp và lọc UTF-8; `--next-token 10` in 10 token đứng đầu ngay sau đoạn mở đầu, theo xác suất thô (T=1) và sau xử lý. `--bundle` chọn bundle khác để đối chiếu. Như ứng dụng, CLI đặt đoạn nguồn trước đoạn mở đầu khi có kho và in tên bài, URL ra stderr; `--no-reference` tắt bước này, `--reference` chọn kho khác. Khi chủ thể không phải tên bài đúng, mỗi lần chạy CLI dựng lại bảng tên, mất khoảng 6–10 giây. Bảng của `--next-token` tính trên đoạn mở đầu, chưa có đoạn nguồn.

```powershell
.venv\Scripts\python.exe -m scripts.demo --prompt "Sao Thổ là hành tinh" --output results/wiki-v4.json
.venv\Scripts\python.exe -m scripts.demo --prompt "Sao Thổ là hành tinh" --sample --temperature 0.8 --top-k 40 --top-p 0.9 --seed 42 --output results/wiki-v4-sample.json
.venv\Scripts\python.exe -m scripts.demo --bundle artifacts/models/gpt-large-v2 --prompt "Trong tương lai" --full-length --raw --output results/course-v2-greedy.json
.venv\Scripts\python.exe -m scripts.demo --prompt "Sao Thổ là hành tinh" --next-token 10 --output results/wiki-v4-next-token.json
.venv\Scripts\python.exe -m scripts.demo --prompt "Magnus Carlsen là" --no-reference --output results/wiki-v4-no-passage.json
```

Logits tại mỗi vị trí gồm 8.192 giá trị; softmax tạo phân phối xác suất rồi greedy hoặc sampling chọn token tiếp theo. Temperature, top-k/top-p và giảm lặp ảnh hưởng văn bản sinh, không thay NLL/PPL đã đo bằng teacher forcing.

Kết quả JSON giữ prompt, tham số, token sinh và hash mô hình. Dùng cùng prompt, seed, độ dài và cấu hình khi đối chiếu. Không chỉ giữ các mẫu đẹp: mô hình còn sai kiến thức, chuyển chủ đề và lặp.

## Tái tạo kết quả

```powershell
.venv\Scripts\python.exe -m scripts.doctor --require-models --require-gui
.venv\Scripts\python.exe -m scripts.analysis.reproduce_course_tables --output results/course-tables-new
```

Bảng được tính lại từ 12 hồ sơ đã lưu, kiểm dữ liệu, số target, ngân sách, lựa chọn checkpoint và NLL/PPL. Lệnh này không chạy lại huấn luyện. [COURSE_TECHNICAL.md](COURSE_TECHNICAL.md) hướng dẫn kiểm validation từ năm bundle và tái tạo biểu đồ.

[Báo cáo](../report/README.md), [benchmark nhiều seed](RESULTS_MULTISEED.md), [dữ liệu](GROUPED_SPLIT.md) và [sampling](SAMPLING_STUDY.md) trình bày kết quả, điều kiện so sánh và giới hạn. Weights/corpus lớn được phân phối riêng; một bản clone mã nguồn không có sẵn đầy đủ mô hình.
