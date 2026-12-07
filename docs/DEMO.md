# Demo viết tiếp văn bản — Nhóm 14

Đề tài 9: mô hình ngôn ngữ tiếng Việt với bigram, LSTM và GPT decoder-only. Nguyễn Đức Mạnh (24022394) phụ trách dữ liệu, tokenizer và baseline; Tống Quang Thái (24022450) phụ trách kiến trúc LSTM/GPT; Nguyễn Thiên Trường (24022480) phụ trách trainer, đánh giá, thí nghiệm và tích hợp. Tỉ lệ đóng góp dự kiến: mỗi người 1/3.

## Giao diện

Cài môi trường theo [START_HERE.md](../START_HERE.md), rồi mở `RUN_COURSE_DEMO.cmd` hoặc:

```powershell
.venv\Scripts\python.exe -m scripts.demo_gui --course
```

Chọn LSTM, GPT-S/M/L v2 hoặc GPT-L v3; nhập đoạn mở đầu và bấm **Viết tiếp**. V3 tiếp tục học từ GPT-L tự huấn luyện của nhóm. GUI cho đổi mô hình, cách sinh, số token mới, seed và temperature. Chế độ ít lặp cố định top-k=40, top-p=0.9; CLI cho đặt đầy đủ tham số.

Ứng dụng đầy đủ (`.venv\Scripts\python.exe -m scripts.demo_gui`, không có `--course`) mở sẵn mô hình hỏi đáp nếu đã cài: `gpt-instruction-v5`, nếu không có thì `gpt-instruction-v4` ([kết quả v5](RESULTS_INSTRUCTION_V5.md)). Nếu không có mô hình hỏi đáp, ứng dụng mở `gpt-wiki-v4`, rồi đến GPT-L v3 và GPT-L v2, tùy bundle nào có trong `artifacts/models`. `gpt-wiki-v4` có cùng kiến trúc với v3 nhưng học từ đầu trên tập Wikipedia mở rộng. Trên [bộ đo viết tiếp bách khoa](RESULTS_WIKI_EVAL.md), mô hình này chọn đúng sự thật nhiều hơn v3 ([MODEL_CARD](MODEL_CARD.md)). Chế độ môn học giữ năm mô hình trên.

## Viết đoạn mở đầu

Mô hình viết tiếp văn bản, không trả lời câu hỏi. GPT v2/v3 và `gpt-wiki-v4` học chủ yếu từ Wikipedia tiếng Việt, nên đoạn mở đầu hợp nhất là câu mở đầu kiểu bài bách khoa: tên chủ thể rồi "là", ví dụ "Nhà Hán là". Có thể nêu sẵn loại thực thể để chọn hướng viết tiếp, ví dụ "Sao Thổ là hành tinh" hay "Phở là một món ăn". Danh sách **Prompt mẫu** có các câu kiểu này. Nhóm Tin tức và Truyện hợp với `gpt-continuation-6x512`, mô hình học chủ yếu văn bản tin tức. Câu hỏi, lời chào hay câu tiếng Anh nằm ngoài kiểu văn bản mô hình đã học.

Câu sinh vẫn hay mô tả chủ thể bằng khuôn mở đầu phổ biến của bài sơ khai: "là một xã thuộc…", "là một loài…", "là một bộ phim…". Trên 30 prompt dev của [bộ đo viết tiếp bách khoa](RESULTS_WIKI_EVAL.md), GPT-L v3 rơi vào các khuôn này ở khoảng 60% câu sinh, `gpt-wiki-v4` ở khoảng 36%. Đổi temperature từ 0,3 đến 0,8 không làm giảm tỷ lệ này; greedy lạc khuôn nhiều hơn lấy mẫu.

**Cảnh báo ngoài miền.** Trước khi sinh, GUI và CLI tính NLL trung bình trên các token của chính đoạn mở đầu dưới mô hình đang chọn. Thanh trạng thái (CLI: stderr) hiện cảnh báo khi đoạn mở đầu khó đoán hơn 95% đoạn văn cùng nhóm độ dài cắt từ tập val của mô hình, hoặc khi có từ ba từ viết thường trở lên mà không có chữ tiếng Việt có dấu. Văn bản vẫn được sinh. Ngưỡng của từng mô hình nằm trong `inference/prompt_thresholds.json`, gắn với SHA-256 trọng số; mô hình không có ngưỡng thì không có cảnh báo. Trên nửa val không dùng để đặt ngưỡng, cảnh báo bật nhầm ở 5,4–8,3% đoạn văn thật, tùy mô hình.

**Xác suất token tiếp theo.** Nút **Xem token tiếp theo** hiện các token đứng đầu ngay sau đoạn mở đầu, gồm 10 token cao nhất theo xác suất thô (softmax của logits, T=1) và 10 token cao nhất sau temperature, top-k, top-p, phạt lặp và cấm lặp của cách sinh đang chọn, kèm entropy hai phân phối. Dòng tô màu là token greedy sẽ chọn, hoặc token có xác suất cao nhất khi lấy mẫu; dòng chữ xám có xác suất 0 sau xử lý. Khi bảng đang mở, mỗi lần **Viết tiếp** cũng cập nhật bảng. Ở CLI dùng `--next-token 10`.

**Đối chiếu Wikipedia.** Ứng dụng đầy đủ (mở không có `--course`) có thêm nút này khi có kho tra cứu: nó tìm chủ thể của đoạn mở đầu trong thẻ **Tra cứu có nguồn** để so câu sinh với đoạn nguồn nguyên văn ([REFERENCE_SEARCH.md](REFERENCE_SEARCH.md)).

## Chạy dòng lệnh

Không có `--bundle`, CLI dùng `gpt-wiki-v4` nếu đã cài, nếu không thì dùng `gpt-quality-v3`, sau đó `gpt-large-v2`. Các lệnh môn học dưới đây ghi rõ `--bundle` nên không đổi.

```powershell
.venv\Scripts\python.exe -m scripts.demo --prompt "Sao Thổ là hành tinh" --tokens 48 --seed 42 --output results/wiki-v4.json
.venv\Scripts\python.exe -m scripts.demo --bundle artifacts/models/gpt-quality-v3 --prompt "Trong tương lai" --tokens 48 --temperature 0.8 --top-k 40 --top-p 0.9 --seed 42 --output results/course-v3.json
.venv\Scripts\python.exe -m scripts.demo --bundle artifacts/models/gpt-large-v2 --prompt "Trong tương lai" --tokens 48 --greedy --raw --output results/course-v2-greedy.json
.venv\Scripts\python.exe -m scripts.demo --bundle artifacts/models/gpt-quality-v3 --prompt "Sao Thổ là hành tinh" --next-token 10 --output results/course-v3-next-token.json
```

`--raw` tắt ràng buộc giảm lặp/UTF-8 của demo. Logits tại mỗi vị trí gồm 8.192 giá trị; softmax tạo phân phối xác suất rồi greedy hoặc sampling chọn token tiếp theo. Temperature, top-k/top-p và giảm lặp ảnh hưởng văn bản sinh, không thay NLL/PPL đã đo bằng teacher forcing.

Kết quả JSON giữ prompt, tham số, token sinh và hash mô hình. Dùng cùng prompt, seed, độ dài và cấu hình khi đối chiếu. Không chỉ giữ các mẫu đẹp: mô hình còn sai kiến thức, chuyển chủ đề và lặp.

## Tái tạo kết quả

```powershell
.venv\Scripts\python.exe -m scripts.doctor --require-models --require-gui
.venv\Scripts\python.exe -m scripts.reproduce_course_tables --output results/course-tables-new
```

Bảng được tính lại từ 12 hồ sơ đã lưu, kiểm dữ liệu, số target, ngân sách, lựa chọn checkpoint và NLL/PPL. Lệnh này không chạy lại huấn luyện. [COURSE_TECHNICAL.md](COURSE_TECHNICAL.md) hướng dẫn kiểm validation từ năm bundle và tái tạo biểu đồ.

[Báo cáo](../report/README.md), [benchmark nhiều seed](RESULTS_MULTISEED.md), [dữ liệu](GROUPED_SPLIT.md) và [sampling](SAMPLING_STUDY.md) trình bày kết quả, điều kiện so sánh và giới hạn. Weights/corpus lớn được phân phối riêng; một bản clone mã nguồn không có sẵn đầy đủ mô hình.
