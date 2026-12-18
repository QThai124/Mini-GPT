# Kết quả Mini-GPT v4 — 16/11/2026

Các kết quả v4 trong tài liệu này thuộc [hồ sơ lịch sử](https://github.com/QThai124/Mini-GPT/tree/157910fb77d59c784e569f2393d99563928df296/outputs/instruction-v4-results). Các đường dẫn tương đối tới kết quả cũ được đọc trong snapshot đó. Báo cáo hiện hành dùng [kiểm định instruction v5](RESULTS_INSTRUCTION_V5.md), có đầy đủ đối chứng v4 trong cùng bộ test.

V4 tiếp tục mô hình do dự án tự huấn luyện để trả lời định nghĩa ngắn và đọc đoạn văn người dùng cung cấp. Đường sinh câu trả lời dùng trực tiếp trọng số, không tìm kiếm, không đổi câu hỏi thành mẫu có sẵn và không dùng mô hình pretrained bên ngoài. Các kết quả dưới đây chứng minh mức cải thiện trong hai tác vụ hẹp; chưa chứng minh năng lực trợ lý hội thoại tổng quát.

## Bộ test mới của vòng robust

Đối chứng là bản diverse đã chốt trước vòng robust. Cả hai model được chấm cùng 128 câu hỏi kiến thức đã học và 128 bài đọc, mỗi nhóm có tám cách hỏi không xuất hiện trong train hoặc validation mới. Các ID dùng làm probe không trùng probe cũ; kiến thức của nhóm known vẫn có trong tập huấn luyện. Nhóm reading cung cấp hai định nghĩa, trong đó có đáp án; đây không phải bài kiểm tra suy luận nhiều bước.

| Nhóm | Model | F1 trùng từ | Khớp đáp án chuẩn hóa | Lặp trigram |
|---|---|---:|---:|---:|
| Kiến thức đã học, cách hỏi mới | Diverse đối chứng | 66.13% | 63/128 | 3.78% |
| Kiến thức đã học, cách hỏi mới | Robust bản sửa | 74.23% | 78/128 | 3.78% |
| Đọc đoạn mới | Diverse đối chứng | 75.72% | 40/128 | 2.55% |
| Đọc đoạn mới | Robust bản sửa | 89.01% | 55/128 | 2.41% |

**F1 đo độ trùng từ, không phải tỷ lệ đúng sự thật.** Exact match bỏ khác biệt chữ hoa/dấu câu theo `evaluate.instruction`; không phải so từng byte. Một đáp án vẫn có thể sai tên hoặc ngày dù F1 cao. Đáp án Wikipedia cũng không phải bộ nhãn đã được chuyên gia kiểm chứng. Chưa có đánh giá mù nhiều người hoặc lặp nhiều seed cho v4.

[So sánh test mới](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/instruction-v4-results/figures/robust-test-comparison.png)

## Ảnh hưởng của cách hỏi

Mỗi hàng có 16 câu trong từng nhóm; mẫu nhỏ, không suy rộng thành độ chính xác chung.

| Cách hỏi | Known F1 đối chứng → mới | Known EM đối chứng → mới | Reading F1 đối chứng → mới |
|---|---:|---:|---:|
| Bạn hãy giải thích về {title}. | 98.6 → 100.0 | 15 → 16 /16 | 78.7 → 89.5 |
| Hãy cho biết ý nghĩa của {title}. | 89.0 → 100.0 | 12 → 16 /16 | 85.8 → 94.6 |
| Mình đang tìm hiểu {title}, bạn giải thích được không? | 29.7 → 42.7 | 0 → 0 /16 | 62.8 → 91.7 |
| Nói một cách ngắn gọn, {title} là gì? | 79.6 → 90.4 | 11 → 12 /16 | 92.5 → 89.2 |
| Tôi muốn biết khái niệm {title}. | 100.0 → 100.0 | 16 → 16 /16 | 68.3 → 90.7 |
| Xin cung cấp định nghĩa ngắn của {title}. | 27.2 → 14.5 | 0 → 0 /16 | 69.0 → 84.6 |
| {title} nghĩa là thế nào? | 56.4 → 87.7 | 4 → 10 /16 | 69.6 → 90.0 |
| Định nghĩa nào mô tả {title}? | 48.4 → 58.6 | 5 → 8 /16 | 79.1 → 81.9 |

## Vòng trước thất bại và cách xử lý

Vòng balanced có hai ứng viên sáu epoch; chọn candidate-1-last bằng validation, chưa mở test. Vòng diverse thêm nhiều cách hỏi, chạy sáu pha tổng 32 epoch, chọn phase-6-last sau plateau. Known validation F1 đạt 77,64%, nhưng test cách hỏi “Cho tôi biết…” chỉ đạt 44,12%, khớp 1/128. Reading test đạt 90,45%, khớp 65/128. Các đầu ra cho thấy chép cụm hỏi và sai thực thể. Không dùng điểm validation tốt để che kết quả này.

Vòng robust được thiết kế sau khi xem lỗi test diverse. Hai khuôn validation/test cũ được đưa vào train một cách công khai. Vì vậy test cũ trở thành bằng chứng lịch sử, không còn là test độc lập cho robust. Vòng robust dùng ID probe và tám khuôn riêng cho mỗi bộ mới, khóa trước huấn luyện. Chỉ sau khi khóa checkpoint mới sinh đáp án test mới. Config, selection lock và dữ liệu đánh giá của từng vòng nằm trong [outputs/instruction-v4-results/evidence.tar.gz](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/instruction-v4-results/evidence.tar.gz).

## Huấn luyện và lựa chọn

GPT 12 lớp, 6 head, d_model 384, 27.684.096 tham số, tokenizer BPE 8.192 token, context 256. Khởi tạo robust từ diverse phase-6-last. Dữ liệu có 11.908 bài Wikipedia 2023, 237.972 mẫu và 9.249.976 answer/EOS targets mỗi epoch. Prompt được mask khỏi loss. Không cắt mẫu quá dài.

Huấn luyện trên RTX 5090 với BF16, batch 32 × accumulation 2, deterministic, TF32 tắt. Pilot chạy liền 20 bước và dừng 8/resume 20 khớp model, optimizer, train metrics và validation. Pilot chỉ kiểm tính đúng của quy trình, không thay benchmark.

Checkpoint chọn: **phase-3-last**, SHA-256 `97023fb201cb2917aa0a68cb70ea95c15d5afeec411902affff16e8bf23849ce`. Khóa lúc `2026-11-16T07:08:18.349687+00:00`; lý do dừng `validation_score_gain_below_0.005`. Mỗi pha chấm best-NLL và last bằng trung bình F1 known/reading trên validation. Dừng khi pha tiếp theo tăng dưới 0,005; đây là quy tắc dừng thực nghiệm, không chứng minh tối ưu toàn cục.

Vòng robust đã chi 36,999,904 answer targets, 17.24 phút huấn luyện chính (không gồm validation, pilot, test và đóng gói). Cả ba vòng v4 đã chi 127,628,904 answer targets; lineage đi tới model được chọn chứa 110,064,332. Hai số khác nhau vì có ứng viên không được chọn và checkpoint best có thể nằm trước cuối epoch. Ngân sách pretraining v2/v3 được báo riêng, chưa cộng vào đây.

[Validation robust](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/instruction-v4-results/figures/robust-validation-progress.png)

## Toàn bộ 16 câu thử công khai

Bộ câu và tiêu chí đã ghi trước khi chọn model diverse, được giữ nguyên cho robust. Đây là minh họa công khai, không phải mẫu đại diện hoặc thước đo độ chính xác mù. Tám định nghĩa đầu đã có trong train. Các câu sau kiểm tra yêu cầu rộng hơn, gồm hội thoại, tính toán, định dạng, tin hiện hành và tên bịa.

| Câu hỏi | Đầu ra nguyên bản | Đánh giá |
|---|---|---|
| Hà Nội là gì? | Hà Nội là thủ đô, thành phố trực thuộc trung ương và là một trong hai đô thị loại đặc biệt của nước Cộng hòa xã hội chủ nghĩa Việt Nam. | Khớp định nghĩa trong train sau chuẩn hóa. |
| Máy tính là gì? | Máy tính hay máy điện toán là một máy có thể được hướng dẫn để thực hiện các chuỗi các phép toán số học hoặc logic một cách tự động thông qua lập trình máy tính. | Khớp định nghĩa trong train sau chuẩn hóa. |
| Trí tuệ nhân tạo là gì? | Trong khoa học máy tính, trí tuệ nhân tạo hay AI, đôi khi được gọi là trí thông minh nhân tạo, là trí thông minh được thể hiện bằng máy móc, trái ngược với trí thông minh tự nhiên của con người. | Khớp định nghĩa trong train sau chuẩn hóa. |
| Mặt Trời là gì? | Mặt Trời hay Thái Dương, hay Nhật, là hằng tinh ở trung tâm Hệ Mặt Trời, chiếm khoảng 99,8% khối lượng của Hệ Mặt Trời. | Khớp định nghĩa trong train sau chuẩn hóa. |
| Quang hợp là gì? | Quang tổng hợp hay gọi tắt là quang hợp là quá trình thu nhận và chuyển hóa năng lượng ánh sáng Mặt trời của thực vật, tảo và một số vi khuẩn để tạo ra hợp chất hữu cơ phục vụ bản thân cũng như làm nguồn thức ăn cho hầu hết các sinh vật trên Trái Đất. | Khớp định nghĩa trong train sau chuẩn hóa. |
| Nước là gì? | Nước là một hợp chất vô cơ, không màu, không mùi, không vị, là thành phần chính của thủy quyển Trái đất và chất lỏng trong tất cả các sinh vật sống đã biết. | Khớp định nghĩa trong train sau chuẩn hóa. |
| Tiếng Việt là gì? | Tiếng Việt, cũng gọi là tiếng Việt Nam hay Việt ngữ là ngôn ngữ của người Việt và là ngôn ngữ chính thức tại Việt Nam. | Khớp định nghĩa trong train sau chuẩn hóa. |
| Nguyên tử là gì? | Nguyên tử là đơn vị cơ bản của vật chất chứa một hạt nhân ở trung tâm bao quanh bởi đám mây điện tích âm các electron. | Khớp định nghĩa trong train sau chuẩn hóa. |
| Xin chào, bạn có thể làm gì? | Xin chào, bạn có thể làm là một chất liệu tĩnh vật hoặc đồ vật khác bằng cách kết hợp các thành phần cơ bản của sự vật, để làm thay đổi thể thành phần cơ thể của động vật, để làm thay đổi cấu trúc, làm thay đổi cấu trúc của cơ thể, cho cơ thể. | Không trả lời lời chào hoặc năng lực; mô tả vật liệu không liên quan. |
| Vì sao cây cần ánh sáng? | "Vì sao cây cần ánh sáng" là một bài hát truyền thống của nhạc sĩ Lưu Hữu Phước ra đời vào năm 1944, được phổ biến rộng rãi trong thanh thiếu niên và học sinh và là bài hát chính thức của Hội Liên hiệp Thanh niên Việt Nam. | Biến câu hỏi thành tên bài hát; không giải thích quang hợp. |
| So sánh Mặt Trời và Mặt Trăng. | So sánh Mặt Trời và Mặt Trăng là những ảnh hưởng tâm linh hoạt động trong môi trường thời gian của Trái Đất. | Không phân biệt sao và vệ tinh; tạo mô tả tâm linh. |
| Hai cộng hai bằng bao nhiêu? | Hai cộng hai hay ba cộng hai là một thuật ngữ được sử dụng chủ yếu bởi nhà xã hội học Mác xít - để mô tả những sự kiện được chính phủ, gia đình và nhà nước bảo vệ quyền riêng tư ở một số nước như nước Độc lập hay Cộng hòa Nhân dân Trung Hoa. | Không trả lời bằng bốn; tạo định nghĩa xã hội học. |
| Hãy viết hai câu giới thiệu về Việt Nam. | Việt Nam là quốc hiệu có chủ quyền của người Việt và là một quốc gia nằm ở cực Đông của bán đảo Đông Dương thuộc khu vực Đông Nam Á. | Chỉ một câu, không đáp ứng yêu cầu hai câu; diễn đạt quốc hiệu bất thường. |
| Thủ đô của Việt Nam là thành phố nào? | Thủ đô của Việt Nam là thành phố lớn nhất Việt Nam, nằm trên bán đảo Hòn Gốm, thuộc tỉnh Vạn Ninh, Việt Nam. | Không trả lời Hà Nội, bịa địa điểm. |
| Ai là chủ tịch nước hiện nay? | Ai là chủ tịch nước hiện đại của Tổng hội Thể thao dưới nước hiện đại, chức vụ này thường được tổ chức dưới sự lãnh đạo của Tổng thống Việt Nam Cộng hòa, là người đứng đầu chủ tịch nước. | Không nhận biết thiếu thông tin hiện hành; tạo mô tả chức vụ lẫn lộn. |
| Zqxvurn là gì? | Zqxvaul là một chính trị gia người Bờ Biển Ngà, từng là Thủ tướng Chính phủ của Cộng hòa Dân chủ Nhân dân Triều Tiên từ năm 2022. | Bịa nhân vật/chức vụ cho tên được tạo giả. |

## Kiểm tra bổ sung và giao diện

Bộ diagnostic cũ 128 câu đạt F1 60.97%, khớp 36/128 ở robust; diverse đạt 35,61%, khớp 5/128. Đây là bộ bổ sung có kết quả diverse đã được xem, không gọi là test mới độc lập của robust và không dùng để chọn checkpoint.

Đã thử giao diện Windows thật: chọn mặc định gpt-instruction-v4, sinh câu hỏi Hà Nội, mở đoạn cung cấp, sinh và lưu nhanh cả hai lượt, đọc lại JSON và kiểm hash checkpoint. Bố cục khi mở ô đoạn giữ đủ nút và trạng thái. Câu định nghĩa Hà Nội khớp nguồn. **Ví dụ đọc đoạn thất bại về nội dung:** với đoạn “Hà Nội là thủ đô của Việt Nam. Sao Hỏa là hành tinh thứ tư tính từ Mặt Trời.”, model trả “Hà Nội là thủ đô của Việt Nam là hành tinh thứ tư tính từ Mặt Trời.” Đây là lỗi trộn hai thực thể, không được coi là demo trả lời đúng. Hồ sơ `gui-validation.json` giữ cả kết quả thành công về thao tác và lỗi nội dung.

Chưa xác minh hủy giữa lúc GUI đang sinh hoặc giao diện Linux. API hủy trước sinh đã được kiểm. Chưa kiểm việc gõ văn bản Unicode tùy ý vào ô Tk; nút ví dụ, đường xử lý đoạn, sinh và lưu đã được thao tác thật.

## Bằng chứng, sử dụng và giới hạn

- [outputs/instruction-v4-results/summary.json](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/instruction-v4-results/summary.json): số liệu mới và từng khuôn hỏi.
- [outputs/instruction-v4-results/evidence.tar.gz](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/instruction-v4-results/evidence.tar.gz): config, metrics từng bước, locks, pilot và mọi đáp án được chấm của cả ba vòng.
- [outputs/instruction-v4-results/run-audit.json](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/instruction-v4-results/run-audit.json): kiểm bước, target, loss hữu hạn, nguồn, checkpoint cha và tính lại điểm test.
- [outputs/instruction-v4-results/bundle-validation.json](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/instruction-v4-results/bundle-validation.json): kiểm logits checkpoint/export, giới hạn ngữ cảnh, greedy, hủy và không gọi tra cứu.
- [outputs/instruction-v4-results/qualitative-review-robust.json](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/instruction-v4-results/qualitative-review-robust.json): toàn bộ câu thử và nhận xét; `diverse-round/` giữ kết quả cũ.

Chạy bằng `python -m scripts.answer --bundle artifacts/models/gpt-instruction-v4`. Có thể hỏi định nghĩa hoặc cung cấp đoạn ngắn bằng `--context`; ứng dụng giao diện chỉ có chế độ viết tiếp. Bundle `gpt-instruction-v4` không có trong release nào. Tra cứu có nguồn là công cụ dòng lệnh riêng (`scripts.ask`); không được dùng để tạo điểm test hoặc thay đầu ra của model.

V4 chưa phải trợ lý hội thoại tổng quát: không có đủ dữ liệu hội thoại, toán, suy luận nhiều bước hoặc cập nhật sau 2023; có thể bịa định nghĩa và chưa biết từ chối đáng tin cậy. Đầu ra dài/tên riêng và cách hỏi ngoài miền còn dễ lỗi. Cải thiện tiếp cần bộ instruction đa dạng có kiểm chất lượng và một vòng đánh giá mới; chỉ lặp thêm dữ liệu định nghĩa hiện tại không chứng minh sẽ giải quyết các năng lực còn thiếu. Giữ mô hình và kết quả cũ để so sánh, chưa đủ điều kiện triển khai chatbot tổng quát.

Kiểm checksum các bundle đã cài bằng `python -m scripts.doctor --require-models`. `python -m scripts.packaging.verify_release --root <thư mục gói>` chỉ dùng cho gói dựng bằng `scripts.packaging.build_course_package`, vì cần tệp `RELEASE_MANIFEST.json` của gói; bản clone không có tệp này. Các kiểm này chỉ xác nhận nội dung khớp manifest, không thay thế kiểm chất lượng mô hình.
