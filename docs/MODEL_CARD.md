# Mini-GPT Vietnamese v4, v3 và v2 — thông tin mô hình

## Mục đích

Mô hình ngôn ngữ tự hồi quy nhỏ để học tập, so sánh kiến trúc và hoàn thành văn bản tiếng Việt. V4 có instruction tuning từ câu định nghĩa Wikipedia và bài đọc theo khuôn; v2/v3 là model viết tiếp. Không có RLHF hoặc bộ kiểm chứng sự thật. Sản phẩm có chức năng tra cứu nguyên văn độc lập với mô hình. Đoạn tra cứu có nguồn, còn văn bản sinh từ mô hình vẫn cần kiểm chứng; chưa đủ bằng chứng để triển khai như trợ lý trả lời khách hàng.

## V4 — định nghĩa và đọc đoạn

V4 tiếp tục GPT-L v3 của dự án, không dùng weights pretrained bên ngoài. Kiến trúc27.684.096 tham số/context256 và tokenizer8.192 được giữ nguyên. Answer-only loss mask toàn bộ prompt, học answer và EOS; optimizer/RNG/schedule mới ở mỗi pha. Không tra cứu hoặc sao chép đáp án bằng mã khi gọi model.

Dữ liệu vòng robust gồm 11.908 bài/237.972 mẫu huấn luyện, 9.249.976 answer targets mỗi epoch; mỗi bài có 16 cách hỏi định nghĩa và bốn biến thể đọc đoạn. Vòng diverse trước đó có 59.493 mẫu và được giữ để đối chiếu. Câu định nghĩa lấy từ corpus Wikipedia 2023 đã có, câu hỏi tạo bằng quy tắc. Phần đọc đoạn cung cấp hai định nghĩa; không phải bộ đọc hiểu suy luận tổng quát. Chia ID/nhóm định nghĩa, loại holdout v2/v3 và kiểm prompt trùng; chưa loại mọi trùng nghĩa.

Chọn model bằng validation, khóa hash trước test. “Known” là các kiến thức đã nằm trong train với cách hỏi mới; “reading” là bài mới nhưng đáp án nằm trong đoạn cung cấp. Các số F1/EM đo trùng đáp án, không chứng minh đúng sự thật. Test diverse đã lộ lỗi cách hỏi; vòng robust dùng bộ mới với ID probe và tám khuôn hỏi riêng cho mỗi split. Không gọi test cũ là độc lập cho model robust. Đối chứng viết tiếp tự nhiên, 128 câu hỏi bổ sung cũ và toàn bộ 16 probe công khai được giữ. Xem [RESULTS_V4](RESULTS_V4.md).

Bundle `gpt-instruction-v4` dùng được qua GUI hoặc `scripts.answer`; có thể truyền đoạn văn trực tiếp bằng `--context`. Không có bộ tìm kiếm tự động trong đường gọi này. Mô hình chưa đủ bằng chứng làm trợ lý hội thoại tổng quát, vẫn có thể bịa tên riêng, ngày tháng và khái niệm chưa biết. Metadata trả `knowledge_verified=false`; câu văn tự tin không phải bằng chứng đúng.

Robust chọn phase-3-last sau khi phase4 không cải thiện. Trên cùng test mới, known exact match tăng63→78/128, reading40→55/128; F1 tương ứng66,13→74,23% và75,72→89,01%. Tám định nghĩa công khai khớp train, nhưng tám yêu cầu rộng hơn đều chưa đạt. Ví dụ GUI có Hà Nội và Sao Hỏa bị trộn thành một câu sai. Vì vậy không coi điểm trùng đáp án cao là đủ tin cậy để triển khai trả lời tự động cho người dùng cuối.

## Gói v3 được giữ để đối chiếu

`gpt-quality-v3`: GPT 12 lớp, 6 head, d_model 384, context 256, 27.684.096 tham số. Tiếp tục từ weights GPT-L v2 seed42 best, giữ tokenizer BPE 8.192 token. Mỗi pha có optimizer/RNG/lịch LR mới. Chọn minimum validation NLL rồi khóa hash trước test, không chọn bằng chất lượng trên test. Kết quả từng pha, hash, ngân sách và phép so cùng test/context tại [RESULTS_V3](RESULTS_V3.md).

V3 dùng 22.043/458/489 bài train/val/test, tương ứng 34.640.415/644.994/749.144 target có EOS. Quét bốn shard, lọc prose và loại ID v2/đoạn dài chung với v2. Nhóm đoạn trùng và khuôn mở đầu trước chia; chưa loại được mọi trùng lặp ngữ nghĩa. Chỉ một nhánh tiếp tục huấn luyện v3, chưa có độ dao động nhiều seed cho toàn bộ quy trình.

Kho `wiki-reference-v3-alias` có 226.145 bài/596.919 đoạn mở đầu. Loại tất cả947 ID val/test v3. Trong thí nghiệm v3, kho không được đưa vào training hoặc phép chấm mô hình. V4 tạo bộ định nghĩa được lọc riêng từ corpus này và ghi provenance mới; không dùng chỉ mục tra cứu trong inference. Kết quả tra cứu là đoạn nguyên văn và URL, không phải câu trả lời do model tổng hợp. Tài liệu chốt năm 2023; bộ lọc thời sự theo từ/năm chưa nhận diện được mọi cách hỏi. Xem [REFERENCE_SEARCH](REFERENCE_SEARCH.md).

## Bốn gói suy luận v2 được giữ để đối chiếu

| Gói | Kiến trúc | Tham số | Checkpoint seed 42 |
|---|---|---:|---:|
| lstm-v2 | 2 lớp, embedding 256, hidden 512 | 9.977.856 | bước 5.600 |
| gpt-small-v2 | 4 lớp, 6 head, d_model 384 | 13.439.232 | bước 5.600 |
| gpt-medium-v2 | 8 lớp, 6 head, d_model 384 | 20.537.088 | bước 5.600 |
| gpt-large-v2 | 12 lớp, 6 head, d_model 384 | 27.634.944 | bước 5.000 |

Checkpoint chọn bằng minimum validation NLL, không chọn theo test. Gói mặc định giữ seed 42 đã chọn từ đợt đầu; các seed bổ sung dùng đo dao động, không chọn seed tốt nhất sau khi xem test. Mỗi gói chứa weights, tokenizer, manifest và hash nguồn checkpoint; không cần corpus để chạy.

## Dữ liệu và đánh giá v2 lịch sử

Wikipedia tiếng Việt, cấu hình `20231101.vi`, revision `859a94672c6c0a0cfd1c19c5506d02e0e4604cda`. Tập ứng viên giới hạn 1.024 dòng đầu mỗi shard trong bốn shard, không đại diện toàn bộ Wikipedia. Split v2 giữ nhóm khuôn câu ngắn trong một tập: 2.031/126/124 bài; train/val/test 2.147.023/119.909/123.408 target gồm EOS. BPE byte-level 8.192 token học riêng trên train, context 128.

10 epoch cho mỗi mạng, 21.470.230 target đã học. Test PPL seed 42: bigram 200,5094; LSTM 104,9838; GPT-S 96,2597; GPT-M 86,2197; GPT-L 85,0703. Xem báo cáo để biết ngân sách, thời gian, backend và độ dao động giữa seed. PPL chỉ so được khi giữ nguyên tokenizer, dữ liệu và quy tắc chấm.

## Giới hạn quan sát được

Đã đọc đủ 72 mẫu cố định của v2/v3. V3 vẫn viết sai về Hà Nội, trí tuệ nhân tạo và Mặt Trời. Tỷ lệ lặp trigram trung bình ở chế độ greedy tăng từ 35,22% lên 44,89%; PPL tốt hơn không đồng nghĩa câu trả lời đúng hơn. Chế độ demo có 0% lặp trigram do ràng buộc giải mã. Đây là kiểm tra mẫu, chưa phải đánh giá mù bởi người. Trong bản1.1.0, vì các lỗi này giao diện mở mặc định tab **Tra cứu có nguồn**. Bản1.2.0 có tab **Thử mô hình tự huấn luyện** cho v4 với giới hạn được nêu riêng. Toàn bộ mẫu và nhận xét ở `outputs/quality-v3/samples`.

Các mẫu sinh còn lặp, chuyển chủ đề và tạo thông tin sai. Corpus nhỏ, thiên lệch nội dung, ngữ cảnh ngắn; không đánh giá hội thoại, kiến thức thực tế, an toàn, thiên lệch xã hội hoặc nội dung ngoài miền. Nhóm khuôn câu không loại được mọi near-duplicate/ngữ nghĩa. Không dùng đầu ra làm nguồn sự thật.

Chế độ demo giảm lặp dùng repetition penalty 1,15 và cấm lặp trigram token; lọc UTF-8 tránh byte không hợp lệ. Các ràng buộc này thay phân phối sampling, không thay weights hoặc PPL benchmark, không bảo đảm mạch lạc hay tính đúng. Có thể chọn chế độ nguyên bản để đối chiếu.

## Nguồn và phân phối

Nguồn dữ liệu: người đóng góp Wikipedia tiếng Việt; URL từng bài có trong corpus, attribution/revision/license tags có trong manifest. Dataset card gốc ghi CC BY-SA 3.0/GFDL. Giữ thông tin nguồn khi chuyển giao dữ liệu. Mã nguồn kế thừa các nhánh A/B của dự án Mini-GPT; không tự gán giấy phép mới cho phần của nhóm. Gói này phục vụ học tập và thực nghiệm, không phải tuyên bố quyền phát hành thương mại.

Không có telemetry hoặc API mạng trong đường sinh văn bản. Lịch sử prompt chỉ lưu khi người dùng chọn lưu kết quả. Checksum phát hiện thay đổi/tệp hỏng; không thay thế xác thực nguồn tải tin cậy.
