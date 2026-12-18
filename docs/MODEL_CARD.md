# Mini-GPT Vietnamese v5, v4, v3 và v2 — thông tin mô hình

## Mục đích

Mô hình ngôn ngữ tự hồi quy nhỏ để học tập, so sánh kiến trúc và hoàn thành văn bản tiếng Việt. `gpt-wiki-v5`, `gpt-wiki-v4`, v3 và v2 là model viết tiếp; ứng dụng chỉ có chế độ viết tiếp và chỉ dùng một mô hình, `gpt-wiki-v5`. Các mô hình hỏi đáp v4 và v5 có instruction tuning từ câu định nghĩa Wikipedia và bài đọc theo khuôn; chúng là thí nghiệm riêng, chỉ chạy qua CLI `scripts.answer`. Không có RLHF hoặc bộ kiểm chứng sự thật. Khi có kho tra cứu, ứng dụng cho mô hình đọc đoạn đầu bài Wikipedia của chủ thể, hoặc một câu của bài, trước đoạn mở đầu. Đoạn đó có nguồn, còn văn bản sinh từ mô hình vẫn cần kiểm chứng; chưa đủ bằng chứng để triển khai như trợ lý trả lời khách hàng.

## gpt-wiki-v5 — mô hình viết tiếp của ứng dụng

`gpt-wiki-v5`: GPT 12 lớp, 6 head, d_model 384, context 256, 27.684.096 tham số, tokenizer BPE 8.192 token; kiến trúc giống `gpt-wiki-v4`. Mô hình học từ khởi tạo ngẫu nhiên, không dùng weights pretrained bên ngoài, qua hai bước: train lại trên dữ liệu `v4-wiki-r3`, rồi tinh chỉnh để viết tiếp theo một đoạn văn đặt trước đoạn mở đầu. SHA-256 của `model.pt` bắt đầu bằng `843cc77c`.

**Bước 1 — train lại.**
- Dữ liệu: 87.018 bài train của `v4-wiki-r3` (mục dưới), bỏ thêm 310 đoạn chứa câu nguồn của mọi bộ đo; 147,62 triệu target.
- Batch 128 cửa sổ, LR 2e-3, dropout 0,1, 24 epoch, 116.112 bước, seed 3101.
- NLL val 2,733 (phần val của v3) và 2,795 (phần val mới), so với 2,842 và 2,910 của `gpt-wiki-v4`.
- Luật test khóa trước, đo một lần: khi không có đoạn văn, tỷ lệ lạc khuôn 17,4% so với 22,7% của `gpt-wiki-v4` (−5,3 điểm [−9,1; −1,5]; seed thứ hai −4,4 [−8,0; −0,9]); câu điền năm lựa chọn 48,5% so với 47,0%, không khác; khi có đoạn văn, đọc che nhãn 30 cặp câu không phân biệt được hai mô hình (9 hơn, 7 kém, 14 ngang).

**Bước 2 — tinh chỉnh bám đoạn văn.** 4.000 bước, batch 128, LR 2e-4 (warmup 200 bước, cosine xuống 2e-5), bf16. Mỗi batch trộn ba loại mục theo tỷ lệ 50/10/40:
- đoạn văn, dòng trống, phần đầu một câu và phần còn lại của câu đó; loss chỉ tính trên phần còn lại. 101.231 ví dụ (`passage-v3`) dựng tự động từ 44.376 bài train: 91.170 ví dụ thuộc năm kiểu câu, ở 88% số này câu đích nằm nguyên văn trong đoạn; 10.061 ví dụ có phần đầu câu không được đoạn văn tiếp nối, câu đích lấy từ phần sau của bài. Tính chung, 79% câu đích nằm nguyên văn trong đoạn;
- đoạn mở đầu "<tên> là" không kèm đoạn văn, với đích là phân phối của chính mô hình trước tinh chỉnh;
- cửa sổ văn bản thường.

Ở loại thứ nhất và thứ ba, loss có thêm cross-entropy với phân phối của mô hình trước tinh chỉnh, trọng số 0,1, để giữ khả năng viết văn bản thường.

**Perplexity trên split của benchmark v4.** Chấm sau khi khóa benchmark, bằng `scripts.analysis.heldout_nll` với cùng manifest, target và runtime (CUDA, FP32, attention thủ công); hash checkpoint ghi trước khi mở test; không dùng để chọn gì. Gộp test + test_new (1.764.909 target): `gpt-wiki-v5` NLL 2,7154, PPL 15,11 (validation 16,04); mô hình bước 1 trước tinh chỉnh 15,09. Ba seed 3101–3103 của cùng công thức cho PPL test 15,104 ± 0,037 (NLL 2,7149 ± 0,0024, validation 16,03 ± 0,04); bước 1 của chúng 15,080 ± 0,038. Seed 3103 được train sau khi đã chấm hai seed đầu, cấu hình chỉ đổi seed. GPT-L của benchmark là 16,855 ± 0,036. Mô hình học 3.542.994.480 target, gấp bốn lần ngân sách benchmark, nên không so cùng ngân sách. Hồ sơ: `outputs/gpt-wiki-v5-heldout/summary.json`; khảo sát decoding cùng prompt và seed với benchmark: `outputs/course-decoding-v5`.

**Ba bộ test kín.** Mỗi bộ dựng từ bài chưa dùng; luật và ngưỡng được niêm trước khi rút bài; mỗi bộ mở một lần.
- Bộ thứ nhất, cho bản tinh chỉnh chưa có loại mục thứ hai: không qua, seed xác nhận trượt một điều kiện.
- Bộ thứ hai, cho mô hình này: qua đủ 17 điều kiện ở cả hai seed. Bộ này chỉ gồm đoạn văn mở bằng câu định nghĩa.
- Bộ thứ ba so cả tổ hợp của ứng dụng (mô hình này, bản kho có đoạn đầu ngắn, luật giải mã mới) với bản ứng dụng trước (`gpt-wiki-v4`, kho cũ, giải mã cũ), trên 600 đoạn mở đầu "<tên bài> là" của bài rút không xét dạng đoạn đầu: qua đủ 30 điều kiện.

| Số đếm trên bộ thứ ba | Bản trước | Hiện hành, seed 3101 | Seed 3102 |
|---|---:|---:|---:|
| Khớp câu định nghĩa (chép nguyên văn hoặc rút gọn câu chuẩn), trên 339 đoạn mở đầu có câu chuẩn | 7 | 328 (96,8%) | 324 (95,6%) |
| Câu hỏng, trên 600 | 335 | 11 | 18 |
| Có chi tiết ngoài đoạn văn, trên 600 | 385 | 11 | 9 |
| Chủ thể hay được nhắc, khớp câu định nghĩa, trên 89 | 0 | 83 | 86 |
| Được đọc là đúng, hai lượt đọc, trên 120 | 12 và 7 | 112 và 112 | |
| Chủ thể hay được nhắc, được đọc là đúng, trên 60 | 5 | 56 | |

Các số đếm tự động của bảng trên nằm trong [`outputs/app-test3-20261212/automatic.json`](../outputs/app-test3-20261212/automatic.json). Việc đọc dùng phiếu che nhãn mô hình; chưa phải người chấm độc lập. Tách từng thay đổi trên 339 đoạn mở đầu có câu chuẩn, số câu khớp là: chỉ đổi kho 10, chỉ đổi giải mã 76, kho và giải mã nhưng giữ `gpt-wiki-v4` 99, chỉ đổi mô hình 231, cả ba 328. Phần lớn mức tăng cần mô hình đã tinh chỉnh.

**Giới hạn.**
- Không có đoạn văn thì không cải thiện: trong 60 câu được đọc, mô hình này và `gpt-wiki-v4` đều không viết đúng câu nào.
- Phần đúng là câu chép từ Wikipedia, không phải kiến thức trong trọng số. Khi đoạn mở đầu rời nội dung đoạn văn, mô hình vẫn nghiêng về nhắc lại đoạn văn: 97/328 đoạn mở đầu thử, so với 6 ở bản trước.
- Khi không có đoạn văn, mô hình lệch về khuôn địa danh hành chính nhiều hơn mức đặt trước: +0,64 và +0,73 nat ở hai seed trên 240 prompt dev, ngưỡng +0,25. Điều kiện này chưa đạt.
- Đoạn văn không có câu định nghĩa, hoặc không có câu mở giống đoạn mở đầu, vẫn cho câu sai: "Lý Thái Tổ dời đô từ kinh đô Thăng Long đến thành phố Đà Nẵng ngày nay."
- Đoạn mở đầu của cả ba bộ test đều bắt đầu bằng tên bài, ở dạng "<tên bài> là" hoặc tên bài kèm một đến ba từ lấy từ bài; tên không ngoặc, tối đa sáu từ. Bộ thứ ba đo tổ hợp trước khi kho có thêm 941 bài, các bảng tên và kho câu thân bài. Các luật tra bài và chọn câu thêm sau đó ([DEMO](DEMO.md)) chỉ được kiểm trên đoạn mở đầu dev chưa dùng; bản hiện hành chưa được đo lại trên test kín.
- Một công thức train duy nhất; các bộ test kín và việc chọn mô hình dùng hai seed (3101, 3102), seed 3103 chỉ thêm cho perplexity; chưa tách được phần đóng góp của batch, LR và số epoch ở bước 1.

## gpt-wiki-v4 — mô hình viết tiếp trước đó

`gpt-wiki-v4`: GPT 12 lớp, 6 head, d_model 384, context 256, 27.684.096 tham số. Kiến trúc và tokenizer BPE 8.192 token giống v3. Khác v3, mô hình học từ khởi tạo ngẫu nhiên (normal, độ lệch chuẩn 0,02, phép chiếu phần dư thu nhỏ theo số lớp), không tiếp tục từ weights cũ và không dùng weights pretrained bên ngoài. Đây là mô hình của bản ứng dụng trước; bản hiện hành chỉ mở nó khi gói thiếu `gpt-wiki-v5`. Bản trước sinh greedy có phạt lặp 1,15 và cấm lặp 3-gram; lý do chọn cách sinh ở [RESULTS_WIKI_EVAL](RESULTS_WIKI_EVAL.md#cách-sinh-của-ứng-dụng).

**Dữ liệu `v4-wiki-r3`.**
- 87.018 bài Wikipedia tiếng Việt, 147,66 triệu target có EOS, lấy từ cùng các shard `20231101.vi` của v3.
- Gồm 22.031 trong 22.043 bài train v3 (số còn lại quá ngắn sau khi làm sạch) cộng 64.987 bài mới. Bài mới được xếp theo thứ tự: trước hết là bài không sơ khai có phần mở đầu nhắc Việt Nam; sau đó là các bài còn lại, theo số bài khác nhắc tới tiêu đề.
- Văn bản bài sơ khai (loài, xã, phim…) chiếm tối đa 5% ký tự.
- Val và test của v3 giữ nguyên byte. 300 bài val theo nhóm chủ đề không có trong train.
- Bỏ các đoạn chứa câu nguồn của wiki-eval v1 và của bộ test bổ sung, giữ phần còn lại của bài.
- Dữ liệu train không phân phối kèm gói. `data/prepare_wiki_v4.py` và `data/derive_wiki_version.py` dựng lại từ shard và các tệp held-out; manifest ghi hash từng phần.
- Theo mẫu phân tầng 200 bài, các bài dịch máy lỗi chiếm 28,1% số ký tự văn xuôi trong tập bài ứng viên v4; tỷ lệ của tập train cuối chưa được đo riêng. Ước tính chưa được chấm độc lập. Không bộ lọc tự động nào tách phần này đủ tốt, nên nó được giữ lại.

**Huấn luyện.**
- 6 epoch, 116.124 bước, batch 16 × tích lũy 2, khoảng 886 triệu target đã học.
- LR 6e-4, warmup 1.000 bước, cosine xuống 10%, weight decay 0,01, bf16.
- Seed 3101. Seed 3102 cùng công thức, dùng để kiểm độ ổn định.
- NLL val v3 cuối là 2,842 (PPL 17,15), so với 3,487 (PPL 32,68) của v3.

**Chọn mô hình.** Bốn phương án cùng ngân sách tham số được so trên dev của wiki-eval v1, mỗi phương án hai seed:
- train tiếp từ v3 trong 58.068 bước, LR 1,5e-4, trên dữ liệu v4 trước khi bỏ câu nguồn của bộ test bổ sung;
- như trên, nhưng 20% văn bản thuộc các bài phổ biến nhất được lặp ba lần;
- train từ đầu trong 116.124 bước (mô hình này);
- như trên, với embedding dùng chung và độ rộng 408.

Luật chọn được khóa trước khi train: trong các phương án đạt điều kiện, chọn phương án có raw dev trung bình hai seed cao nhất, rồi chọn seed có NLL val thấp hơn. Raw dev trung bình: train từ đầu 66,7%, train từ đầu với embedding dùng chung 59,2%, hai cách train tiếp từ v3 49,6% và 50,4%, v3 39,2%. Bằng chứng nằm ở `outputs/wiki-v4-results/`.

**Bộ test bổ sung.** Bộ `configs/wiki-eval-v2-test` (220 câu điền) được đo một lần, theo bản khóa viết trước khi mở:
- raw 52,7%, so với 37,7% của v3;
- chênh lệch so với v3 là +15,0 điểm [+7,7; +22,3] theo câu và +15,2 [+7,7; +22,9] theo khối; seed 3102 đạt +12,3 [+5,0; +19,5];
- tỷ lệ lạc khuôn giảm khoảng 21 điểm;
- ở 99 câu có bài nguồn không nằm trong train, chênh lệch là +15,2 [+4,0; +26,3].

Chưa có chấm mù, nên kết luận chỉ dựa trên chỉ số tự động. Chi tiết ở [RESULTS_WIKI_EVAL](RESULTS_WIKI_EVAL.md).

**Giới hạn.**
- Câu điền năm sinh kém v3: 24% so với 28%, trên 50 câu.
- Mức tăng trên test chỉ bằng khoảng một nửa mức tăng trên dev.
- Câu sinh vẫn sai đơn vị hành chính, quốc gia và năm tháng, ví dụ "El Salvador là một thành phố ở miền nam Chile", và đôi khi lặp vòng.
- Mô hình nhớ ít về từng người hay địa danh cụ thể. Bản ứng dụng trước bù bằng cách đặt đoạn đầu bài Wikipedia trước đoạn mở đầu: trên dev, câu điền đúng tăng từ 68,3% lên 98,3%; trên bộ test thứ ba, từ 49,0% lên 100%. Đáp án thường đã nằm trong đoạn đó. Mô hình này chưa được train để dùng đoạn văn đặt trước, nên vẫn viết ngược đoạn nguồn hoặc bịa số, năm ở khoảng một nửa số câu sinh ([RESULTS_WIKI_EVAL](RESULTS_WIKI_EVAL.md#đọc-đoạn-mở-đầu-bài-wikipedia-trước-prompt)).
- Train từ đầu dùng số bước gấp đôi và LR gấp bốn so với train tiếp từ v3, nên chưa tách được phần cải thiện do khởi tạo, do LR hay do số bước.
- Mô hình hỏi đáp `gpt-instruction-v4` tiếp tục từ v3; `gpt-instruction-v5` tiếp tục từ `gpt-wiki-v4` (mục dưới).

## gpt-instruction-v5 — mô hình hỏi đáp (thí nghiệm, chỉ qua CLI)

`gpt-instruction-v5` tinh chỉnh `gpt-wiki-v4` bằng đúng dữ liệu, loss chỉ tính trên câu trả lời và driver của vòng robust v4. Kiến trúc, 27.684.096 tham số, context 256 và tokenizer giữ nguyên; không dùng weights pretrained bên ngoài. Khi có bundle này, `scripts.answer` dùng nó thay cho `gpt-instruction-v4`; ứng dụng không mở mô hình hỏi đáp.

- **Chọn checkpoint:** chọn bằng validation robust trong hai seed, không dùng test.
- **Kiểm định w4 (không đạt):** điều kiện khóa trước về sự thật chỉ học lúc pretrain và về không thoái lui không đạt. Đọc đoạn tăng khoảng +0,10 F1 so với `gpt-instruction-v4`.
- **Kiểm định w5 (đạt):** ở bộ test mới, so với `gpt-instruction-v4`:
  - đọc đoạn F1 0,863 so với 0,749 (+0,115 [+0,081; +0,150]); riêng đoạn mở đầu bài nhiều câu 0,772 so với 0,625;
  - câu đã học, hỏi không kèm đoạn, 0,726 so với 0,594;
  - chủ thể chỉ có trong pretrain 0,296 so với 0,266.
- **Giới hạn:**
  - Khi đoạn văn không chứa câu trả lời, mô hình thường trả lại một câu của đoạn, nói về chủ thể khác.
  - Với chủ thể ngoài dữ liệu tinh chỉnh, mô hình vẫn bịa, ví dụ "Phở là gì?".
  - Câu hỏi khác dạng định nghĩa vẫn sai, ví dụ "Thủ đô của Việt Nam là thành phố nào?".
  - Mọi chỉ số đo trùng từ, không phải đúng sự thật.
- **Ví dụ đọc đoạn về Hà Nội và Sao Hỏa:** v5 trả đúng câu về Hà Nội; `gpt-instruction-v4` trộn hai chủ thể thành một câu.

Chi tiết, cả kết quả không đạt: [RESULTS_INSTRUCTION_V5](RESULTS_INSTRUCTION_V5.md).

## V4 — định nghĩa và đọc đoạn

V4 tiếp tục GPT-L v3 của dự án, không dùng weights pretrained bên ngoài. Kiến trúc 27.684.096 tham số/context 256 và tokenizer 8.192 được giữ nguyên. Answer-only loss mask toàn bộ prompt, học answer và EOS; optimizer/RNG/schedule mới ở mỗi pha. Không tra cứu hoặc sao chép đáp án bằng mã khi gọi model.

Dữ liệu vòng robust gồm 11.908 bài/237.972 mẫu huấn luyện, 9.249.976 answer targets mỗi epoch; mỗi bài có 16 cách hỏi định nghĩa và bốn biến thể đọc đoạn. Vòng diverse trước đó có 59.493 mẫu và được giữ để đối chiếu. Câu định nghĩa lấy từ corpus Wikipedia 2023 đã có, câu hỏi tạo bằng quy tắc. Phần đọc đoạn cung cấp hai định nghĩa; không phải bộ đọc hiểu suy luận tổng quát. Chia ID/nhóm định nghĩa, loại holdout v2/v3 và kiểm prompt trùng; chưa loại mọi trùng nghĩa.

Chọn model bằng validation, khóa hash trước test. “Known” là các kiến thức đã nằm trong train với cách hỏi mới; “reading” là bài mới nhưng đáp án nằm trong đoạn cung cấp. Các số F1/EM đo trùng đáp án, không chứng minh đúng sự thật. Test diverse đã lộ lỗi cách hỏi; vòng robust dùng bộ mới với ID probe và tám khuôn hỏi riêng cho mỗi split. Không gọi test cũ là độc lập cho model robust. Đối chứng viết tiếp tự nhiên, 128 câu hỏi bổ sung cũ và toàn bộ 16 probe công khai được giữ. Xem [RESULTS_INSTRUCTION_V4](RESULTS_INSTRUCTION_V4.md).

Bundle `gpt-instruction-v4` vẫn dùng được qua `scripts.answer --bundle artifacts/models/gpt-instruction-v4`; có thể truyền đoạn văn trực tiếp bằng `--context`. Không có bộ tìm kiếm tự động trong đường gọi này. Mô hình chưa đủ bằng chứng làm trợ lý hội thoại tổng quát, vẫn có thể bịa tên riêng, ngày tháng và khái niệm chưa biết. Metadata trả `knowledge_verified=false`; câu văn tự tin không phải bằng chứng đúng.

Robust chọn phase-3-last sau khi phase4 không cải thiện. Trên cùng test mới, known exact match tăng 63→78/128, reading 40→55/128; F1 tương ứng 66,13→74,23% và 75,72→89,01%. Tám định nghĩa công khai khớp train, nhưng tám yêu cầu rộng hơn đều chưa đạt. Ví dụ đọc đoạn có Hà Nội và Sao Hỏa bị trộn thành một câu sai. Vì vậy không coi điểm trùng đáp án cao là đủ tin cậy để triển khai trả lời tự động cho người dùng cuối.

## Gói v3 được giữ để đối chiếu

`gpt-quality-v3`: GPT 12 lớp, 6 head, d_model 384, context 256, 27.684.096 tham số. Tiếp tục từ weights GPT-L v2 seed42 best, giữ tokenizer BPE 8.192 token. Mỗi pha có optimizer/RNG/lịch LR mới. Chọn minimum validation NLL rồi khóa hash trước test, không chọn bằng chất lượng trên test. Kết quả từng pha, hash, ngân sách và phép so cùng test/context tại [RESULTS_V3](RESULTS_V3.md).

V3 dùng 22.043/458/489 bài train/val/test, tương ứng 34.640.415/644.994/749.144 target có EOS. Quét bốn shard, lọc prose và loại ID v2/đoạn dài chung với v2. Nhóm đoạn trùng và khuôn mở đầu trước chia; chưa loại được mọi trùng lặp ngữ nghĩa. Chỉ một nhánh tiếp tục huấn luyện v3, chưa có độ dao động nhiều seed cho toàn bộ quy trình.

Kho của ứng dụng hiện hành, `wiki-reference-v8`, có 227.086 bài/599.707 đoạn, kèm bảng 318.902 tên đổi hướng, tên của 934.061 bài ngắn và một kho câu thân bài; nó giữ cả các đoạn đầu ngắn hơn 120 ký tự mà kho trước bỏ, và có 941 bài val/test v3 mà kho trước loại ra. Kho trước, `wiki-reference-v3-alias`, có 226.145 bài/596.919 đoạn mở đầu. Loại tất cả 947 ID val/test v3. Trong thí nghiệm v3, kho không được đưa vào training hoặc phép chấm mô hình. V4 tạo bộ định nghĩa được lọc riêng từ corpus này và ghi provenance mới; không dùng chỉ mục tra cứu trong inference. Kết quả tra cứu là đoạn nguyên văn và URL, không phải câu trả lời do model tổng hợp. Tài liệu chốt năm 2023; bộ lọc thời sự theo từ/năm chưa nhận diện được mọi cách hỏi. Xem [REFERENCE_SEARCH](REFERENCE_SEARCH.md).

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

Đã đọc đủ 72 mẫu cố định của v2/v3. V3 vẫn viết sai về Hà Nội, trí tuệ nhân tạo và Mặt Trời. Tỷ lệ lặp trigram trung bình ở chế độ greedy tăng từ 35,22% lên 44,89%; PPL tốt hơn không đồng nghĩa câu trả lời đúng hơn. Chế độ demo có 0% lặp trigram do ràng buộc giải mã. Đây là kiểm tra mẫu, chưa phải đánh giá mù bởi người. Trong bản 1.1.0, vì các lỗi này giao diện mở mặc định tab **Tra cứu có nguồn**. Bản 1.2.0 có tab **Thử mô hình tự huấn luyện** cho v4 với giới hạn được nêu riêng. Bản hiện tại chỉ còn chức năng viết tiếp bằng `gpt-wiki-v5`; khi có kho tra cứu, mô hình đọc đoạn đầu bài Wikipedia của chủ thể, hoặc một câu của bài, trước đoạn mở đầu. Tra cứu nguyên văn chạy bằng CLI `scripts.ask`. Toàn bộ mẫu và nhận xét ở `outputs/quality-v3/samples`.

Các mẫu sinh còn lặp, chuyển chủ đề và tạo thông tin sai. Corpus nhỏ, thiên lệch nội dung, ngữ cảnh ngắn; không đánh giá hội thoại, kiến thức thực tế, an toàn, thiên lệch xã hội hoặc nội dung ngoài miền. Nhóm khuôn câu không loại được mọi near-duplicate/ngữ nghĩa. Không dùng đầu ra làm nguồn sự thật.

Chế độ demo giảm lặp dùng repetition penalty 1,15 và cấm lặp trigram token; lọc UTF-8 tránh byte không hợp lệ. Các ràng buộc này thay phân phối sampling, không thay weights hoặc PPL benchmark, không bảo đảm mạch lạc hay tính đúng. CLI `scripts.demo --raw` tắt các ràng buộc này để đối chiếu.

## Nguồn và phân phối

Nguồn dữ liệu: người đóng góp Wikipedia tiếng Việt; URL từng bài có trong corpus, attribution/revision/license tags có trong manifest. Dataset card gốc ghi CC BY-SA 3.0/GFDL. Giữ thông tin nguồn khi chuyển giao dữ liệu. Mã nguồn kế thừa các nhánh A/B của dự án Mini-GPT; không tự gán giấy phép mới cho phần của nhóm. Gói này phục vụ học tập và thực nghiệm, không phải tuyên bố quyền phát hành thương mại.

Không có telemetry hoặc API mạng trong đường sinh văn bản. Lịch sử prompt chỉ lưu khi người dùng chọn lưu kết quả. Checksum phát hiện thay đổi/tệp hỏng; không thay thế xác thực nguồn tải tin cậy.
