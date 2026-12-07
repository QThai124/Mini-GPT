# Bộ đo viết tiếp bách khoa (wiki-eval v1)

Bộ đo này kiểm tra mô hình khi viết tiếp văn bách khoa tiếng Việt: có chọn đúng sự thật phổ biến không, có giữ đúng chủ thể và loại thực thể không. Nó khớp miền Wikipedia của dữ liệu train hơn bộ 24 prompt đời thường trong `configs/continuation_eval.json`. Phần dev đã đo cho ba mô hình ban đầu và các mô hình train trên dữ liệu v4 (mục "Mô hình train trên dữ liệu v4"). Phần test của v1 đã mở một lần; bộ test bổ sung `configs/wiki-eval-v2-test` cũng đã mở một lần để xác nhận `gpt-wiki-v4` (mục "Bộ test bổ sung").

## Dữ liệu

Mọi mục lấy từ câu đầu của bài Wikipedia tiếng Việt trong cơ sở dữ liệu tra cứu cục bộ `artifacts/knowledge/wiki-reference-v3-alias`. Mỗi mục giữ câu nguồn và URL. `scripts/build_wiki_eval.py` chọn mục một cách tất định: chủ thể được nhiều bài khác nhắc tới đứng trước, hòa thì xếp theo SHA-256; mỗi chủ thể chỉ dùng một lần trong cả bộ.

**Câu điền sự thật** (`cloze.jsonl`, 288 câu). Mỗi câu gồm chủ thể và phần câu ngay trước đáp án. Với quốc tịch, đó là phần đầu câu nguồn, ví dụ "Abraham Lincoln là một chính khách và luật sư người" → " Mỹ"; các quan hệ khác dùng khuôn cố định như "Stephen King sinh năm" hay "Paris là thủ đô của". Đáp án luôn được chép từ câu nguồn. Các câu chia thành khối 5 câu (châu lục: 4 câu); đáp án lựa chọn của một câu là đáp án đúng của mọi câu trong khối. Nếu bỏ qua chủ thể và luôn chọn cùng một đáp án, mô hình chỉ đúng một câu trong mỗi khối; mức ngẫu nhiên là 20,8%.

| Quan hệ | Dev | Test |
|---|---:|---:|
| Quốc tịch | 25 | 25 |
| Nghề nghiệp | 20 | 30 |
| Năm sinh | 20 | 30 |
| Thủ đô | 15 | 25 |
| Châu lục | 20 | 28 |
| Thành phố thuộc quốc gia | 20 | 30 |
| Tổng | 120 | 168 |

**Prompt viết tiếp** (`prompts.jsonl`, 60 prompt dạng "<tên> là"). Có 6 nhóm (người, thành phố, quốc gia, khoa học/tự nhiên, lịch sử, văn hóa), mỗi nhóm 10 prompt, 5 dev và 5 test. Nửa mỗi nhóm là chủ thể liên quan Việt Nam; riêng nhóm quốc gia chỉ có một chủ thể như vậy đạt điều kiện chọn.

**Chia dev/test** cố định theo SHA-256, phân tầng theo quan hệ hoặc nhóm và theo cờ liên quan Việt Nam. 59 chủ thể đã xuất hiện trong các bản nháp lúc xây bộ đo được buộc vào dev. 12 chủ thể bị loại sau khi đọc từng mục, vì đáp án mơ hồ hoặc xếp nhầm nhóm; lý do ghi trong `configs/wiki-eval-v1/review.json`.

**Khóa bộ đo.** `summary.json` ghi SHA-256 của cơ sở dữ liệu, split train v3, mã dựng, tệp review và hai tệp đầu ra. `tests/test_build_wiki_eval.py` kiểm các hash này và kiểm không chủ thể đã thấy nào nằm trong test. `.gitattributes` giữ nguyên byte của thư mục khi checkout.

**Mức xuất hiện trong train v3.** 284/288 chủ thể có trong ít nhất một bài của split train v3; ở 244 câu, chủ thể và đáp án cùng xuất hiện trong một bài; 48 câu nguồn có nguyên văn trong train v3. Vì vậy trên v3, câu điền sự thật đo cả khả năng nhớ lại văn bản đã học. Dữ liệu train mới cần loại các câu nguồn này: `data/eval_decontam.py` bỏ mọi đoạn chứa câu nguồn của một mục dev hoặc test, so khớp sau NFC, chữ thường, gộp khoảng trắng và cả khi bỏ phần trong ngoặc; tùy chọn `--drop-source-articles` bỏ luôn bài nguồn. Chạy thử trên split train v3, công cụ tìm thấy 55 đoạn ở 55 bài, tổng 24.047 ký tự.

## Cách chấm

- **Câu điền sự thật.** Chỉ số chính `raw`: chọn đáp án có tổng log-xác suất lớn nhất sau câu hỏi. `prior_only` thay chủ thể bằng "Người này", "Thành phố này" hoặc "Quốc gia này", nên chỉ đo thiên lệch theo đáp án; `calibrated` = raw − prior_only. `greedy_top1`: giải mã greedy viết ra đúng đáp án. Hòa tính là sai.
- **Viết tiếp.** Một lượt greedy và hai seed lấy mẫu (T=0,8, top-k 40, top-p 0,9, phạt lặp 1,15, cấm lặp 3-gram), tối đa 48 token, dừng ở cuối câu. Chỉ số tự động chính là tỷ lệ lạc khuôn: câu đầu mô tả chủ thể bằng khuôn của bài sơ khai (loài, xã/phường/huyện, tỉnh/quận/tiểu bang, thành phố, đô thị, tiểu hành tinh, phim) trong khi chủ thể không thuộc loại đó. Kèm tỷ lệ lặp 4-gram và số câu có ký tự thay thế.
- **So sánh.** Paired bootstrap 10.000 lần, seed 0: câu điền sự thật theo câu và theo khối, viết tiếp theo prompt. Chỉ gọi là khác biệt rõ khi mọi khoảng tin cậy 95% của chỉ số nằm cùng một phía của 0.
- **Chấm mù.** `scripts/wiki_review.py export` ghép câu sinh của hai mô hình thành phiếu không ghi tên mô hình; người chấm đánh 4 tiêu chí (đúng chủ thể, đúng loại thực thể, không mâu thuẫn prompt, trôi chảy). `compare` tính tỷ lệ đạt, kappa giữa hai người chấm và chênh lệch theo prompt cho từng người. Chỉ số chính là chênh lệch theo prompt sau khi lấy trung bình các người chấm. Phiếu HTML tự giữ phần đã chấm trong trình duyệt, nạp lại được tệp JSON đã lưu, và cảnh báo trước khi lưu nếu đoạn không đạt chưa ghi lý do. Phần này cần người chấm thật và chưa có kết quả.
- **Test** chỉ mở một lần, sau khi khóa mô hình (`--open-test`).

## Kết quả trên dev

Báo cáo đầy đủ nằm trong `outputs/wiki-eval-v1-dev/`.

**Câu điền sự thật** (120 câu, ngẫu nhiên 20,8%; MRR tính cho raw):

| Mô hình | raw | prior_only | calibrated | MRR | greedy top-1 |
|---|---:|---:|---:|---:|---:|
| GPT-L v3 | 39,2% | 20,8% | 45,8% | 0,601 | 14,2% |
| GPT-L v2 | 30,0% | 21,7% | 28,3% | 0,529 | 6,7% |
| `gpt-continuation-6x512` | 30,0% | 20,0% | 36,7% | 0,536 | 17,5% |

prior_only của cả ba mô hình nằm quanh mức ngẫu nhiên, đúng như thiết kế khối cân bằng.

**Viết tiếp** (30 prompt; tỷ lệ lạc khuôn):

| Mô hình | Greedy | Seed 42 | Seed 43 | Chung | Lặp 4-gram |
|---|---:|---:|---:|---:|---:|
| GPT-L v3 | 70,0% | 43,3% | 70,0% | 61,1% | 0,010 |
| GPT-L v2 | 80,0% | 70,0% | 83,3% | 77,8% | 0,057 |
| `gpt-continuation-6x512` | 3,3% | 0,0% | 23,3% | 8,9% | 0,015 |

**So sánh cặp** (v3 trừ mô hình kia, điểm phần trăm, khoảng 95%):

| Chỉ số | v3 − GPT-L v2 | v3 − 6x512 |
|---|---|---|
| raw theo câu | +9,2 [+0,8; +17,5] | +9,2 [0,0; +18,3] |
| raw theo khối | +9,0 [+1,0; +16,6] | +8,6 [+0,8; +16,8] |
| calibrated theo câu | +17,5 [+6,7; +28,3] | +9,2 [−0,8; +19,2] |
| greedy top-1 | +7,5 [+1,7; +13,3] | −3,3 [−10,8; +4,2] |
| Lạc khuôn theo prompt | −16,7 [−28,9; −5,6] | +52,2 [+40,0; +63,3] |

V3 chọn đúng sự thật nhiều hơn GPT-L v2 và lạc khuôn ít hơn rõ. So với `gpt-continuation-6x512`, chênh lệch câu điền sự thật chưa rõ, còn v3 lạc khuôn nhiều hơn rõ. Mô hình 6x512 học chủ yếu văn bản tin tức, ít bài sơ khai, nên hiếm khi dùng các khuôn này; tỷ lệ lạc khuôn thấp chưa cho biết nó giữ đúng chủ thể, phần đó cần chấm mù.

Câu sinh của v3 cho thấy lỗi chủ yếu: "Hà Nội là" → "một xã thuộc huyện Hà Nội…", "Wolfgang Amadeus Mozart là" → "một loài cá biển…", "New Zealand là" → "một bộ phim truyền hình Hàn Quốc…". Trong 200 ký tự đầu các bài của train v3, "là (một) loài" có ở 850 bài, "là (một) bộ phim" ở 528 bài, "là (một) xã" ở 265 bài.

## Cách sinh và tỷ lệ lạc khuôn

Lưới giải mã trên v3, mỗi thiết lập ba seed 42/43/44, cùng top-p 0,9, phạt lặp 1,15, cấm lặp 3-gram (`outputs/wiki-eval-v1-dev/decoding-grid-profiles.json`):

| Thiết lập | Lạc khuôn trung bình | Theo seed |
|---|---:|---|
| T=0,3, top-k 40 | 62,2% | 46,7 / 70,0 / 70,0 |
| T=0,5, top-k 40 | 63,3% | 50,0 / 63,3 / 76,7 |
| T=0,5, top-k 10 | 60,0% | 40,0 / 63,3 / 76,7 |
| T=0,8, top-k 40 | 62,2% | 43,3 / 70,0 / 73,3 |
| Greedy | 70,0% | — |

T=0,3 so với T=0,8: 0,0 [−10,0; +10,0]; so với T=0,5 top-k 40: −1,1 [−7,8; +5,6]; so với T=0,5 top-k 10: +2,2 [−3,3; +7,8]. Greedy lạc khuôn nhiều hơn T=0,3 rõ: +7,8 [+1,1; +14,4]. Chênh lệch giữa các seed lớn hơn chênh lệch giữa các temperature, và ở T=0,3 ba seed vẫn cho trung bình 2,67 câu khác nhau mỗi prompt.

Hạ temperature không làm giảm lạc khuôn, nên demo không có chế độ "bách khoa" nhiệt độ thấp; chế độ mặc định giữ T=0,8 với các ràng buộc ít lặp. Nguyên nhân nằm ở điều mô hình đã học, không ở cách sinh. Bài mở đầu bằng khuôn sơ khai chỉ chiếm 9,4% ký tự train v3 (đo bằng `data/wiki_inventory.py`), nhưng chỉ 6/60 chủ thể prompt và 48/288 chủ thể câu điền sự thật có bài riêng trong train v3. Giả thuyết là với tên chưa gặp, mô hình dùng các khuôn mở đầu phổ biến nhất; giả thuyết này chưa được kiểm bằng thí nghiệm.

## PPL theo nhóm chủ đề

`configs/wiki-core-val-v1` gồm 300 bài, 6 nhóm × 50: người, thành phố, quốc gia, khoa học/tự nhiên, lịch sử, văn hóa/tổ chức. Nhóm và độ phổ biến tính như khi chọn chủ thể của bộ đo. Mỗi nhóm lấy các bài được nhiều bài khác nhắc tới nhất, chia vòng theo loại thực thể. Bài có trong train của GPT-L v2, GPT-L v3 hoặc phần Wikipedia của `gpt-continuation-6x512` bị bỏ, cũng như mọi chủ thể và bài nguồn của bộ đo; kho tra cứu đã loại sẵn val/test v3. Văn bản là các đoạn mở đầu lưu trong kho tra cứu (tối đa ba đoạn mỗi bài), nối bằng dòng trống như split train, không phải bài đầy đủ. Toàn bộ 300 bài đã được đọc; 18 bài sai nhóm (ví dụ "World Series" lọt vào nhóm lịch sử vì chữ "trận") được thay bằng bài kế tiếp, lý do ghi trong `review.json`.

Ba mô hình dùng chung tokenizer 8.192 token nên NLL theo token so được với nhau. GPT-L v2 chỉ có ngữ cảnh 128, nên cả ba được chấm thêm ở 128. Mỗi nhóm có 15–20 nghìn target.

| Mô hình | Ngữ cảnh | Người | Thành phố | Quốc gia | Khoa học | Lịch sử | Văn hóa | Gộp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-L v3 | 256 | 26,4 | 25,6 | 30,4 | 32,6 | 28,0 | 29,7 | 28,8 |
| 6x512 | 256 | 32,0 | 32,9 | 47,6 | 47,0 | 38,8 | 31,0 | 37,9 |
| GPT-L v3 | 128 | 29,1 | 27,6 | 33,0 | 35,3 | 30,0 | 32,2 | 31,2 |
| 6x512 | 128 | 35,7 | 35,7 | 53,2 | 51,5 | 42,6 | 34,0 | 41,7 |
| GPT-L v2 | 128 | 132,6 | 70,0 | 88,0 | 78,9 | 84,3 | 104,7 | 91,3 |

Bảng ghi PPL; cột Gộp là exp của NLL trung bình theo token trên cả 300 bài. Chênh lệch NLL (nat/token) có khoảng tin cậy 95% từ bootstrap ghép cặp theo bài, lấy mẫu lại trong từng nhóm:

- v3 − 6x512 ở 256: gộp −0,275 [−0,305; −0,245]. Rõ ở 5 nhóm, từ −0,195 (người) đến −0,446 (quốc gia). Nhóm văn hóa −0,044 [−0,111; +0,020], chưa rõ. Ở 128 kết quả cùng chiều.
- v3 − v2 ở 128: gộp −1,073 [−1,119; −1,030], rõ ở cả 6 nhóm.

V3 dự đoán đoạn mở đầu bách khoa tốt hơn 6x512 ở 5/6 nhóm, nhưng lạc khuôn ở 61% câu sinh so với 9% của 6x512. NLL đo khả năng dự đoán văn bản thật theo teacher forcing; nó không đo câu mô hình tự sinh có giữ đúng loại thực thể hay không. Vì vậy PPL chỉ dùng để chẩn đoán, không thay cho bộ đo viết tiếp và không làm gate. Chênh lệch nhỏ nhất ở nhóm văn hóa, nơi có nhiều bài về thể thao, phim và lễ hội; nguyên nhân chưa được kiểm.

Mốc so sánh: trên val v3 (458 bài đầy đủ chọn ngẫu nhiên), NLL ở context 256 là 3,487 với v3 và 3,820 với 6x512, cao hơn trên tập này (3,359 và 3,635). Hai tập khác nhau cả cách chọn bài lẫn phần bài được lấy, nên PPL của chúng không so trực tiếp với nhau.

Giới hạn riêng của tập này: các nước hiện đại phổ biến đã nằm trong train hoặc bộ đo, nên nhóm quốc gia chủ yếu là quốc gia trong lịch sử; chỉ 13/300 bài liên quan Việt Nam; mỗi nhóm chỉ 50 bài. Tập train mới phải bỏ 300 bài này (cột `id` của `selection.jsonl`) thì mới so PPL theo nhóm với v3 được.

## Mô hình train trên dữ liệu v4

`v4-wiki-r2` gồm train v3 và 64.987 bài Wikipedia mới, đã bỏ các đoạn chứa câu nguồn của bộ này. `v4-wiki-r3` bỏ thêm 136 đoạn chứa câu nguồn của bộ test bổ sung. Cách dựng ghi ở [MODEL_CARD](MODEL_CARD.md). Bốn phương án có cùng ngân sách khoảng 27,5–27,7 triệu tham số và context 256. Mỗi phương án train hai seed (3101, 3102). Thiết kế, điều kiện đạt và luật chọn được khóa trước khi train.

| Phương án | Khởi tạo | Dữ liệu | Bước | LR |
|---|---|---|---:|---:|
| L | weights v3 | r2 | 58.068 | 1,5e-4 |
| P | weights v3 | r3; 20% văn bản thuộc các bài phổ biến nhất được lặp 3 lần | 58.068 | 1,5e-4 |
| S | ngẫu nhiên (normal) | r3 | 116.124 | 6e-4 |
| W | ngẫu nhiên (normal); 12 × 408, embedding dùng chung | r3 | 116.124 | 6e-4 |

Kết quả trên dev (hai seed ghi theo thứ tự 3101 / 3102):

| Mô hình | raw | calibrated | greedy top-1 | Lạc khuôn | PPL val v3 |
|---|---:|---:|---:|---:|---:|
| GPT-L v3 | 39,2% | 45,8% | 14,2% | 61,1% | 32,68 |
| L | 50,0 / 49,2% | 55,8 / 55,8% | 16,7 / 16,7% | 47,8 / 46,7% | 22,29 / 22,31 |
| P | 50,8 / 50,0% | 60,8 / 60,0% | 16,7 / 16,7% | 51,1 / 51,1% | 22,70 / 22,67 |
| S | 68,3 / 65,0% | 68,3 / 64,2% | 30,0 / 26,7% | 35,6 / 34,4% | 17,15 / 17,20 |
| W | 60,8 / 57,5% | 63,3 / 61,7% | 31,7 / 29,2% | 33,3 / 28,9% | 17,15 / 17,14 |

So sánh cặp raw theo câu (điểm phần trăm, khoảng 95%):

| Phép so | 3101 | 3102 |
|---|---|---|
| S − v3 | +29,2 [+20,0; +38,3] | +25,8 [+16,7; +35,0] |
| S − L | +18,3 [+10,0; +26,7] | +15,8 [+7,5; +24,2] |
| W − S | −7,5 [−15,0; −0,8] | −7,5 [−15,0; 0,0] |
| P − L | +0,8 [−5,0; +6,7] | +0,8 [−5,0; +6,7] |

Lạc khuôn của S thấp hơn v3: −25,6 [−34,4; −16,7] và −26,7 [−35,6; −17,8] điểm. Cả bốn phương án đều đạt điều kiện. Raw dev trung bình hai seed là L 49,6%, P 50,4%, S 66,7% và W 59,2%. Luật chọn lấy phương án có giá trị cao nhất, rồi lấy seed có NLL val thấp hơn: S-s3101 (2,8422 so với 2,8454). Bundle của seed này là `gpt-wiki-v4`. Dev đã dùng để chọn, nên chênh lệch trên dev là ước lượng lạc quan.

**Lượt mở test v1.** Test v1 được mở một lần cho L, trước khi có P, S và W. So với v3, raw theo câu tăng +4,8 [−1,8; +11,3] (seed 3101) và +6,0 [−0,6; +13,1] (seed 3102). Lạc khuôn giảm 22,2 điểm ở cả hai seed. Cận dưới raw theo câu nhỏ hơn 0 ở cả hai seed, nên L không đạt điều kiện đã khóa và v3 vẫn là mô hình mặc định. Mức tăng tập trung ở 112 câu có bài nguồn trong train v4: +7,1 và +9,8 điểm. Ở 56 câu còn lại, mức tăng là +0,0 và −1,8 điểm. Test v1 đã dùng hết, nên các mô hình sau được xác nhận trên bộ test bổ sung.

## Bộ test bổ sung (wiki-eval-v2-test)

`configs/wiki-eval-v2-test` là bộ test thứ hai. Ứng viên vẫn được chọn trên dev của v1; bộ này chỉ dùng để xác nhận. Bộ đã mở một lần ngày 05/12/2026, kết quả ở mục "Kết quả trên bộ test bổ sung".

- **Cách dựng.** Cùng `scripts/build_wiki_eval.py`, cùng kho tra cứu, quy tắc chọn và cách chia khối như v1. Tùy chọn `--all-test` xếp mọi câu và prompt vào test. Mọi chủ thể của v1 bị loại: câu điền, prompt, chủ thể đã bỏ và chủ thể đã xem khi dựng, tổng 360 tên. Bộ dựng lấy các chủ thể kế tiếp theo độ phổ biến.
- **Cỡ.** 220 câu điền: mỗi quan hệ quốc tịch, nghề nghiệp, năm sinh, thành phố thuộc quốc gia có 50 câu; châu lục có 20 câu (5 khối), là toàn bộ phần còn dùng được. Không có quan hệ thủ đô, vì kho chỉ có đủ thủ đô cho v1. 60 prompt, 6 nhóm × 10. Cờ liên quan Việt Nam theo quy tắc của bộ dựng (câu nguồn nhắc Việt Nam ngoài ngoặc), nên nhóm quốc gia không có prompt nào mang cờ này, dù Chăm Pa và Nam Việt có liên hệ với lịch sử Việt Nam.
- **Duyệt mục.** Mọi câu và prompt được đọc theo tiêu chí của v1, kể cả chủ thể được đôn lên sau mỗi lượt loại. Ngoài 360 tên của v1, 26 chủ thể bị loại; lý do ghi trong `review.json`. Các lý do gồm: câu nguồn sai (ví dụ Mogilev thuộc Belarus nhưng câu được trích ra đáp án Nga), tên trùng với người hoặc nơi khác, đáp án nhiễu trong khối cũng đúng, đáp án thay đổi theo thời điểm, xếp nhầm nhóm, và chủ thể đã có câu sinh của mô hình trong báo cáo trước.
- **Khác v1.** Chủ thể ít phổ biến hơn. Trung vị số bài nhắc tới chủ thể: quốc tịch 6, nghề 5, năm sinh 5,5, thành phố 29,5 (test v1: 9; 9; 9,5; 79); prompt 48,5 (v1: 246,5). Vì vậy độ chính xác tuyệt đối không so được với v1; chỉ so chênh lệch ghép cặp giữa các mô hình đo cùng lúc.
- **Mức xuất hiện trong train.** `cloze.jsonl` ghi mức xuất hiện trong train v3 như v1: 197/220 chủ thể có trong ít nhất một bài, 156 câu có chủ thể và đáp án cùng bài, 21 câu nguồn có nguyên văn. `exposure-v4.json` (`scripts/wiki_eval_exposure.py`) ghi cho từng câu và prompt: bài nguồn có trong split train của v4-wiki-r2 hay không, cùng ba số đếm như trên. 121/220 câu và 14/60 prompt có bài nguồn trong train v4, và mọi câu nguồn của chúng có nguyên văn trong train, vì v4-wiki-r2 được dựng trước bộ này. Kết quả trên bộ này phải báo tách theo bài nguồn có hay không có trong train của mô hình. Dữ liệu train dựng sau cần bỏ đoạn chứa câu nguồn của bộ này (`data/eval_decontam.py`).
- **Trùng với val PPL.** 21 câu và 27 prompt có chủ thể thuộc 300 bài của `configs/wiki-core-val-v1`; train v4 đã bỏ các bài này, nên chúng thuộc nhóm bài nguồn ngoài train. PPL theo nhóm chỉ dùng để chẩn đoán, không dùng để chọn mô hình cho phép so trên bộ này.
- **Mở test.** Như v1: đo một lần, mọi mô hình của phép so cùng lúc, theo bản khóa viết trước khi mở. Nếu không đủ người chấm cho cả 60 prompt, chấm mù dùng 5 prompt đầu mỗi nhóm theo thứ tự SHA-256 của `id`.
- **Khóa.** `summary.json` ghi hash các đầu vào và đầu ra; `tests/test_build_wiki_eval.py` kiểm hash, kiểm mọi mục thuộc test, không chủ thể nào của v1 quay lại, và mỗi khối có đủ đáp án, mỗi đáp án một lần.

### Kết quả trên bộ test bổ sung

Bản khóa được viết trước khi đo. Nó ghi ứng viên S-s3101, seed kiểm S-s3102 và đối chứng v3. L, P và W chỉ được đo để chẩn đoán. Bản khóa cũng ghi điều kiện đạt và các nhóm báo tách.

Điều kiện đạt giống test v1, áp cho cả hai seed:
- cận dưới khoảng 95% của raw (S − v3) lớn hơn 0, cả theo câu lẫn theo khối;
- không chỉ số chính nào xấu đi rõ;
- hai seed cùng chiều.

Mọi mô hình được đo cùng lúc trên CPU, dùng cùng bundle với dev. Bản sao đã biên tập của bản khóa, các báo cáo và kết quả từng câu nằm ở `outputs/wiki-v4-results/`.

| Mô hình | raw | calibrated | greedy top-1 | Lạc khuôn | Câu lặp vòng |
|---|---:|---:|---:|---:|---:|
| GPT-L v3 | 37,7% | 39,1% | 12,7% | 57,8% | 8/180 |
| S (3101 là `gpt-wiki-v4`) | 52,7 / 50,0% | 55,0 / 55,0% | 23,6 / 22,7% | 37,2 / 35,0% | 5 / 7 |
| W | 48,2 / 53,6% | 52,7 / 53,2% | 21,4 / 21,4% | 39,4 / 34,4% | 3 / 3 |
| L | 43,2 / 44,1% | 45,5 / 42,3% | 17,3 / 15,9% | 43,3 / 43,3% | 6 / 5 |
| P | 44,1 / 42,3% | 46,8 / 47,3% | 18,2 / 17,3% | 45,0 / 43,9% | 15 / 14 |

| Chỉ số (S − v3) | 3101 | 3102 |
|---|---|---|
| raw theo câu | +15,0 [+7,7; +22,3] | +12,3 [+5,0; +19,5] |
| raw theo khối | +15,2 [+7,7; +22,9] | +12,4 [+5,3; +19,4] |
| calibrated theo câu | +15,9 [+9,1; +22,7] | +15,9 [+8,6; +23,2] |
| greedy top-1 | +10,9 [+6,4; +15,5] | +10,0 [+5,5; +14,5] |
| Lạc khuôn theo prompt | −20,6 [−30,6; −10,6] | −22,8 [−32,2; −13,9] |
| Lặp vòng theo prompt | −1,7 [−5,6; +1,7] | −0,6 [−5,0; +3,9] |

Gate đạt: hai seed cùng chiều, raw có cận dưới lớn hơn 0 cả theo câu lẫn theo khối, không chỉ số chính nào xấu đi.

Tách theo bài nguồn (raw theo câu, S − v3):

| Nhóm câu | n | v3 | S | S − v3 |
|---|---:|---:|---|---|
| Bài nguồn không có trong train v4 | 99 | 40,4% | 55,6 / 53,5% | +15,2 [+4,0; +26,3] / +13,1 [+2,0; +24,2] |
| Bài nguồn có trong train v4 | 121 | 35,5% | 50,4 / 47,1% | +14,9 [+5,0; +24,8] / +11,6 [+1,7; +21,5] |

Trong r3, không câu nguồn nào của 121 câu có bài nguồn trong train còn nguyên văn. Trong r2, dữ liệu của L, cả 121 câu nguồn vẫn còn nguyên văn. Khác L trên test v1, mức tăng của S có ở cả nhóm bài nguồn ngoài train.

Theo quan hệ (raw, %):

| Quan hệ | n | v3 | S |
|---|---:|---:|---|
| Quốc tịch | 50 | 44 | 74 / 74 |
| Nghề nghiệp | 50 | 24 | 40 / 38 |
| Năm sinh | 50 | 28 | 24 / 16 |
| Thành phố thuộc quốc gia | 50 | 50 | 64 / 64 |
| Châu lục | 20 | 50 | 75 / 70 |

Năm sinh là quan hệ duy nhất giảm. 50 câu không đủ để kết luận, nhưng chiều giảm lặp lại ở cả hai seed và ở L trên test v1 (23% → 20%).

Các mô hình chẩn đoán:
- W không khác S rõ. W − S raw theo câu là −4,5 [−10,0; +0,9] và +3,6 [−0,9; +8,2].
- L tăng ít hơn: +5,5 [−0,9; +11,8] và +6,4 [0,0; +12,3] so với v3.
- P cũng tăng ít hơn: +6,4 [+0,5; +12,3] và +4,5 [−1,8; +10,9]. P lặp vòng nhiều nhất.

Mức tăng raw của S trên bộ này bằng khoảng một nửa mức tăng trên dev. Chủ thể của bộ này cũng ít phổ biến hơn chủ thể của dev. Chưa có chấm mù. Câu sinh vẫn sai sự thật, ví dụ greedy viết "El Salvador là một thành phố ở miền nam Chile". Bộ test bổ sung đã dùng hết; phép so sau cần bộ test mới.

## Giới hạn

- Dev chỉ có 120 câu và 30 prompt; khoảng tin cậy rộng, chênh lệch dưới khoảng 10 điểm khó phân biệt.
- Tỷ lệ lạc khuôn chỉ bắt các khuôn đã liệt kê. Mô tả sai kiểu khác, ví dụ "Tết Nguyên Đán là một loại thuốc…", không bị tính; phần đó thuộc chấm mù.
- Danh sách khuôn và quy tắc chọn mục được đặt sau khi đọc dữ liệu và câu sinh trên dev; test chưa dùng cho việc này.
- Kết quả dev chưa phải kết quả cuối. Test mở một lần cho mô hình đã khóa.
- Cả test v1 và bộ test bổ sung đều đã mở. Các mô hình v4 chưa được chấm mù; kết luận về chúng chỉ dựa trên câu điền và tỷ lệ lạc khuôn.

## Tái tạo

```powershell
.venv\Scripts\python.exe -m scripts.wiki_eval cloze --bundle artifacts/models/gpt-quality-v3 --items configs/wiki-eval-v1/cloze.jsonl --split dev --output results/v3-cloze.json
.venv\Scripts\python.exe -m scripts.wiki_eval generate --bundle artifacts/models/gpt-quality-v3 --prompts configs/wiki-eval-v1/prompts.jsonl --split dev --output results/v3-generate.json
.venv\Scripts\python.exe -m scripts.wiki_eval compare --first results/v3-cloze.json --second results/v2-cloze.json --output results/v3-vs-v2-cloze.json
.venv\Scripts\python.exe -m scripts.wiki_eval generate --bundle artifacts/models/gpt-quality-v3 --prompts configs/wiki-eval-v1/prompts.jsonl --split dev --profiles outputs/wiki-eval-v1-dev/decoding-grid-profiles.json --output results/v3-grid.json
.venv\Scripts\python.exe -m scripts.wiki_eval compare-profiles --report results/v3-grid.json --first t0.3-k40-s42 t0.3-k40-s43 t0.3-k40-s44 --second t0.8-k40-s42 t0.8-k40-s43 t0.8-k40-s44 --output results/t03-vs-t08.json
```

Thay `--bundle` bằng `artifacts/models/gpt-large-v2` hoặc `artifacts/models/gpt-continuation-6x512` để có báo cáo của hai mô hình còn lại. Chạy trên CPU; cùng mô hình và cùng tệp dữ liệu cho kết quả giống hệt. Mỗi báo cáo ghi SHA-256 của trọng số, tokenizer, tệp dữ liệu và mã chấm. Không lệnh nào ghi đè tệp đã có. Dựng lại bộ đo vào một thư mục mới:

```powershell
.venv\Scripts\python.exe -m scripts.build_wiki_eval --exclude configs/wiki-eval-v1/review.json --out results/wiki-eval-rebuild
```

Lệnh này cần cơ sở dữ liệu tra cứu và split train v3, hai thứ được phân phối riêng cùng mô hình. Hai tệp đầu ra phải trùng hash `outputs_sha256` trong `configs/wiki-eval-v1/summary.json`.

Bộ test bổ sung và mức xuất hiện trong train v4 (split train v4-wiki-r2 được phân phối riêng; hash ghi trong `exposure-v4.json`):

```powershell
.venv\Scripts\python.exe -m scripts.build_wiki_eval --exclude configs/wiki-eval-v2-test/review.json --out results/wiki-eval-v2-rebuild --all-test
.venv\Scripts\python.exe -I scripts/wiki_eval_exposure.py --set configs/wiki-eval-v2-test --train outputs/v4-wiki-r2/splits/train.jsonl --label outputs/v4-wiki-r2/splits/train.jsonl --out results/exposure-v4.json
```

Đo `gpt-wiki-v4` trên bộ test bổ sung và so với v3 (đổi `--bundle` thành `artifacts/models/gpt-quality-v3` để có báo cáo v3):

```powershell
.venv\Scripts\python.exe -m scripts.wiki_eval cloze --bundle artifacts/models/gpt-wiki-v4 --items configs/wiki-eval-v2-test/cloze.jsonl --split test --open-test --output results/wiki-v4-v2-cloze.json
.venv\Scripts\python.exe -m scripts.wiki_eval generate --bundle artifacts/models/gpt-wiki-v4 --prompts configs/wiki-eval-v2-test/prompts.jsonl --split test --open-test --output results/wiki-v4-v2-generate.json
.venv\Scripts\python.exe -m scripts.wiki_eval compare --first results/wiki-v4-v2-cloze.json --second results/v3-v2-cloze.json --output results/wiki-v4-vs-v3-v2-cloze.json
```

`outputs/wiki-v4-results/cloze-items.json` ghi đúng/sai raw của từng câu, cho mọi mô hình, trên dev và bộ test bổ sung. `v2-test-groups.json` ghi các nhóm báo tách. Hai tệp này đủ để tính lại mọi phép so ghép cặp ở trên. `bundle-validation.json` ghi hash của bundle. Tệp này cũng ghi kết quả chạy lại dev trên một máy CPU khác: cả 120 câu điền chọn giống báo cáo gốc, 90/90 câu sinh trùng khớp.

PPL theo nhóm và phép so ghép cặp (đổi `--bundle`, `--manifest` để có các báo cáo còn lại; bản lưu ở `outputs/wiki-core-val-v1/`):

```powershell
.venv\Scripts\python.exe -m scripts.article_nll score --bundle artifacts/models/gpt-quality-v3 --manifest configs/wiki-core-val-v1/manifest-256.json --splits core_person core_city core_country core_science core_history core_culture --output results/v3-core-256.json
.venv\Scripts\python.exe -m scripts.article_nll compare --first results/v3-core-256.json --second results/6x512-core-256.json --output results/v3-vs-6x512-core-256.json
.venv\Scripts\python.exe -m scripts.build_wiki_core_val --used v2=outputs/v2-grouped/splits/train.jsonl --used v3=outputs/v3-expanded/splits/train.jsonl --used 6x512=outputs/continuation-news-augmentation-v2/augmented.jsonl --review configs/wiki-core-val-v1/review.json --out results/wiki-core-val-rebuild
```

Tổng NLL của mỗi nhóm trùng với `scripts.heldout_nll` trên cùng manifest. Khi dựng lại, sáu tệp `core_*.jsonl` và `selection.jsonl` phải trùng hash trong `configs/wiki-core-val-v1/summary.json`; hai manifest khác hash vì ghi đường dẫn thư mục đầu ra. Lệnh dựng cần thêm ba tệp train được phân phối riêng.
