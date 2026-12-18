# Bộ đo viết tiếp bách khoa (wiki-eval v1)

Bộ đo này kiểm tra mô hình khi viết tiếp văn bách khoa tiếng Việt: có chọn đúng sự thật phổ biến không, có giữ đúng chủ thể và loại thực thể không. Nó khớp miền Wikipedia của dữ liệu train hơn bộ 24 prompt đời thường trong `configs/continuation_eval.json`. Phần dev đã đo cho ba mô hình ban đầu và các mô hình train trên dữ liệu v4 (mục "Mô hình train trên dữ liệu v4"). Phần test của v1 đã mở một lần; bộ test bổ sung `configs/wiki-eval-v2-test` cũng đã mở một lần để xác nhận `gpt-wiki-v4` (mục "Bộ test bổ sung").

## Dữ liệu

Mọi mục lấy từ câu đầu của bài Wikipedia tiếng Việt trong cơ sở dữ liệu tra cứu cục bộ `artifacts/knowledge/wiki-reference-v3-alias`. Mỗi mục giữ câu nguồn và URL. `scripts/analysis/build_wiki_eval.py` chọn mục một cách tất định: chủ thể được nhiều bài khác nhắc tới đứng trước, hòa thì xếp theo SHA-256; mỗi chủ thể chỉ dùng một lần trong cả bộ.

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
- **Chấm mù.** `scripts/analysis/wiki_review.py export` ghép câu sinh của hai mô hình thành phiếu không ghi tên mô hình; người chấm đánh 4 tiêu chí (đúng chủ thể, đúng loại thực thể, không mâu thuẫn prompt, trôi chảy). `compare` tính tỷ lệ đạt, kappa giữa hai người chấm và chênh lệch theo prompt cho từng người. Chỉ số chính là chênh lệch theo prompt sau khi lấy trung bình các người chấm. Phiếu HTML tự giữ phần đã chấm trong trình duyệt, nạp lại được tệp JSON đã lưu, và cảnh báo trước khi lưu nếu đoạn không đạt chưa ghi lý do. Phần này cần người chấm thật và chưa có kết quả.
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

Với v3, hạ temperature không làm giảm lạc khuôn, nên bản demo dùng v3 giữ T=0,8 với các ràng buộc ít lặp. Với `gpt-wiki-v4` thì greedy tốt hơn lấy mẫu; ứng dụng hiện dùng greedy ([cách sinh của ứng dụng](#cách-sinh-của-ứng-dụng)). Nguyên nhân nằm ở điều mô hình đã học, không ở cách sinh. Bài mở đầu bằng khuôn sơ khai chỉ chiếm 9,4% ký tự train v3 (đo bằng `data/wiki_inventory.py`), nhưng chỉ 6/60 chủ thể prompt và 48/288 chủ thể câu điền sự thật có bài riêng trong train v3. Giả thuyết là với tên chưa gặp, mô hình dùng các khuôn mở đầu phổ biến nhất; giả thuyết này chưa được kiểm bằng thí nghiệm.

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

- **Cách dựng.** Cùng `scripts/analysis/build_wiki_eval.py`, cùng kho tra cứu, quy tắc chọn và cách chia khối như v1. Tùy chọn `--all-test` xếp mọi câu và prompt vào test. Mọi chủ thể của v1 bị loại: câu điền, prompt, chủ thể đã bỏ và chủ thể đã xem khi dựng, tổng 360 tên. Bộ dựng lấy các chủ thể kế tiếp theo độ phổ biến.
- **Cỡ.** 220 câu điền: mỗi quan hệ quốc tịch, nghề nghiệp, năm sinh, thành phố thuộc quốc gia có 50 câu; châu lục có 20 câu (5 khối), là toàn bộ phần còn dùng được. Không có quan hệ thủ đô, vì kho chỉ có đủ thủ đô cho v1. 60 prompt, 6 nhóm × 10. Cờ liên quan Việt Nam theo quy tắc của bộ dựng (câu nguồn nhắc Việt Nam ngoài ngoặc), nên nhóm quốc gia không có prompt nào mang cờ này, dù Chăm Pa và Nam Việt có liên hệ với lịch sử Việt Nam.
- **Duyệt mục.** Mọi câu và prompt được đọc theo tiêu chí của v1, kể cả chủ thể được đôn lên sau mỗi lượt loại. Ngoài 360 tên của v1, 26 chủ thể bị loại; lý do ghi trong `review.json`. Các lý do gồm: câu nguồn sai (ví dụ Mogilev thuộc Belarus nhưng câu được trích ra đáp án Nga), tên trùng với người hoặc nơi khác, đáp án nhiễu trong khối cũng đúng, đáp án thay đổi theo thời điểm, xếp nhầm nhóm, và chủ thể đã có câu sinh của mô hình trong báo cáo trước.
- **Khác v1.** Chủ thể ít phổ biến hơn. Trung vị số bài nhắc tới chủ thể: quốc tịch 6, nghề 5, năm sinh 5,5, thành phố 29,5 (test v1: 9; 9; 9,5; 79); prompt 48,5 (v1: 246,5). Vì vậy độ chính xác tuyệt đối không so được với v1; chỉ so chênh lệch ghép cặp giữa các mô hình đo cùng lúc.
- **Mức xuất hiện trong train.** `cloze.jsonl` ghi mức xuất hiện trong train v3 như v1: 197/220 chủ thể có trong ít nhất một bài, 156 câu có chủ thể và đáp án cùng bài, 21 câu nguồn có nguyên văn. `exposure-v4.json` (`scripts/analysis/wiki_eval_exposure.py`) ghi cho từng câu và prompt: bài nguồn có trong split train của v4-wiki-r2 hay không, cùng ba số đếm như trên. 121/220 câu và 14/60 prompt có bài nguồn trong train v4, và mọi câu nguồn của chúng có nguyên văn trong train, vì v4-wiki-r2 được dựng trước bộ này. Kết quả trên bộ này phải báo tách theo bài nguồn có hay không có trong train của mô hình. Dữ liệu train dựng sau cần bỏ đoạn chứa câu nguồn của bộ này (`data/eval_decontam.py`).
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

## Cách sinh của ứng dụng

Mục này chọn cách sinh cho `gpt-wiki-v4`. Ứng dụng hiện tại (`gpt-wiki-v5`) giữ cách sinh này làm nền (`inference/defaults.py`): thêm các luật chép đoạn nguồn, và dùng beam search rộng 4 khi không có đoạn nguồn ([DEMO](DEMO.md)). Cách sinh được chọn trên 30 prompt dev, không dùng test. Mười một thiết lập cùng sinh tối đa 48 token và dừng ở cuối câu (`outputs/wiki-eval-v1-dev/gpt-wiki-v4-decoding-profiles.json`). Ngoài tỷ lệ lạc khuôn, báo cáo đếm câu nêu đúng loại: câu đầu chứa tên loại của chủ thể ghi trong dữ liệu nguồn, ví dụ "hành tinh" hay "nhà soạn nhạc". Chỉ số này tính trên 29 prompt có loại đã biết. Lặp vòng là câu có tỷ lệ 4-gram lặp từ 0,2 trở lên hoặc chưa hết câu sau 48 token.

| Thiết lập | Lạc khuôn | Nêu đúng loại | Lặp 4-gram trung bình | Lặp vòng |
|---|---:|---:|---:|---:|
| Greedy | 20,0% | 41,4% | 0,072 | 3/30 |
| Greedy, phạt lặp 1,15, cấm lặp 3-gram, UTF-8 trọn vẹn (ứng dụng) | 20,0% | 41,4% | 0 | 0/30 |
| T=0,5, top-k 40, top-p 0,9, cùng ràng buộc, seed 42/43/44 | 28,9% | 33,3% | 0 | 0/90 |
| T=0,8, top-k 40, top-p 0,9, cùng ràng buộc, seed 42/43/44 | 35,6% | 26,4% | 0 | 1/90 |
| T=0,8, không ràng buộc, seed 42/43/44 | 35,6% | 26,4% | 0,002 | 2/90 |

| So sánh theo prompt | Lạc khuôn | Nêu đúng loại |
|---|---|---|
| Ứng dụng − T=0,8 | −15,6 [−27,8; −3,3] | +14,9 [0,0; +31,0] |
| Ứng dụng − T=0,5 | −8,9 [−18,9; +1,1] | +8,0 [−1,1; +18,4] |
| Ứng dụng − greedy | 0,0 | 0,0 |

So với T=0,8, cách sinh của ứng dụng lạc khuôn ít hơn rõ. Cận dưới của chênh lệch nêu đúng loại bằng 0, nên chỉ số này chưa đủ để gọi là rõ. So với T=0,5, cả hai chênh lệch chưa rõ. Hai ràng buộc lặp không đổi tỷ lệ lạc khuôn; chúng bỏ được ba vòng lặp của greedy, ví dụ "Wolfgang Amadeus Mozart là một nhà soạn nhạc, nhà soạn nhạc, …". Lặp 4-gram giảm −0,072 [−0,150; −0,011]. Greedy có ràng buộc được chọn vì đứng đầu ở cả hai chỉ số và cho cùng văn bản với cùng đoạn mở đầu. Trên v3, greedy lạc khuôn nhiều hơn lấy mẫu, nên kết quả này không áp dụng cho mô hình khác.

Giới hạn: chỉ có 30 prompt; bộ dev này đã được dùng để chọn `gpt-wiki-v4`; chưa đo trên test và chưa chấm mù. Câu sinh vẫn sai sự thật. Ví dụ, ứng dụng viết "Wolfgang Amadeus Mozart là một nhà soạn nhạc, nghệ sĩ dương cầm người Đức." trong khi bài nguồn ghi Mozart là người Áo.

## Đọc đoạn mở đầu bài Wikipedia trước prompt

Mô hình nhớ ít về từng chủ thể cụ thể. Với tên người, địa danh hay sự kiện, greedy hay viết theo khuôn chung, ví dụ "Magnus Carlsen là một nhà soạn nhạc, nghệ sĩ dương cầm người Đức." Cách sinh không sửa được lỗi này vì mô hình không có thông tin đúng để chọn. Phần này giữ nguyên trọng số và đưa thêm văn bản nguồn (`inference/grounding.py`):

- Chủ thể là phần trước chữ "là" đầu tiên. Không có "là" thì lấy 2–8 từ viết hoa liền nhau ở đầu câu; đoạn mở đầu kiểu "Ngày xửa ngày xưa" không có chủ thể.
- Tìm bài trong kho tra cứu cục bộ `artifacts/knowledge/wiki-reference-v3-alias` (Wikipedia tiếng Việt 2023, [REFERENCE_SEARCH](REFERENCE_SEARCH.md)). Các phép đo ở dev và bộ test thứ ba dưới đây gõ đúng tên bài, nên bài được tìm theo tên bài. Cách tra tên ngắn, tên gọi khác và tên không dấu ở mục [Tra tên chủ thể gõ tự nhiên](#tra-tên-chủ-thể-gõ-tự-nhiên).
- Đoạn đầu bài được cắt theo câu trọn để prompt và mọi token mới vẫn nằm trong context 256. Đoạn này đặt trước prompt, cách một dòng trống như giữa hai đoạn văn trong dữ liệu train. Nó không nằm trong văn bản trả về; kết quả ghi tên bài, URL và SHA-256 của kho.
- Phạt lặp và cấm lặp 3-gram chỉ xét prompt và token mới, để mô hình được dùng lại cụm từ của đoạn nguồn.

Cách đo, điều kiện đạt và luật chọn được ghi trước khi chạy. Chỉ dùng dev của wiki-eval v1 (120 câu điền, 30 prompt) và cách sinh của ứng dụng. Ba nhánh: không đoạn nguồn, đoạn nguồn giữ nguyên, và đoạn nguồn bỏ phần trong ngoặc (cách đọc, tên phiên âm, năm sinh). Điều kiện đạt:

- D1: câu điền raw của nhánh được chọn trừ nhánh không đoạn nguồn có cận dưới 95% lớn hơn 0, cả theo câu lẫn theo khối.
- D2: tỷ lệ nêu đúng loại không giảm rõ; lạc khuôn và lặp 4-gram không tăng rõ; số câu lặp vòng không vượt nhánh không đoạn nguồn quá 1.

Luật chọn: nhánh có câu điền raw cao hơn.

| Nhánh | Câu điền raw | Greedy viết đúng đáp án | Lạc khuôn | Nêu đúng loại | Lặp vòng |
|---|---:|---:|---:|---:|---:|
| Không đoạn nguồn | 68,3% | 30,0% | 20,0% | 41,4% | 0/30 |
| Đoạn nguồn giữ nguyên (ứng dụng) | 98,3% | 62,5% | 0% | 65,5% | 1/30 |
| Đoạn nguồn bỏ ngoặc | 91,7% | 49,2% | 0% | 62,1% | 0/30 |

Chênh lệch giữa đoạn nguồn giữ nguyên và không đoạn nguồn, kèm khoảng tin cậy 95% bằng bootstrap ghép cặp (10.000 lần, seed 0):

| Chỉ số | Chênh lệch (điểm %) |
|---|---|
| Câu điền raw, theo câu | +30,0 [+21,7; +38,3] |
| Câu điền raw, theo khối | +28,8 [+17,2; +40,8] |
| Greedy viết đúng đáp án | +32,5 [+23,3; +41,7] |
| Lạc khuôn, theo prompt | −20,0 [−36,7; −6,7] |
| Nêu đúng loại | +24,1 [+3,4; +44,8] |

Không câu nào của cả ba nhánh có 4-gram lặp. D1 và D2 đều đạt, nên ứng dụng và `scripts.demo` dùng đoạn nguồn giữ nguyên khi có kho. Câu lặp vòng duy nhất là "UEFA Champions League là …", hết 48 token khi chưa xong câu.

**Đoạn nguồn mang gần hết phần đúng.** Cả 30 prompt và 120 câu điền đều tìm được đúng bài nguồn, vì prompt dev dùng đúng tên bài. Đáp án nằm nguyên văn trong đoạn nguồn ở 105/120 câu; nếu bỏ ngoặc thì còn 85/120. Vì vậy câu điền ở đây chủ yếu đo việc dùng đoạn đã cho, không đo kiến thức mô hình nhớ. Khi có đoạn nguồn, cách chấm prior-only và calibrated mất ý nghĩa, vì đoạn nguồn đã nêu tên chủ thể.

**Đọc 30 câu sinh.** Trung bình 10% số 4-gram của câu sinh có trong đoạn nguồn; 13/30 câu chép lại ít nhất một 4-gram. Câu sinh đúng hướng hơn, ví dụ "Muhammad Ali là một trong những nhà vô địch hạng nặng vĩ đại nhất mọi thời đại." (không đoạn nguồn: "một nhà lãnh đạo Hồi giáo …") hay "Novak Djokovic là tay vợt số 1 thế giới …" (không đoạn nguồn: "một câu lạc bộ bóng đá"). Các lỗi còn lại:

- Câu mơ hồ kiểu "một trong những …" có ở 18/30 câu, so với 4/30 khi không có đoạn nguồn.
- Vẫn có câu sai ngược đoạn nguồn. Ví dụ: "Ngô Đình Diệm là một trong những người sáng lập ra Đảng Cộng sản Việt Nam."; "Hà Lan là một trong những thành phố lớn nhất châu Âu."; "Đạo Cao Đài là một tôn giáo có nguồn gốc từ Trung Quốc, được hình thành vào khoảng thế kỷ thứ 7." trong khi đoạn nguồn ghi thành lập ở miền Nam Việt Nam năm 1926.
- Có số liệu bịa: dân số Bắc Kinh và New Zealand "khoảng 1.000 người", diện tích Bắc Mỹ "khoảng 1.000 km²". Với Thái Bình Dương, câu sinh bỏ trống con số: "diện tích bề mặt khoảng .".
- Có câu trộn sai thông tin, ví dụ "Tiếng Anh là ngôn ngữ chính thức của Giécmanh …".

### Xác nhận trên bộ test thứ ba

`configs/wiki-eval-v3-test` là bộ test thứ ba. Bộ này dựng như bộ test bổ sung, với chủ thể không trùng hai bộ trước: 200 câu điền (quốc tịch, nghề nghiệp, năm sinh, thành phố thuộc quốc gia, mỗi quan hệ 50 câu, 40 khối) và 120 prompt chia hai nửa theo `prompt-halves.json`. Nửa A đã được mở một lần cho giải mã đối chiếu chủ thể (tùy chọn `subject_contrast` của `evaluate/generation.py`). Phép thử đó không đạt, nên tùy chọn tắt mặc định và không có trong ứng dụng.

200 câu điền và 60 prompt của nửa B được mở một lần cho đoạn nguồn, theo bản khóa viết trước khi chạy. Phép so dùng cùng `gpt-wiki-v4`, cùng cách sinh của ứng dụng và cùng mã, giữa đoạn nguồn giữ nguyên (cách ứng dụng dùng) và không đoạn nguồn. Trước khi mở, bộ đo chỉ được kiểm một điều: bài nguồn của mọi câu và prompt có trong kho tra cứu. Điều kiện đạt giống dev, chỉ đổi ngưỡng lặp vòng theo số prompt:

- T1: câu điền raw có cận dưới 95% của chênh lệch lớn hơn 0, cả theo câu lẫn theo khối.
- T2: tỷ lệ nêu đúng loại không giảm rõ; lạc khuôn và lặp 4-gram không tăng rõ; số câu lặp vòng không vượt nhánh không đoạn nguồn quá 2 (cùng tỷ lệ 1/30 của dev).

| Nhánh | Câu điền raw | Greedy viết đúng đáp án | Lạc khuôn | Nêu đúng loại | Lặp vòng |
|---|---:|---:|---:|---:|---:|
| Không đoạn nguồn | 49,0% | 18,5% | 21,7% | 34,5% | 1/60 |
| Đoạn nguồn giữ nguyên (ứng dụng) | 100% | 72,0% | 0% | 77,6% | 1/60 |

| Chỉ số | Chênh lệch (điểm %) |
|---|---|
| Câu điền raw, theo câu | +51,0 [+44,0; +58,0] |
| Câu điền raw, theo khối | +51,0 [+44,0; +58,0] |
| Greedy viết đúng đáp án | +53,5 [+45,5; +61,5] |
| Lạc khuôn, theo prompt | −21,7 [−31,7; −11,7] |
| Nêu đúng loại | +43,1 [+31,0; +56,9] |

Không câu nào có 4-gram lặp. T1 và T2 đều đạt. Câu lặp vòng của nhánh có đoạn nguồn là "Chiến tranh Trăm Năm là …": câu sinh liệt kê các nước tham chiến rồi trôi sang "Hà Nội, Hà Tĩnh". Câu lặp vòng của nhánh không đoạn nguồn là "George Best là …".

**Đọc kết quả.**
- Cả 200 câu điền và 60 prompt đều tìm được đúng bài nguồn, và đáp án của cả 200 câu nằm nguyên văn trong đoạn nguồn. Khi bỏ chủ thể khỏi câu điền nhưng giữ đoạn nguồn (prior-only), độ đúng vẫn là 99,5%. Vì vậy câu điền ở đây đo việc nhận ra đáp án trong đoạn đã cho, không đo kiến thức của mô hình; điểm calibrated (58,0% so với 43,5%) không còn ý nghĩa.
- Chênh lệch gần bằng nhau ở 105 câu có câu nguồn nguyên văn trong train của `gpt-wiki-v4` (+50,5 [+41,0; +60,0]) và ở 95 câu không có (+51,6 [+41,1; +62,1]).
- Không có đoạn nguồn, mô hình sai ngay loại chủ thể ở nhiều câu, ví dụ "Tạ Thu Thâu là một xã thuộc huyện Gia Lâm, tỉnh Hà Nam, Việt Nam." hay "Sao Thủy là một ngôi sao khổng lồ đỏ nằm trong chòm sao Thiên Nga."
- 60 câu sinh có đoạn nguồn được đọc đối chiếu với đoạn đó (biết nhánh, chưa chấm mù): 15 câu khớp, 12 câu chung chung hoặc nêu điều đoạn nguồn không có, 33 câu có lỗi rõ. Các lỗi gồm:
  - viết ngược đoạn nguồn: "Sao Thủy là hành tinh lớn nhất trong hệ Mặt Trời", trong khi đoạn nguồn ghi nhỏ nhất;
  - năm, ngày sai: Lễ Giáng Sinh "được tổ chức vào ngày thứ bảy của tháng 12 hàng năm";
  - số bịa "khoảng 1.000" ở 8 câu;
  - so sánh nhất bịa: Sông Hương "con sông lớn nhất Việt Nam".
- Cụm "một trong những" có ở 38/60 câu, so với 6/60 khi không có đoạn nguồn.

Đoạn nguồn sửa phần lớn lỗi sai loại và lạc khuôn, và mô hình chọn được đáp án có trong đoạn. Chi tiết trong câu sinh tự do (số, năm, so sánh) vẫn sai ở khoảng một nửa số câu, vì mô hình chưa được train để bám vào đoạn đặt trước.

### Tra tên chủ thể gõ tự nhiên

Bản đầu chỉ nhận tên bài hoặc tên đồng nghĩa viết đúng dấu, nên "Messi là", "Sài Gòn là" hay "Ha Noi la" không có đoạn nguồn. Cách tra hiện tại (`ReferenceSearch.article` trong `inference/retrieval.py`):

- Có đúng một bài mang tên đã gõ (không phân biệt hoa thường, giữ dấu) thì lấy bài đó. "Curie" là bài về đơn vị đo, không phải Marie Curie.
- Nếu không, gom mọi bài mà tên đó có thể chỉ:
  - tên bài bỏ phần ngoặc cuối ("Messi" của "Messi (phim 2014)");
  - tên khác mà câu đầu bài nêu cho chủ thể, như "Sài Gòn" trong "Thành phố Hồ Chí Minh (viết tắt TP.HCM) hay Sài Gòn, là …" hay "Mỹ" trong "… hoặc ngắn gọn là Mỹ, là …";
  - tên bài hoặc tên khác bỏ dấu, khi tên gõ không có dấu nào ("Ha Noi");
  - với một hoặc hai từ viết hoa, các bài có tên viết như tên riêng và kết thúc bằng các từ đó ("Messi" của "Lionel Messi"), khi có không quá 30 bài như vậy.
- Chỉ có một ứng viên thì lấy, trừ khi đó là tên ngắn hoặc tên đã gõ là từ cuối của hơn 30 tên bài ("Huy", "King"); khi ấy bài phải được nhắc ít nhất 10 lần. Có nhiều ứng viên thì chỉ lấy bài được nhắc nhiều nhất, khi số lần nhắc gấp ít nhất 3 lần bài kế tiếp. Số lần nhắc là số đoạn trong kho chứa nguyên tên bài, đúng dấu (xét tối đa 50.000 đoạn).
- Tên dịch trong ngoặc ("tiếng Anh: King") chỉ được tính là tên khác khi tên bài viết như tên riêng, nên "Vương tước" không nhận "King". Tên chỉ gồm chữ hoa ("ALI") chỉ khớp tên gõ toàn chữ hoa. Trang định hướng không được dùng.
- Không tra chủ thể là đại từ, từ xưng hô hay cụm hai từ kết thúc bằng đại từ, chỉ định từ ("Tôi", "Anh", "Mẹ tôi", "Cô ấy", "Hôm nay"). Vì vậy "Anh là người tốt" không còn lấy bài về nước Anh. Đoạn mở đầu không dấu dùng "la" thay "là".
- Tên bài đúng được tra thẳng trong SQLite. Các cách tra khác cần bảng tên của mọi bài, dựng một lần ở lần tra đầu, mất khoảng 6–10 giây trên CPU và chiếm khoảng 300 MB bộ nhớ. Ứng dụng dựng bảng này ngầm ngay khi mở.

Phép đo dùng `scripts/analysis/name_lookup_check.py`. Mỗi chủ thể của wiki-eval được gõ ba cách: đúng tên bài ("Hà Nội là"), bỏ dấu ("Ha Noi la"), và chỉ từ cuối của tên người ("Messi là"). Đáp án là bài nguồn của chủ thể.

- Bộ dev lấy chủ thể phần dev của wiki-eval v1. Quy tắc trên được chỉnh trên bộ này.
- Bộ giữ riêng lấy chủ thể phần test của wiki-eval v1, v2-test và v3-test, chạy sau khi đã chốt quy tắc.
- Bộ âm có 36 prompt ngoài phạm vi của `configs/prompt_check_prompts.json` và 34 câu đời thường có chủ thể là đại từ. Kết quả đúng là không tìm bài nào.

Mỗi ô ghi số tên tìm đúng bài / ra bài khác / không tìm được bài:

| Bộ | Cách gõ | Số tên | Cách tra cũ | Cách tra mới |
|---|---|---:|---:|---:|
| Dev | Đúng tên bài | 150 | 150 / 0 / 0 | 150 / 0 / 0 |
| Dev | Bỏ dấu | 150 | 58 / 0 / 92 | 149 / 0 / 1 |
| Dev | Từ cuối tên người | 69 | 0 / 5 / 64 | 38 / 7 / 24 |
| Giữ riêng | Đúng tên bài | 798 | 797 / 0 / 1 | 797 / 0 / 1 |
| Giữ riêng | Bỏ dấu | 798 | 327 / 2 / 469 | 787 / 5 / 6 |
| Giữ riêng | Từ cuối tên người | 417 | 0 / 32 / 385 | 75 / 43 / 299 |
| Âm | | 70 | tìm nhầm 3 | tìm nhầm 0 |

**Đọc kết quả.**
- Lần chạy đầu trên bộ giữ riêng làm mất bài "Làng Vũ Đại ngày ấy": quy tắc đại từ khi đó chặn mọi chủ thể kết thúc bằng "ấy". Quy tắc được thu hẹp về chủ thể hai từ ("Cô ấy", "Mẹ tôi"). Chạy lại, chỉ kết quả của câu này thay đổi. Bảng trên là lần chạy sau.
- Cách gõ "từ cuối tên người" khó theo cách dựng, vì nhiều từ cuối là tên phổ biến hoặc là tên bài khác. Trong 43 câu ra bài khác ở bộ giữ riêng, 22 câu ra bài mang đúng tên đã gõ, như "Dior" (công ty), "Curie" (đơn vị đo), "Đức" (nước Đức); cách tra cũ cũng cho đúng các bài này. Các câu còn lại gồm:
  - tên ngắn chỉ người nổi tiếng hơn: "Bohr" ra Niels Bohr, "Simon" ra Paul Simon;
  - tên khác lấy nhầm từ câu đầu bài: "Hepburn" ra nhóm nhạc Twice, "Đông" ra Mùa đông;
  - tên một từ vốn không dấu bị hiểu là gõ thiếu dấu: "Dung" ra "Dụng", "Lan" ra "Lán".
- Bỏ dấu: 6 tên không tìm được vì nhiều bài trùng chữ khi bỏ dấu mà không bài nào nổi trội ("Hy Lap", "Hau Tan"); 5 tên ra bài khác ("Thu Hien" ra "Thủ hiến", "Lao" ra "Lao").
- Bộ âm: cách tra cũ lấy bài nước Anh cho "Anh là người tốt", bài "Họ" cho "Họ là những người" và một bộ phim cho "Tôi là sinh viên năm hai". Cách tra mới không tìm bài nào cho cả 70 câu.
- Mọi câu điền và prompt có đoạn nguồn ở dev và bộ test thứ ba vẫn ra đúng bài như trước, nên các bảng kết quả ở trên không đổi.

**Sửa ba loại lỗi tra tên.** Sau khi đọc các câu ra bài khác ở trên, ba quy tắc được thêm vào `inference/retrieval.py` và `inference/grounding.py`:
- Tên gõ chỉ được so với tên bài bỏ dấu khi cả prompt không có dấu nào. "Dung là một ca sĩ" không còn ra bài "Dụng". Đổi lại, prompt gõ lẫn như "Ha Noi là" không còn tìm được bài.
- Trong ngoặc ở câu đầu bài, từ đứng ngay trước dấu hai chấm là nhãn của tên theo sau, không phải tên khác của chủ thể. Vì vậy "(tiếng Nhật: トゥワイス, Hepburn: Tuwaisu)" không còn cho tên "Hepburn".
- Bỏ tên khác của câu đầu bài khi chủ thể của câu là một từ mở câu thông dụng, không chung từ nào với tên bài. Ví dụ "Nguyên là một quan nhỏ …" trong bài Khương Duy (đoạn đầu bài bắt đầu giữa chừng) hay "Đây là danh sách …".
  - Quy tắc chỉ xét chủ thể một từ. Bản rộng hơn được thử trên bảng tên rồi bỏ, vì làm mất tên thật như "Luftwaffe".
  - Bản cuối bỏ 1.421 tên khác, hầu hết là nhãn hoặc từ mở câu.

Trên bộ tên ở bảng trên, chỉ ô "Giữ riêng, từ cuối tên người" đổi, từ 75 / 43 / 299 thành 75 / 39 / 303:
- Sáu tên không còn ra bài khác: "Nguyên", "Hepburn", "Dung", "Lan", "Phong", "Huynh".
- Hai tên trước không tìm được bài, nay ra bài khác: "Hi" ra Khang Hi, "Trác" ra Đổng Trác. Bỏ tên khác lấy nhầm làm bớt ứng viên cạnh tranh, nên một bài trở nên nổi trội.

Bộ giữ riêng đã được dùng để chọn các sửa này, nên kết quả trên nó không còn là phép đo độc lập.

Phép đo độc lập dùng bộ tên mới `outputs/name-lookup/confirm-sets.json`:
- Chủ thể lấy từ bộ test thứ tư `configs/wiki-eval-v4-test`, không trùng chủ thể của các bộ trên. Mỗi chủ thể được gõ ba cách như trên.
- Thêm 45 câu âm viết riêng cho bộ này.
- Bộ tên và điều kiện giữ quy tắc được khóa trước khi chạy. Điều kiện là: ở mọi cách gõ, số tìm đúng không giảm và số ra bài khác không tăng.
- Bộ chạy một lần với cách tra trước khi sửa (commit `2469a2f`) và một lần với cách tra sau khi sửa.

| Cách gõ | Số tên | Trước khi sửa | Sau khi sửa |
|---|---:|---:|---:|
| Đúng tên bài | 426 | 426 / 0 / 0 | 426 / 0 / 0 |
| Bỏ dấu | 426 | 415 / 5 / 6 | 415 / 5 / 6 |
| Từ cuối tên người | 188 | 0 / 31 / 157 | 0 / 30 / 158 |
| Âm | 45 | tìm nhầm 3 | tìm nhầm 3 |

Các sửa không làm tăng lỗi nào trên bộ mới, nhưng tác dụng ở đây rất nhỏ:
- "Hạ" (ra bài Mùa hè) và "Trang" (ra bài Trắng) nay không tìm bài.
- "Chinh" trước không tìm được bài, nay ra Trường Chinh.
- Không tên ngắn nào tìm đúng bài, ở cả hai cách tra. Chủ thể của bộ này ít được nhắc hơn các bộ trước: chỉ cần hai bài nhắc tới.
- Cả hai cách tra tìm nhầm cùng ba câu âm: "Lý do là" và "Ly do la" ra bài "Lý Do", "Nguoi ay la" ra bài "Người ấy là ai".

Bản khóa ghi số câu âm tìm nhầm phải bằng 0, dựa trên số đo ở bộ cũ. Trên bộ mới, cách tra trước khi sửa đã tìm nhầm đúng ba câu này, và các sửa không đổi câu nào. Vì vậy điều kiện được đọc là không nhiều hơn trước, và quy tắc được giữ.

**Giới hạn.**
- Phép đo chất lượng câu sinh ở dev và bộ test thứ ba gõ đúng tên bài. Việc tra tên gõ tự nhiên chỉ được đo ở mức tìm đúng bài.
- Mô hình chưa được train để dùng đoạn văn đặt trước. Nó chỉ chép một phần và vẫn có thể viết ngược đoạn nguồn.
- Tên gõ có thể ra bài khác:
  - tên ngắn trùng tên bài khác ("Dior");
  - tên chỉ một người nổi tiếng hơn: "Hi" ra Khang Hi, "Chinh" ra Trường Chinh, "London" ra nhà văn Jack London (bài Luân Đôn không ghi tên "London" ở câu đầu);
  - cụm từ đời thường trùng tên bài: "Lý do là" ra bài "Lý Do".

  Thanh trạng thái ghi tên bài đã dùng để người đọc nhận ra.
- Tên ngắn của chủ thể ít được nhắc thường không tìm được bài: 0/188 trên bộ tên mới.
- Prompt gõ lẫn có dấu và không dấu ("Ha Noi là") không được tra theo tên bỏ dấu.
- Tên gọi khác không có ở câu đầu bài ("Bác Hồ") và chủ thể không có bài trong kho ("Trung Quốc", vì kho không có bài Cộng hòa Nhân dân Trung Hoa) không có đoạn nguồn; khi đó mô hình viết như trước.
- Kho tra cứu không chứa 947 bài holdout v3 và chỉ giữ phần giới thiệu, nên một số chủ thể có bài trên Wikipedia vẫn không có đoạn nguồn.
- Phần đúng hơn đến từ văn bản Wikipedia, không phải kiến thức trong trọng số. Ứng dụng ghi tên bài đã dùng để người đọc đối chiếu.
- Không có kho (bản hiện hành `wiki-reference-v8` khoảng 1,4 GB) thì ứng dụng viết như trước.

### Ràng buộc chi tiết theo đoạn nguồn khi sinh

Có đoạn nguồn, câu sinh vẫn hay nêu chi tiết mà đoạn không có. Phần này thử chặn các chi tiết đó ngay lúc sinh, với mô hình và đoạn nguồn giữ nguyên. Các tùy chọn nằm trong `GenerationConfig` của `evaluate/generation.py`:

- `passage_numbers`: mỗi số trong câu sinh phải có trong đoạn nguồn hoặc prompt. Số được so theo chữ số, bỏ dấu phân cách.
- `passage_number_words`: thêm điều kiện số phải đi sau đúng từ đứng trước nó trong đoạn ("năm 1756", không phải "thế kỷ 1756").
- `passage_claims`: tránh "<từ> nhất", "đầu tiên" và khung "một trong" khi đoạn nguồn không có cụm đó. "Nhất" thuộc một từ khác thì không bị tránh ("thống nhất", "hợp nhất"). Bản ở vòng 2 (commit `66f4782`) chỉ tránh "những" / "các" sau "một trong"; bản hiện tại (vòng 3) tránh cả khung.
- `passage_contrast`: giải mã đối chiếu đoạn nguồn. Điểm của mỗi token là (1 + a) log p(token | đoạn, prompt) − a log p(token | prompt), chỉ xét token có xác suất ít nhất 0,1 lần token tốt nhất.

Chỉ số chính là tỷ lệ câu có chi tiết không có trong đoạn nguồn (`passage_details` trong `evaluate/wiki_eval.py`). Một câu bị tính khi có ít nhất một trong ba thứ mà đoạn nguồn không có:
- một số (số trong prompt cũng được tính là có);
- một so sánh nhất, gồm cả "duy nhất", hoặc "đầu tiên"; "nhất" thuộc từ khác ("thống nhất", "nhất định") không tính;
- cụm "một trong những" hoặc "một trong các".

Báo cáo còn đếm hai lỗi khác: số của đoạn nguồn đặt sau một từ khác với trong đoạn, và chỗ số bỏ trống ("diện tích khoảng .").

Dev gồm 240 prompt: dev của wiki-eval v1 và ba bộ test đã dùng hết (test v1, v2-test, v3-test). Mọi prompt gõ đúng tên bài, và mọi nhánh dùng cách sinh của ứng dụng. Luật chọn được ghi trước mỗi vòng:

- Điều kiện phụ, so với cách sinh hiện tại (base):
  - tỷ lệ nêu đúng loại không giảm quá 2 điểm;
  - lạc khuôn không tăng quá 2 điểm;
  - số câu có ký tự rác hoặc U+FFFD không nhiều hơn;
  - tỷ lệ 4-gram lặp không tăng quá 0,01;
  - từ vòng 2: số câu có số đặt sai chỗ và số câu có chỗ số bỏ trống không nhiều hơn.
- Biến thể thắng phải giảm tỷ lệ câu có chi tiết không có trong đoạn ít nhất 3 điểm.
- Mọi câu khác base được đọc. Một loại lỗi mới làm câu tệ hơn thì dừng.
- Từ vòng 2, cụm thay thế ("một trong ba", "một trong số", "thứ hai", "hàng đầu" không có trong đoạn) bị coi là phổ biến khi số câu có chúng tăng quá một phần ba mức giảm của chỉ số chính.
- Chỉ biến thể qua mọi bước mới được chấm một lần trên nửa A (113 prompt) của bộ test thứ tư `configs/wiki-eval-v4-test`.
- Bản khóa vòng 3 ghi trước rằng nếu vòng này không đạt thì dừng thử cách sinh.

| Vòng | Biến thể | Câu có chi tiết không có trong đoạn | Số / so sánh nhất / "một trong những" | Nêu đúng loại | Chỗ số bỏ trống |
|---|---|---:|---:|---:|---:|
| | base (ứng dụng) | 191/240 (79,6%) | 66 / 126 / 137 | 165/232 (71,1%) | 2 |
| 1 | `passage_numbers` (N) | 177 (73,8%) | 0 / 132 / 137 | 165/232 (71,1%) | chưa đo |
| 1 | `passage_contrast` 0,5 | 128 (53,3%) | 35 / 111 / 52 | 137/232 (59,1%) | chưa đo |
| 1 | `passage_contrast` 1,0 | 119 (49,6%) | 25 / 102 / 22 | 112/232 (48,3%) | chưa đo |
| 1 | N + đối chiếu 0,5 | 120 (50,0%) | 0 / 111 / 52 | 136/232 (58,6%) | chưa đo |
| 1 | N + đối chiếu 1,0 | 109 (45,4%) | 0 / 102 / 22 | 112/232 (48,3%) | chưa đo |
| 2 | `passage_claims` bản vòng 2 (K) | 67 (27,9%) | 67 / 0 / 0 | 168/232 (72,4%) | 3 |
| 2 | `passage_number_words` (W) | 176 (73,3%) | 0 / 129 / 137 | 165/232 (71,1%) | 27 |
| 2 | K + W | 0 (0%) | 0 / 0 / 0 | 168/232 (72,4%) | 19 |
| 3 | `passage_claims` hiện tại, chặn cả khung "một trong" (K2) | 61 (25,4%) | 61 / 0 / 0 | 150/232 (64,7%) | 3 |

Không biến thể nào qua hết các bước, nên nửa A của bộ test thứ tư không được mở cho phần này.

**Vòng 1.**
- Giải mã đối chiếu giảm tỷ lệ nêu đúng loại 12–23 điểm, và có câu lặp như "trung tâm kinh tế, văn hóa, văn hoá, văn".
- N qua điều kiện phụ và giảm 5,8 điểm. Đọc câu sinh thấy N đặt số của đoạn nguồn vào sai chỗ, ví dụ "nhà soạn nhạc nổi tiếng nhất của thế kỷ 1756", "tay vợt số 1990 thế giới", "dân số ước tính khoảng 1946". N cũng bỏ trống chỗ số, ví dụ "với diện tích khoảng .".
- Hai lỗi này được thêm vào điều kiện phụ từ vòng 2.

**Vòng 2.**
- Cả ba biến thể có nhiều chỗ số bỏ trống hơn base, nên không qua điều kiện phụ.
- K còn thay "một trong những" bằng cụm khác cùng nghĩa ở 145/240 câu, so với 3 câu của base. Ví dụ: "Đà Lạt là một trong số ít các thành phố lớn của Việt Nam …", "Bắc Kinh là một trong ba thành phố lớn của Trung Quốc …".

**Vòng 3.**
- K2 tránh cả khung "một trong", nên cụm thay thế chỉ tăng từ 3 lên 21 câu.
- K2 không qua điều kiện phụ: tỷ lệ nêu đúng loại giảm 6,5 điểm, và có 3 câu bỏ trống chỗ số so với 2 của base. Trong 173 câu khác base, 17 câu mất loại đúng và 2 câu có thêm.
- Không có khung "một trong những …", mô hình viết một quan hệ cụ thể thay vào. Một số câu chấp nhận được: "Nha Trang là một trung tâm kinh tế, văn hóa và du lịch của tỉnh Khánh Hòa." Nhiều câu sai rõ hơn base:
  - "Vương quốc Westphalia là một phần của Vương quốc Phổ";
  - "Sông Ba là một phụ lưu cấp 1 của sông Đà";
  - "Andrea Palladio là một thành phố quan trọng của Ý".
- Tránh "đầu tiên" sinh ra năm bịa: "danh hiệu Grand Slam đầu năm 2007".

**Kết luận.** Chặn lúc sinh chỉ bỏ được dạng bề mặt của chi tiết bịa. Mô hình thiếu thông tin nên viết một chi tiết không có căn cứ khác vào chỗ đó: số của đoạn đặt sai chỗ, chỗ trống, xếp hạng khác, hoặc quan hệ sai cụ thể hơn. Các tùy chọn giữ trong `GenerationConfig`, mặc định tắt, không dùng trong ứng dụng. Tại thời điểm đó, nửa A và nửa B của bộ test thứ tư cùng 200 câu điền vẫn đóng.

**Giới hạn.**
- Chỉ số chỉ bắt số, so sánh nhất, "đầu tiên" và "một trong những". Câu sai viết bằng từ khác không bị tính.
- Mọi câu được đọc khi biết câu thuộc biến thể nào; chưa chấm mù.
- Dev dùng lại các bộ test đã mở, nên kết quả trên dev không phải phép đo độc lập.
- Luật ghi trước khi chạy liệt kê "duy nhất" trong các từ không tính, nhưng mã chấm có tính. Nếu bỏ "duy nhất", base còn 188 câu và mỗi biến thể giảm 0–27 câu. Không biến thể nào đổi kết quả qua hay không qua, vì các biến thể đều dừng ở điều kiện phụ hoặc ở bước đọc.

## Dữ liệu lõi diễn đạt lại khi train tiếp

Phần này thử làm mô hình tự nhớ sự thật tốt hơn, không đọc đoạn nguồn lúc sinh. Cách làm là thêm vào dữ liệu train nhiều cách viết khác nhau của cùng một sự thật về các chủ thể phổ biến. Kết quả trong mục này không đổi mô hình mặc định lúc đó (`gpt-wiki-v4`).

**Dữ liệu.** `data/core_knowledge.py` dựng ba nhánh từ `v4-wiki-r3`.

Trước mọi bước khác, công cụ bỏ khỏi văn bản train mọi đoạn chứa câu nguồn của wiki-eval v1 (dev và test), v2-test, v3-test và v4-test. Có 1.374 câu nguồn, 310 đoạn bị bỏ. Phần lõi chỉ dựng từ văn bản đã làm sạch.

Phần lõi gồm 30.000 bài train phổ biến nhất có đoạn mở đầu. Mỗi đoạn lõi bắt đầu bằng nhãn `Mục từ:`. Nhãn này không xuất hiện trong r3, và nhánh R lẫn nhánh A đều có nó, nên phép so A − R đo tác dụng của cách viết lại và câu nhắc, không phải của nhãn.

- **G:** chỉ văn bản chung, 147,6 triệu target.
- **R:** văn bản chung cộng đoạn mở đầu nguyên văn của các chủ thể lõi, tối đa 4 câu và 700 ký tự, lặp 40 vòng. Phần lõi xấp xỉ bằng phần chung.
- **A:** cùng lượng target như R. Mỗi vòng, mỗi chủ thể có:
  - đoạn mở đầu gốc;
  - câu định nghĩa rút gọn, ví dụ "Thuận Yên là một xã thuộc thành phố Hà Tiên.";
  - các câu dựng lại từ phần trong ngoặc: tên gọi khác, năm sinh, năm mất;
  - đoạn mở đầu với "Ông"/"Bà"/"Nó" thay bằng tên đầy đủ;
  - đoạn mở đầu với các câu đổi thứ tự sau mỗi vòng;
  - tối đa 4 câu nhắc tới chủ thể trong các bài train khác.

  Nhánh A có 11 vòng. Mỗi chủ thể có từ 10 đến 99 đoạn, trung vị 75.

Kiểm bằng `scripts/analysis/wiki_eval_exposure.py` trên nhánh A và R: số câu nguồn của bốn bộ đánh giá còn trong train bằng 0. Thống kê dựng dữ liệu nằm trong `outputs/core-knowledge-pilot/build-summary.json`; bảng chọn của luật nằm trong `selection.json` cùng thư mục.

**Train.** Mỗi nhánh tiếp tục từ weights của `gpt-wiki-v4` với optimizer mới. Mỗi nhánh train hai seed (3101, 3102).

| Tham số | Giá trị |
|---|---|
| Kiến trúc | giữ nguyên |
| Dropout | 0 |
| Batch | 128 × 256 |
| Optimizer | AdamW, LR 3e-4, warmup 300 bước, cosine về 0, weight decay 0,01 |
| Số bước | 15.000 (491,5 triệu vị trí token) |

**Luật đạt, ghi trước khi train.** Dev gộp 708 câu điền và 240 prompt của v1 (dev và test), v2-test và v3-test, đều là bộ đã dùng hết, không có đoạn nguồn. A đạt khi đủ cả năm điều kiện:

1. Với X là R và G, ở cả hai seed: raw A − X có cận dưới khoảng 95% lớn hơn 0, cả theo câu lẫn theo khối.
2. Tỷ lệ nêu đúng loại của A không giảm quá 2 điểm so với R và G (trung bình hai seed).
3. Lạc khuôn của A không tăng quá 2 điểm so với R và G (trung bình hai seed).
4. NLL val r3 của A không cao hơn G quá 0,03 (trung bình hai seed).
5. Đọc 60 câu greedy của v1 không thấy loại lỗi mới làm câu tệ hơn.

Bộ test thứ tư không dùng ở bước này.

| Mô hình | raw | raw nhóm lõi | raw nhóm còn lại | greedy top-1 | Nêu đúng loại | Lạc khuôn | NLL val r3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gpt-wiki-v4` | 55,6% | 58,2% | 53,4% | 22,3% | 32,2% | 20,7% | 2,8422 |
| G | 54,7 / 53,2% | 58,2 / 56,7% | 51,5 / 50,1% | 20,9 / 20,9% | 30,9 / 29,5% | 17,6 / 18,5% | 2,7890 / 2,7893 |
| R | 52,8 / 54,0% | 57,0 / 56,7% | 49,1 / 51,5% | 18,8 / 21,0% | 26,6 / 24,7% | 18,3 / 18,1% | 2,9839 / 2,9830 |
| A | 55,6 / 56,6% | 61,1 / 60,8% | 50,7 / 52,8% | 19,8 / 19,9% | 28,4 / 30,3% | 18,9 / 16,8% | 2,9014 / 2,9014 |

Cách đọc bảng:
- Số của G, R, A ghi theo thứ tự seed 3101 / 3102.
- "Nhóm lõi" gồm 337 câu điền có bài nguồn thuộc 30.000 chủ thể lõi. Câu nguồn của chúng đã bị bỏ khỏi train. "Còn lại" gồm 371 câu.

Các phép so A với R và G (điểm phần trăm, khoảng 95%):

| Phép so | raw theo câu 3101 | raw theo câu 3102 | raw theo khối 3101 | raw theo khối 3102 |
|---|---|---|---|---|
| A − R | +2,8 [−0,1; +5,6] | +2,7 [−0,3; +5,6] | +3,1 [+0,2; +6,1] | +3,0 [+0,3; +5,8] |
| A − G | +1,0 [−2,3; +4,1] | +3,4 [+0,4; +6,4] | +1,0 [−1,9; +3,9] | +3,4 [+0,7; +6,2] |

**A không đạt.**
- Raw theo câu so với R có cận dưới âm ở cả hai seed. So với G, seed 3101 có cận dưới âm cả theo câu lẫn theo khối.
- NLL val cao hơn G 0,112, vượt ngưỡng 0,03.
- Nêu đúng loại và lạc khuôn qua điều kiện.
- Riêng nhóm lõi, A − G là +3,0 [−1,5; +7,4] và +4,2 [+0,0; +8,3]. Ở nhóm còn lại, A thấp hơn `gpt-wiki-v4`.

**So R với G.** Lặp nguyên văn đoạn mở đầu (R) không tăng raw: −1,8 và +0,7 điểm so với G. R giảm tỷ lệ nêu đúng loại 4,3 và 4,7 điểm, cả hai đều rõ. NLL val của R tăng 0,195.

**So G với `gpt-wiki-v4`.** Train thêm 15.000 bước trên văn bản chung (G) giảm NLL val 0,053 và giảm lạc khuôn 3,1 và 2,2 điểm, nhưng không tăng raw.

**Đọc câu sinh.** Đọc 60 câu greedy v1 của `gpt-wiki-v4`, G-s3101, R-s3101 và A-s3101. Câu được đọc khi biết câu thuộc nhánh nào; chưa chấm mù. Câu sinh nằm trong `outputs/core-knowledge-pilot/read60.md`.
- Số câu có một cụm lặp từ ba lần trở lên: `gpt-wiki-v4` 4, G 6, R 2, A 1.
- R có loại lỗi mới do học thuộc: ba người thật được mô tả là "một trong những nhân vật hư cấu trong tiểu thuyết Thủy hử của Thi Nại Am". Câu của R dài hơn và hay thêm chi tiết bịa.
- A viết đúng dạng định nghĩa nhất và sửa nhiều câu sai của `gpt-wiki-v4`:
  - "Nhà Nguyễn là một triều đại quân chủ trong lịch sử Việt Nam";
  - "Adolf Hitler là một nhà chính trị người Đức …";
  - "New Guinea là một quốc đảo … châu Đại Dương".
- A vẫn sai vị trí ("Hà Lan … Đông Âu", "New Zealand … Đông Nam Á") và vẫn sai nghề theo khuôn ("Novak Djokovic là một cầu thủ bóng đá chuyên nghiệp người Đức").
- Bộ chấm nêu đúng loại tính sai một số câu đúng. Ví dụ, "nhà chính trị" của Hitler không khớp từ khóa của loại.

**Đo thêm sau khi có kết quả (ngoài luật, không đổi kết luận).** Phép đo này đặt ra sau khi đã có kết quả của luật, nên chỉ để giải thích. Kết quả nằm trong `outputs/core-knowledge-pilot/probe.json`.

Cách đo:
- Hai nhóm chủ thể, mỗi nhóm 400, đã bỏ mọi bài nguồn của bốn bộ đánh giá:
  - nhóm lõi: chọn trong 30.000 chủ thể lõi;
  - nhóm đối chứng: chủ thể xếp hạng 30.001–40.000, không có trong phần lõi.
- Prompt là "<tên> là". Đáp án là phần định nghĩa rút từ câu đầu bài.
- Đo NLL trung bình mỗi token của đáp án, và kiểm câu greedy có bắt đầu bằng đúng ba từ đầu của đáp án không.

| Mô hình | NLL nhóm lõi | Khớp 3 từ đầu (lõi) | Khớp cả đáp án (lõi, /400) | NLL nhóm đối chứng |
|---|---:|---:|---:|---:|
| `gpt-wiki-v4` | 2,340 | 9,3% | 0 | 2,333 |
| G | 2,261 / 2,262 | 9,8 / 9,8% | 3 / 1 | 2,255 / 2,252 |
| R | 1,578 / 1,605 | 17,8 / 16,3% | 6 / 6 | 2,510 / 2,506 |
| A | 1,301 / 1,304 | 18,8 / 19,0% | 12 / 14 | 2,284 / 2,273 |

Kết quả:
- Ở nhóm lõi, A − G về NLL là −0,96 ở cả hai seed, khoảng [−1,01; −0,91]. Tỷ lệ khớp 3 từ đầu tăng +9,0 và +9,2 điểm.
- A − R về NLL là −0,28 và −0,30, đều rõ.
- Ở nhóm đối chứng, A không khác G rõ: +0,028 [−0,005; +0,062] và +0,021 [−0,013; +0,054]. A vẫn thấp hơn `gpt-wiki-v4` 0,05–0,06. R tăng NLL đối chứng 0,18 so với `gpt-wiki-v4`.
- Tiêu chí khớp 3 từ đầu dễ dãi: "Thuận Yên là một xã thuộc huyện Yên Bình, tỉnh Yên Bái" vẫn được tính, dù xã thật thuộc Hà Tiên.

**Kết luận.** Viết lại sự thật theo nhiều cách giúp mô hình gán xác suất cao hơn cho định nghĩa của chính các chủ thể đã thấy, rõ hơn so với lặp nguyên văn. Cách này cũng ít làm hỏng các chủ thể khác hơn. Nhưng sau 11 vòng dữ liệu lõi, mô hình 27,7 triệu tham số mới viết đúng nguyên định nghĩa cho 12–14 trong 400 chủ thể (khoảng 3%). Các sự thật của bộ dev, có câu nguồn đã bị bỏ khỏi train, không tăng rõ. Dữ liệu lõi tốn 0,11 NLL val trên văn bản chung. Vì A không đạt, không chạy train từ đầu với dữ liệu này, và tại thời điểm đó bộ test thứ tư vẫn đóng.

**Giới hạn.**
- Dev dùng lại các bộ test đã mở, nên không phải phép đo độc lập.
- Dev chỉ đo sự thật có câu nguồn đã bị bỏ khỏi train. Nó không đo việc nhớ sự thật có trong dữ liệu train.
- Phép đo nhóm lõi và đối chứng đặt ra sau khi có kết quả, nên không dùng để chọn mô hình.
- Câu sinh được đọc khi biết nhánh; chưa chấm mù.
- Câu định nghĩa rút gọn đôi khi mất ý, ví dụ "Vận tải là sự di chuyển hay chuyển động của người.". Các chủ thể đứng đầu là khái niệm chung ("Thành phố", "Thế giới"), nên câu nhắc của chúng gần như ngẫu nhiên.

### Tập trung vào 3.000 chủ thể

Ở lượt trên, mỗi câu định nghĩa được thấy khoảng 50 lần, và mô hình chỉ viết đúng định nghĩa cho khoảng 3% chủ thể. Lượt này thử giả thuyết rằng số lần thấy là giới hạn chính.

**Thay đổi so với lượt trên:**
- Phần lõi chỉ gồm 3.000 chủ thể phổ biến nhất.
- Phần lõi chiếm 25% target thay vì 50%.
- Cách dựng, cách khử nhiễm và công thức train giữ nguyên: `--core 3000 --share 0.25`.

**Dữ liệu dựng ra:**
- Nhánh A có 39 vòng. Mỗi chủ thể có 190–350 đoạn, trung vị 268, so với 75 ở lượt trên.
- Tính cả số epoch trong 15.000 bước, mỗi câu định nghĩa được thấy nhiều hơn khoảng 5 lần.
- Văn bản chung trùng byte với nhánh G của lượt trên, nên G-s3101 và G-s3102 được dùng lại làm đối chứng.
- Số câu nguồn của bốn bộ đánh giá còn trong train bằng 0.

**Bộ đo nhớ, ghi trước khi train.** Bộ đo này đo việc nhớ lại sự thật có trong dữ liệu train của các chủ thể phổ biến, không đo khả năng suy ra sự thật chưa thấy.
- Nhóm lõi: 500 trong 3.000 chủ thể lõi.
- Nhóm đối chứng: 500 chủ thể xếp hạng 3.001–30.000.
- Cách chọn: theo SHA-256 của id; bỏ mọi bài nguồn của các bộ đánh giá; chỉ lấy chủ thể có câu định nghĩa rút từ câu đầu bài.
- Prompt là "<tên> là". Giải mã greedy, tối đa 24 token, dừng ở cuối câu.
- Ba chỉ số:
  - "nửa đầu": k từ đầu của câu sinh trùng với đáp án, k = min(độ dài, max(4, ⌈độ dài/2⌉));
  - "đủ": câu sinh có đủ mọi từ của đáp án;
  - NLL trung bình mỗi token của đáp án.

**Luật đạt.** A3k phải thỏa cả tám điều kiện. Các điều kiện so A3k với G, và nhiều điều kiện tính trung bình hai seed:
1. Ở nhóm lõi, "nửa đầu" tăng ít nhất 10 điểm, với cận dưới khoảng 95% lớn hơn 0, ở cả hai seed.
2. Ở nhóm đối chứng, "nửa đầu" không giảm quá 2 điểm.
3. Ở nhóm đối chứng, NLL không tăng quá 0,05.
4. Raw câu điền trên dev cũ không giảm quá 2 điểm.
5. Tỷ lệ nêu đúng loại trên dev cũ không giảm quá 2 điểm.
6. Lạc khuôn trên dev cũ không tăng quá 2 điểm.
7. NLL val không cao hơn quá 0,03.
8. Đọc câu sinh không thấy loại lỗi mới làm câu tệ hơn, ví dụ một mô tả học thuộc bị gán cho chủ thể không liên quan.

Bộ đo nhớ, theo thứ tự seed 3101 / 3102:

| Mô hình | Lõi: nửa đầu | Lõi: đủ | Lõi: NLL | Đối chứng: nửa đầu | Đối chứng: NLL |
|---|---:|---:|---:|---:|---:|
| `gpt-wiki-v4` | 0,8% | 0% | 2,412 | 1,2% | 2,344 |
| G | 1,4 / 1,2% | 0,4 / 0,2% | 2,317 / 2,325 | 1,8 / 1,6% | 2,268 / 2,268 |
| A (lượt trên, 30.000 chủ thể) | 3,6 / 3,4% | 1,4 / 1,4% | 1,312 / 1,307 | 5,0 / 5,8% | 1,300 / 1,302 |
| A3k | 10,6 / 10,0% | 6,2 / 4,8% | 0,955 / 0,969 | 2,2 / 2,0% | 2,309 / 2,308 |

Nhóm đối chứng của bộ này thuộc phần lõi của lượt trên. Vì vậy ở nhóm đối chứng, A của lượt trên không phải là đối chứng.

Dev cũ, theo thứ tự seed 3101 / 3102:

| Mô hình | raw | Nêu đúng loại | Lạc khuôn | NLL val r3 |
|---|---:|---:|---:|---:|
| `gpt-wiki-v4` | 55,6% | 32,2% | 20,7% | 2,8422 |
| G | 54,7 / 53,2% | 30,9 / 29,5% | 17,6 / 18,5% | 2,7890 / 2,7893 |
| A3k | 55,8 / 54,8% | 30,6 / 32,0% | 17,8 / 17,8% | 2,8466 / 2,8459 |

**A3k không đạt ba điều kiện:**
- Điều kiện 1: ở nhóm lõi, "nửa đầu" của A3k hơn G +9,2 [+6,6; +12,0] và +8,8 [+6,4; +11,4] điểm, dưới ngưỡng 10.
- Điều kiện 7: NLL val cao hơn G 0,057.
- Điều kiện 8: đọc câu sinh thấy loại lỗi mà luật đã nêu trước. Các mô tả học thuộc bị gán sang chủ thể khác:
  - "Adolf Hitler là một nhà vật lý người Đức, đã đoạt giải Nobel Vật lý năm 1948 cho công trình nghiên cứu về sự chuyển động của các hạt trong không gian". Mệnh đề sau giống câu sinh cho Albert Einstein.
  - Hà Nội, Vũng Tàu và Nha Trang đều thành "một tỉnh ven biển nằm ở … miền Trung của Việt Nam".
  - "Đạo Cao Đài là một tỉnh thuộc vùng Đông Nam Bộ".

A3k đạt năm điều kiện còn lại:
- Ở nhóm đối chứng, "nửa đầu" tăng 0,4 điểm và NLL tăng 0,04.
- Trên dev cũ: raw +1,1 và +1,6 điểm; nêu đúng loại −0,3 và +2,6 điểm; lạc khuôn +0,1 và −0,7 điểm.

**So với `gpt-wiki-v4` (không thuộc luật).**
- NLL val gần như bằng (+0,004).
- Lạc khuôn giảm 2,9 điểm ở cả hai seed, khoảng [−5,1; −0,8].
- Ở nhóm lõi, "nửa đầu" tăng 9,8 và 9,2 điểm.
- Phần lớn câu khớp ở nhóm lõi là định nghĩa thật, ví dụ:
  - "Minsk là thủ đô và thành phố lớn nhất của Belarus.";
  - "Alabama là một tiểu bang nằm ở miền Nam Hoa Kỳ.".
- Trong 53 / 50 câu khớp nửa đầu ở nhóm lõi, chỉ 7 / 9 câu thuộc chủ thể là ngày trong năm.

**Kết luận.**
- Tăng số lần thấy khoảng 5 lần chỉ làm tỷ lệ nhớ đúng nửa đầu định nghĩa tăng khoảng 3 lần, từ 3,6% lên 10,6%.
- Tính tổng số chủ thể được nhớ đúng nửa đầu, lượt trên nhiều hơn: khoảng 5% của 27.000 chủ thể, so với khoảng 10% của 3.000.
- Lặp nhiều làm mô hình học thuộc mô tả bề mặt rồi gán sang chủ thể khác.
- Với 27,7 triệu tham số và cách train tiếp này, dữ liệu lõi không biến được thành kiến thức đúng và ổn định. Mô hình mặc định lúc đó (`gpt-wiki-v4`) không đổi.

**Giới hạn.**
- "Nửa đầu" và "đủ" chỉ tính đúng cách diễn đạt của đáp án. Câu đúng nhưng diễn đạt khác bị tính là sai. Câu có nửa đầu đúng nhưng phần sau sai vẫn được tính là khớp.
- Các chủ thể quen thuộc nhất với người dùng (Hà Nội, Mozart, …) là chủ thể của các bộ đánh giá. Câu nguồn của chúng đã bị bỏ khỏi train, nên bộ đo nhớ không chứa chúng.
- Câu được đọc khi biết câu thuộc nhánh nào; chưa chấm mù.
- Mã chọn có một lỗi tên biến, được sửa sau khi chạy. Lỗi này không đổi điều kiện nào.

Kết quả nằm trong `outputs/core-knowledge-pilot-3k/`: luật trong `selection.json`, bộ đo nhớ trong `recall.json` và `recall-subjects.jsonl`, câu sinh để đọc trong `read36.md`, thống kê dựng dữ liệu trong `build-summary.json`.

## Giới hạn

- Dev chỉ có 120 câu và 30 prompt; khoảng tin cậy rộng, chênh lệch dưới khoảng 10 điểm khó phân biệt.
- Tỷ lệ lạc khuôn chỉ bắt các khuôn đã liệt kê. Mô tả sai kiểu khác, ví dụ "Tết Nguyên Đán là một loại thuốc…", không bị tính; phần đó thuộc chấm mù.
- Danh sách khuôn và quy tắc chọn mục được đặt sau khi đọc dữ liệu và câu sinh trên dev; test chưa dùng cho việc này.
- Kết quả dev chưa phải kết quả cuối. Test mở một lần cho mô hình đã khóa.
- Test v1, bộ test bổ sung và bộ test thứ ba đều đã dùng hết (bộ thứ ba: nửa A cho giải mã đối chiếu chủ thể, câu điền và nửa B cho đoạn nguồn). Các mô hình v4 chưa được chấm mù; kết luận về chúng chỉ dựa trên câu điền và tỷ lệ lạc khuôn.
- Bộ test thứ tư `configs/wiki-eval-v4-test` đã dùng hết khi phát triển `gpt-wiki-v5`: 200 câu điền và nửa B cho bước train lại, nửa A cho bộ test kín thứ nhất của bước tinh chỉnh ([MODEL_CARD](MODEL_CARD.md#gpt-wiki-v5--mô-hình-viết-tiếp-của-ứng-dụng)). Bộ tên xác nhận dựng từ chủ thể của nó chỉ dùng để đo việc tra tên, không chạy mô hình.

## Tái tạo

Các mã commit nêu trong tài liệu này (`758937e`, `66f4782`, `c2c5548`, `a44bf24`, `2469a2f`) là commit phát triển trước khi lịch sử nhánh được gộp. Chúng không có trong lịch sử chung và chỉ để truy vết; commit gộp chỉ chứa phiên bản mã cuối cùng. Các báo cáo trong `outputs/` vẫn ghi hash của mã đã chạy.

Release `assets-gpt-wiki-v4-20261208` chứa `gpt-wiki-v4` và kho `wiki-reference-v3-alias`; release `assets-gpt-wiki-v5-20261214` chứa `gpt-wiki-v5` và `wiki-reference-v8`. Không release nào chứa `gpt-quality-v3`, `gpt-large-v2`, `gpt-continuation-6x512` hay split train của v3 và v4-wiki-r2; các lệnh dưới đây dùng đến chúng không chạy lại được từ release và chỉ được giữ để ghi lại cách đã chạy.

```powershell
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval cloze --bundle artifacts/models/gpt-quality-v3 --items configs/wiki-eval-v1/cloze.jsonl --split dev --output results/v3-cloze.json
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval generate --bundle artifacts/models/gpt-quality-v3 --prompts configs/wiki-eval-v1/prompts.jsonl --split dev --output results/v3-generate.json
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval compare --first results/v3-cloze.json --second results/v2-cloze.json --output results/v3-vs-v2-cloze.json
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval generate --bundle artifacts/models/gpt-quality-v3 --prompts configs/wiki-eval-v1/prompts.jsonl --split dev --profiles outputs/wiki-eval-v1-dev/decoding-grid-profiles.json --output results/v3-grid.json
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval compare-profiles --report results/v3-grid.json --first t0.3-k40-s42 t0.3-k40-s43 t0.3-k40-s44 --second t0.8-k40-s42 t0.8-k40-s43 t0.8-k40-s44 --output results/t03-vs-t08.json
```

Thay `--bundle` bằng `artifacts/models/gpt-large-v2` hoặc `artifacts/models/gpt-continuation-6x512` để có báo cáo của hai mô hình còn lại. Chạy trên CPU; cùng mô hình và cùng tệp dữ liệu cho kết quả giống hệt. Mỗi báo cáo ghi SHA-256 của trọng số, tokenizer, tệp dữ liệu và mã chấm. Không lệnh nào ghi đè tệp đã có. Dựng lại bộ đo vào một thư mục mới:

```powershell
.venv\Scripts\python.exe -m scripts.analysis.build_wiki_eval --exclude configs/wiki-eval-v1/review.json --out results/wiki-eval-rebuild
```

Lệnh này cần kho `wiki-reference-v3-alias` (release `assets-gpt-wiki-v4-20261208`) và split train v3; split này không có trong release nào. Hai tệp đầu ra phải trùng hash `outputs_sha256` trong `configs/wiki-eval-v1/summary.json`.

Bộ test bổ sung và mức xuất hiện trong train v4 (cần split train v4-wiki-r2, không có trong release nào; hash ghi trong `exposure-v4.json`):

```powershell
.venv\Scripts\python.exe -m scripts.analysis.build_wiki_eval --exclude configs/wiki-eval-v2-test/review.json --out results/wiki-eval-v2-rebuild --all-test
.venv\Scripts\python.exe -I scripts/analysis/wiki_eval_exposure.py --set configs/wiki-eval-v2-test --train outputs/v4-wiki-r2/splits/train.jsonl --label outputs/v4-wiki-r2/splits/train.jsonl --out results/exposure-v4.json
```

Đo `gpt-wiki-v4` trên bộ test bổ sung và so với v3 (đổi `--bundle` thành `artifacts/models/gpt-quality-v3` để có báo cáo v3):

```powershell
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval cloze --bundle artifacts/models/gpt-wiki-v4 --items configs/wiki-eval-v2-test/cloze.jsonl --split test --open-test --output results/wiki-v4-v2-cloze.json
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval generate --bundle artifacts/models/gpt-wiki-v4 --prompts configs/wiki-eval-v2-test/prompts.jsonl --split test --open-test --output results/wiki-v4-v2-generate.json
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval compare --first results/wiki-v4-v2-cloze.json --second results/v3-v2-cloze.json --output results/wiki-v4-vs-v3-v2-cloze.json
```

`outputs/wiki-v4-results/cloze-items.json` ghi đúng/sai raw của từng câu, cho mọi mô hình, trên dev và bộ test bổ sung. `v2-test-groups.json` ghi các nhóm báo tách. Hai tệp này đủ để tính lại mọi phép so ghép cặp ở trên. `bundle-validation.json` ghi hash của bundle. Tệp này cũng ghi kết quả chạy lại dev trên một máy CPU khác: cả 120 câu điền chọn giống báo cáo gốc, 90/90 câu sinh trùng khớp.

Cách sinh của ứng dụng (bản lưu: `gpt-wiki-v4-decoding.json` và ba tệp `gpt-wiki-v4-greedy-norep-vs-*.json` trong `outputs/wiki-eval-v1-dev/`):

```powershell
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval generate --bundle artifacts/models/gpt-wiki-v4 --prompts configs/wiki-eval-v1/prompts.jsonl --split dev --profiles outputs/wiki-eval-v1-dev/gpt-wiki-v4-decoding-profiles.json --output results/wiki-v4-decoding.json
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval compare-profiles --report results/wiki-v4-decoding.json --first greedy-norep --second t08-s42 t08-s43 t08-s44 --output results/wiki-v4-greedy-norep-vs-t08.json
```

Đọc đoạn mở đầu bài Wikipedia (bản lưu: `gpt-wiki-v4-cloze.json`, `gpt-wiki-v4-app-generate.json` và các tệp `gpt-wiki-v4-passage-*.json` trong `outputs/wiki-eval-v1-dev/`). Bỏ `--reference` để có nhánh không đoạn nguồn; thêm `--strip-parentheses` để có nhánh bỏ ngoặc:

```powershell
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval cloze --bundle artifacts/models/gpt-wiki-v4 --items configs/wiki-eval-v1/cloze.jsonl --split dev --reference artifacts/knowledge/wiki-reference-v3-alias --output results/wiki-v4-passage-cloze.json
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval generate --bundle artifacts/models/gpt-wiki-v4 --prompts configs/wiki-eval-v1/prompts.jsonl --split dev --profiles outputs/wiki-eval-v1-dev/gpt-wiki-v4-app-profile.json --reference artifacts/knowledge/wiki-reference-v3-alias --output results/wiki-v4-passage-generate.json
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval compare --first results/wiki-v4-passage-cloze.json --second results/wiki-v4-cloze.json --output results/wiki-v4-passage-vs-plain-cloze.json
```

Đoạn nguồn trên bộ test thứ ba (bản lưu trong `outputs/wiki-eval-v3-test-B/`). Bỏ `--reference` để có nhánh không đoạn nguồn:

```powershell
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval cloze --bundle artifacts/models/gpt-wiki-v4 --items configs/wiki-eval-v3-test/cloze.jsonl --split test --open-test --reference artifacts/knowledge/wiki-reference-v3-alias --output results/wiki-v4-v3test-passage-cloze.json
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval generate --bundle artifacts/models/gpt-wiki-v4 --prompts configs/wiki-eval-v3-test/prompts.jsonl --split test --open-test --subset configs/wiki-eval-v3-test/prompt-halves.json B --profiles outputs/wiki-eval-v1-dev/gpt-wiki-v4-app-profile.json --reference artifacts/knowledge/wiki-reference-v3-alias --output results/wiki-v4-v3test-passage-generate.json
```

Ràng buộc chi tiết theo đoạn nguồn (bản lưu trong `outputs/passage-detail-dev/` của [snapshot e4bc10f](https://github.com/QThai124/Mini-GPT/tree/e4bc10fd783fabbeb267d73be8d41c37f428466f/outputs/passage-detail-dev); lấy thư mục này về trước khi chạy lại):
- `roundN-profiles.json` là các biến thể của vòng N.
- Bốn báo cáo `roundN-v1dev.json`, `roundN-v1test.json`, `roundN-v2test.json`, `roundN-v3test.json` là kết quả sinh của vòng đó.
- `roundN-selection.json` là bảng tổng hợp và kết quả áp luật chọn; `roundN-substitutes.json` đếm cụm thay thế.

Vòng 2 chạy ở commit `66f4782`, vòng 3 ở `c2c5548`. Vòng 1 chạy trên mã ngay trước `758937e`; mỗi báo cáo ghi hash của mã chấm. Chạy lại 30 prompt dev của vòng 1 ở `c2c5548` cho 180/180 câu sinh giống hệt. Đổi tệp profile và commit để chạy lại từng vòng; ba lệnh còn lại đổi `--prompts` thành `configs/wiki-eval-v1/prompts.jsonl --split test`, `configs/wiki-eval-v2-test/prompts.jsonl --split test` và `configs/wiki-eval-v3-test/prompts.jsonl --split test`, kèm `--open-test`:

```powershell
.venv\Scripts\python.exe -m scripts.analysis.wiki_eval generate --bundle artifacts/models/gpt-wiki-v4 --reference artifacts/knowledge/wiki-reference-v3-alias --profiles outputs/passage-detail-dev/round3-profiles.json --prompts configs/wiki-eval-v1/prompts.jsonl --split dev --output results/round3-v1dev.json
```

Tra tên chủ thể (bản lưu trong `outputs/name-lookup/`):
- `sets.json` là bộ tên dev, giữ riêng và âm.
- `before-a44bf24.json` là kết quả cách tra của commit `a44bf24`; `after.json` là kết quả cách tra của bảng trên.
- `after-66f4782.json` là kết quả sau khi sửa ba loại lỗi.
- `confirm-sets.json` là bộ tên mới; `confirm-before-2469a2f.json` và `confirm-after.json` là hai lần chạy trên bộ đó.

Hai lệnh `build` và `build-confirm` dựng lại hai bộ tên, kết quả phải trùng nội dung tệp đã lưu. Để có báo cáo của một cách tra cũ, chạy lệnh `run` với thư mục `inference` của commit đó đặt trước trong đường dẫn import:

```powershell
.venv\Scripts\python.exe -m scripts.analysis.name_lookup_check build results/name-lookup-sets.json
.venv\Scripts\python.exe -m scripts.analysis.name_lookup_check build-confirm results/name-lookup-confirm-sets.json
.venv\Scripts\python.exe -m scripts.analysis.name_lookup_check run outputs/name-lookup/sets.json results/name-lookup.json
.venv\Scripts\python.exe -m scripts.analysis.name_lookup_check run outputs/name-lookup/confirm-sets.json results/name-lookup-confirm.json
```

PPL theo nhóm và phép so ghép cặp (đổi `--bundle`, `--manifest` để có các báo cáo còn lại; bản lưu ở `outputs/wiki-core-val-v1/`):

```powershell
.venv\Scripts\python.exe -m scripts.analysis.article_nll score --bundle artifacts/models/gpt-quality-v3 --manifest configs/wiki-core-val-v1/manifest-256.json --splits core_person core_city core_country core_science core_history core_culture --output results/v3-core-256.json
.venv\Scripts\python.exe -m scripts.analysis.article_nll compare --first results/v3-core-256.json --second results/6x512-core-256.json --output results/v3-vs-6x512-core-256.json
.venv\Scripts\python.exe -m scripts.analysis.build_wiki_core_val --used v2=outputs/v2-grouped/splits/train.jsonl --used v3=outputs/v3-expanded/splits/train.jsonl --used 6x512=outputs/continuation-news-augmentation-v2/augmented.jsonl --review configs/wiki-core-val-v1/review.json --out results/wiki-core-val-rebuild
```

Tổng NLL của mỗi nhóm trùng với `scripts.analysis.heldout_nll` trên cùng manifest. Khi dựng lại, sáu tệp `core_*.jsonl` và `selection.jsonl` phải trùng hash trong `configs/wiki-core-val-v1/summary.json`; hai manifest khác hash vì ghi đường dẫn thư mục đầu ra. Lệnh dựng cần thêm ba tệp train không có trong release nào.
