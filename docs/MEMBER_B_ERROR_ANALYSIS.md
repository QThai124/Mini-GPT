# Chẩn đoán 28 ca viết tiếp — phần B, 02/12/2026

Hồ sơ của thành viên B. Thí nghiệm văn kể ghép cặp đã bỏ khỏi repository; mã và dữ liệu ở [snapshot e4bc10f](https://github.com/QThai124/Mini-GPT/tree/e4bc10fd783fabbeb267d73be8d41c37f428466f).

## Phạm vi và cách kiểm

Kiểm 24 ca development và 4 ca regression trong `development-regression-samples.json`, gắn với nhãn và trích đoạn của `error-analysis-v2.json` nhận từ C. Không mở acceptance, thay rubric hoặc chấm lại điểm lịch sử. Nhãn lỗi trong bảng là nhãn C đã gửi, không phải một lượt chấm độc lập mới của B.

- Parent xuất: SHA256 `c288c39040ca054184b351fb1908d42811d81b6b4ca661d6ff418fb9e6a74c13`; nạp strict cùng trọng số cho manual và SDPA.
- Tokenizer: SHA256 `491bd90f00cab53cd7909ffee6f595c488faa5a5069190396913c56a763ef305`.
- Bộ 28 mẫu: SHA256 `0d1fb4bb7e806f130eef4e36d795bc7a1a1c015fea8b0d30a5d9a862db303cb5`. Script kiểm hash này với hồ sơ lỗi, kiểm hash từng văn bản và đối chiếu trích đoạn với span ký tự.
- Giữ prompt, seed 42, tối đa 48 token, context 256, temperature 0,8, top-k 40, top-p 0,9, repetition penalty 1,15, cấm lặp 3-gram và valid UTF-8. Giữ `heal_trailing_space=false`, kể cả khoảng trắng cuối của r03.
- Runtime: CPU FP32, 2 thread; Python 3.13.7, PyTorch 2.13.0+cpu, tokenizers 0.23.3. Mẫu lịch sử của C được sinh trên CUDA; cùng seed không bảo đảm cùng mẫu giữa hai runtime.

Với mỗi ca, đưa toàn bộ chuỗi C đã lưu qua model, so logits manual/SDPA và cache/full ở tất cả bước sinh. So thêm logits của prefix riêng với logits tại cùng vị trí trong chuỗi đầy đủ để kiểm causal mask. Sai số dùng `atol=3e-5`, `rtol=2e-5` theo từng phần tử. Sinh lại trên CPU bằng bốn tổ hợp manual/SDPA × cache/full, dùng cùng seed và cấu hình giải mã.

Lưu phân phối ở token đầu và token tương ứng đầu trích đoạn lỗi: top-5, xác suất/hạng token C đã chọn, entropy, trước và sau xử lý giải mã. Phép dò bỏ repetition penalty chỉ tính phân phối, vẫn giữ các bước lọc khác; không sinh thêm một ứng viên hoặc đổi decoder mặc định. Nó không đồng nhất với biến thể chỉ phạt phần sinh mà C sẽ thử.

Gói không có đoạn tiếp nối đúng do người viết cung cấp. Vì vậy phép so teacher forcing ở đây dùng chuỗi model C đã lưu, đối chiếu với prefix model tự sinh trên CPU. JS divergence đo mức khác nhau của hai phân phối khi prefix khác nhau; không dùng nó để khẳng định exposure bias hoặc nguyên nhân dữ liệu. Giá trị sát 0 có thể âm cỡ 1e-7 do sai số FP32; bảng hiển thị các giá trị có trị tuyệt đối dưới 1e-6 là xấp xỉ 0, JSON giữ số tính được. Vị trí lỗi được quy từ span ký tự sang prefix token bao phủ ký tự đầu, không phải ranh giới lỗi được người chấm xác định ở cấp token; byte BPE có thể chia một ký tự thành nhiều token.

## Tái kiểm và bằng chứng

Script: `scripts/analysis/diagnose_continuation.py`, có trong [snapshot e4bc10f](https://github.com/QThai124/Mini-GPT/tree/e4bc10fd783fabbeb267d73be8d41c37f428466f). Thay `<thu-muc-goi-ban-giao>` bằng thư mục đã giải nén và dùng thư mục kết quả mới:

```powershell
python -B -m scripts.analysis.diagnose_continuation --package "<thu-muc-goi-ban-giao>" --output outputs/member-b-error-analysis-new
```

Script chỉ suy luận, không optimizer step; kiểm trọng số không đổi ở cuối. Mỗi JSON theo ID chứa mẫu lịch sử, nhãn nguồn, cấu hình, sai số, phân phối và bốn mẫu CPU đầy đủ. `summary.json` lưu hash đầu vào/mã nguồn và môi trường chạy. Chỉ dùng lại với gói có đúng cấu trúc và hash đã xác minh; nếu C gửi bản r2 khác thì cần đối chiếu hash trước.

Bằng chứng: [thư mục kết quả](https://github.com/QThai124/Mini-GPT/tree/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202), [tóm tắt máy đọc](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/summary.json). Patch runner được tách riêng tại [hướng dẫn review patch](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-runner-patch-20261202/README.md).

## Kết quả và kết luận phía model (B-2)

**Chưa phát hiện lỗi triển khai forward, causal attention hoặc cache trong 28 ca trên CPU FP32 với parent đã nạp.** Kết luận này không loại trừ hạn chế của trọng số đã học, kiến trúc, dữ liệu hoặc cách giải mã; không phải xác nhận văn bản đã đạt rubric. Không có căn cứ từ phép kiểm này để mở sweep hoặc đổi kiến trúc.

| Kiểm tra | Kết quả |
|---|---|
| Manual so với SDPA trên chuỗi C cố định | 28/28 đạt; max abs `6.6757202e-6` |
| Manual cache so với full | 28/28 đạt; max abs `8.5830688e-6` |
| SDPA cache so với full | 28/28 đạt; max abs `9.5367432e-6` |
| Prefix riêng so với vị trí tương ứng trong chuỗi đầy đủ | 28/28 ca đạt tại token đầu và đầu trích đoạn lỗi |
| Bốn cách sinh CPU cho cùng token và điều kiện dừng | 28/28 ca |
| CPU trùng toàn bộ token của mẫu CUDA lịch sử | 0/28 ca; không xác nhận exact replay CUDA |
| Trọng số sau kiểm | Không đổi; không chạy huấn luyện parent |

Đã so logits tại **1323 bước token lịch sử**. Phép dò repetition penalty làm đổi token có xác suất cao nhất sau các bước lọc ở **5/28 prompt**: d01, d06, d11, d15, d17. Tại token đầu chưa có phần sinh, nên thay đổi này đến từ phạt các token đã xuất hiện trong prompt.

Ví dụ d01: token đứng đầu khi bỏ penalty là ` làm`, khi giữ penalty là ` để`; d06 đổi từ ` tôi` sang ` khi`; d15 đổi từ ` chị` sang ` hai`. Đây là bằng chứng decoder tác động phân phối, chưa chứng minh lựa chọn mới đúng hay sai. C có thể ưu tiên biến thể chỉ phạt phần sinh đã nêu trong kế hoạch, giữ cấu hình và điểm cũ riêng để so sánh.

Các hiện tượng ngữ nghĩa vẫn xuất hiện trong mẫu CPU, dù không trùng nguyên văn mẫu C: d14 đang nói về trồng cây chuyển sang tìm đứa bé trong rừng; d19 đang dọn phòng chuyển sang chọn khu vực có quán ăn; d21 chăm cây chuyển sang “thay đổi vị trí của trái đất”. Đây là minh họa đọc đầu ra, không phải chấm điểm mới hoặc xác nhận vị trí hỏng cũ đã tái hiện chính xác.

Riêng r03 giữ khoảng trắng cuối prompt: token đầu có xác suất thô cao nhất giải mã riêng thành `ơi`, đầu ra CPU bắt đầu bằng `êm`. Đây là dấu hiệu cần kiểm thêm ranh giới byte BPE và tùy chọn xử lý khoảng trắng. Không bật healing mặc định từ kết quả này và không coi nó là lời giải cho toàn bộ lỗi ngữ nghĩa.

## Bảng ca và hướng xử lý (B-1)

Mỗi ID liên kết đến JSON đầy đủ. `k` là chỉ số token bắt đầu từ 0 tại đầu trích đoạn C; `p0` là xác suất token đầu C đã sinh, trước/sau decoder khóa (đơn vị %). `JS@j` so phân phối dưới prefix lịch sử và prefix CPU tự sinh ở bước j, đơn vị nat; xấp xỉ 0 ở bước 0 là điều dự kiến vì cùng prompt. Mọi ca trong bảng đều đạt kiểm số học nói trên.

Các nhóm dưới đây là **nơi cần kiểm tiếp**, chưa xác định được nguyên nhân gốc:

| Nhóm | Giả thuyết cần phân biệt | Người kiểm/sửa chính khi có bằng chứng |
|---|---|---|
| N | Khả năng giữ chủ thể/đối tượng của trọng số đã học; ảnh hưởng penalty lên từ trong prompt | C kiểm decoder; A/C kiểm dữ liệu văn kể qua đối chứng |
| T | Giữ nhiệm vụ, chủ đề và sự kiện; thiên hướng giọng tin/bài | A/C kiểm cặp pool; C giữ điều kiện giải mã để so |
| R | Quan hệ hành động, nhân quả, số lượng, không gian và ngữ nghĩa | A/C kiểm nguồn có chuỗi sự việc; C kiểm biến thể giải mã |
| L | Câu/quan hệ từ không mạch lạc; riêng r03 thêm ranh giới tokenizer/prompt | C kiểm đường sinh và prompt boundary; A/C kiểm dữ liệu |

B phụ trách kiểm model nếu C tìm được sai lệch trên CUDA; không gán các nhóm trên thành lỗi dữ liệu đã được chứng minh.

| Ca | Nhãn C / trích đoạn lỗi | k | p0 thô → decoder (%) | JS@j | Nhóm/người chính |
|---|---|---:|---:|---:|---|
| [d01](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d01.json) | predicate_mismatch: “vào khoảng hai giờ sáng” | 0 | 0.997 → 2.146 | ≈0@0 | R — A/C; C |
| [d02](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d02.json) | self_reference: “tôi được xem như một người bạn thân của mình” | 14 | 4.288 → 10.314 | 0.5394@14 | N — C; A/C |
| [d03](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d03.json) | causal_disconnect: “tôi không biết chuyện gì xảy ra và thấy có những người đi cùng” | 0 | 3.131 → 2.758 | ≈0@0 | R — A/C; C |
| [d04](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d04.json) | participant_drift: “cả ba” | 17 | 13.169 → 38.163 | 0.4011@17 | N — C; A/C |
| [d05](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d05.json) | predicate_mismatch: “vào mùa đông” | 0 | 0.755 → 1.498 | ≈0@0 | R — A/C; C |
| [d06](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d06.json) | incoherent_utterance: “Đừng nghe được, hãy viết lên đầu tôi” | 11 | 14.156 → 11.561 | 0.6849@11 | L — C; A/C |
| [d07](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d07.json) | numeric_relation: “tốc độ không quá 1/7” | 17 | 13.210 → 24.228 | 0.3916@17 | R — A/C; C |
| [d08](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d08.json) | object_drift: “chỉ có cách nấu bằng cháo gà hoặc cháo trứng” | 11 | 3.743 → 8.097 | 0.5376@11 | N — C; A/C |
| [d09](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d09.json) | causal_disconnect: “chỉ có một chiếc ôtô riêng biệt với những người đã mất tích trong suốt quá trình hoạt động” | 12 | 2.886 → 5.379 | 0.4415@12 | R — A/C; C |
| [d10](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d10.json) | event_drift: “vì vậy chúng ta đã bị giết chết bởi những gì cha và mẹ không còn sống nữa” | 30 | 5.372 → 13.148 | 0.4453@30 | T — A/C; C |
| [d11](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d11.json) | spatial_relation: “thờ, hai cha con cùng nhau vào bếp” | 0 | 5.496 → 9.376 | ≈0@0 | R — A/C; C |
| [d12](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d12.json) | topic_drift: “xem phim, xem phim” | 14 | 1.910 → 3.104 | 0.4987@14 | T — A/C; C |
| [d13](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d13.json) | narrator_switch: “tôi cũng không nghĩ đến việc này” | 0 | 0.720 → 1.375 | ≈0@0 | N — C; A/C |
| [d14](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d14.json) | event_drift: “đi tìm cô con gái khác” | 0 | 4.738 → 13.691 | ≈0@0 | T — A/C; C |
| [d15](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d15.json) | participant_drift: “chàng rể hỏi: - Các chị gái của họ sẽ đi” | 0 | 0.880 → 1.324 | ≈0@0 | N — C; A/C |
| [d16](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d16.json) | cross_modal_relation: “Hai đứa út nghe giọng nói của chúng tôi không thể nhìn thấy được” | 9 | 3.460 → 8.014 | 0.6575@9 | R — A/C; C |
| [d17](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d17.json) | topic_drift: “Tôi chưa từng thấy những gì bạn nói” | 15 | 3.432 → 8.732 | 0.6927@15 | T — A/C; C |
| [d18](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d18.json) | participant_drift: “hai bạn cùng phòng ra khỏi trường học, bố mẹ lại khóc vì nghe” | 20 | 60.543 → 62.565 | 0.4201@20 | N — C; A/C |
| [d19](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d19.json) | task_substitution: “chọn lối đi phù hợp với nhu cầu” | 0 | 5.778 → 13.260 | ≈0@0 | T — A/C; C |
| [d20](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d20.json) | contradictory_advice: “không nên dành thời gian cho mình trong những cuốn sách” | 19 | 40.501 → 74.189 | 0.4050@19 | R — A/C; C |
| [d21](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d21.json) | semantic_role: “được chọn đúng loại cây ăn quả” | 0 | 16.803 → 44.436 | ≈0@0 | R — A/C; C |
| [d22](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d22.json) | unintroduced_reference: “số tiền này” | 14 | 24.941 → 50.324 | 0.5806@14 | N — C; A/C |
| [d23](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d23.json) | vague_topic_drift: “hãy thử đi những nơi mà bạn đang làm” | 24 | 1.763 → 2.786 | 0.4747@24 | T — A/C; C |
| [d24](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/d24.json) | incoherent_utterance: “thả nhiên là có” | 3 | 2.076 → 4.120 | 0.6865@3 | L — C; A/C |
| [r01](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/r01.json) | self_reference: “người bạn của tôi” | 0 | 21.450 → 50.815 | ≈0@0 | N — C; A/C |
| [r02](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/r02.json) | topic_drift: “cây đa trồng và cây cảnh được chọn làm cây cảnh” | 4 | 1.628 → 1.742 | 0.3993@4 | T — A/C; C |
| [r03](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/r03.json) | incoherent_utterance: “một vài tiếng lấm lem” | 7 | 16.042 → 21.372 | 0.3908@7 | L — C; A/C |
| [r04](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202/r04.json) | semantic_relation: “Chị không ăn nhiều mà chỉ áp dụng cho những người quen đã ăn hết” | 17 | 8.857 → 15.634 | 0.6680@17 | R — A/C; C |

## Việc tiếp theo

(Đã đóng: thí nghiệm đã bỏ.)

1. C đối chiếu hash hai JSON với gói r2, xác nhận bản dùng chung. Nếu cần nghiệm thu tái hiện đúng mẫu lịch sử, chạy lại trên runtime CUDA của C; kết quả CPU ở đây chưa đáp ứng mục exact CUDA replay.
2. C review patch runner riêng, chạy 18 test và khóa snapshot/hash mới trước run mới. Patch đã được tách và kiểm bằng bộ test; kết quả review tích hợp chưa được ghi nhận.
3. C thử biến thể chỉ phạt phần sinh theo kế hoạch; A/C hoàn tất bàn giao và kiểm hai pool. Commit `5d021ba` đã bổ sung metadata hai pool VnExpress, nhưng phép kiểm dữ liệu thực chưa được thực hiện do thiếu ZIP nguồn hoặc hai tệp `train.jsonl`. Không suy từ phép dò phân phối rằng biến thể đã tăng chất lượng, không sửa điểm/gate cũ.
4. Nếu cần đối chiếu với ngữ cảnh đúng, nhóm cần chuẩn bị continuation tham chiếu dành riêng cho chẩn đoán development, ghi nguồn và cách lập. Không lấy acceptance làm dữ liệu sửa model. Hiện chưa có bằng chứng này để phân biệt chắc chắn nguồn lỗi.
5. Sau khi C có kết quả đối chứng, A/B chấm độc lập; B cập nhật Method/Related Work và kiểm tích hợp cuối. Benchmark cũ giữ nguyên.
