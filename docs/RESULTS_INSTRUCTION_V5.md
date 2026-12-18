# Kết quả hỏi đáp v5 — tinh chỉnh từ gpt-wiki-v4

`gpt-instruction-v5` là mô hình hỏi đáp mặc định của CLI `scripts.answer` khi bundle có trong `artifacts/models/`. Đây là thí nghiệm riêng; ứng dụng giao diện chỉ có chế độ viết tiếp và không mở mô hình này.
- **Nguồn gốc:** tinh chỉnh từ `gpt-wiki-v4` bằng đúng dữ liệu, cách chấm và driver của vòng robust v4. Không dùng trọng số pretrained bên ngoài.
- **Kiến trúc:** 27.684.096 tham số, context 256, tokenizer BPE 8.192, giống `gpt-instruction-v4`.
- **Khác `gpt-instruction-v4` ở base:** v4 tinh chỉnh từ GPT-L v3; v5 tinh chỉnh từ `gpt-wiki-v4`.

Hai kiểm định được khóa trước khi sinh câu trả lời. Kiểm định đầu (w4) **không đạt** điều kiện ghi trước. Kiểm định thứ hai (w5), về đúng câu hỏi triển khai, **đạt**. Cả hai được ghi dưới đây. Mọi chỉ số là độ trùng từ với câu định nghĩa đầu bài Wikipedia, không phải tỷ lệ đúng sự thật. Chưa có người chấm.

## Huấn luyện

- **Dữ liệu:** giữ nguyên tệp của vòng robust.
  - Gồm 11.908 bài, 237.972 mẫu, 9.249.976 answer target mỗi epoch.
  - Loss chỉ tính trên câu trả lời và EOS.
  - Manifest `outputs/instruction-wiki-v4/manifest.json` dùng train/val robust và thêm các bộ test mới.
- **Driver:** `scripts.training.run_instruction_experiments` với `configs/experiments/instruction_wiki_v4.json` và cờ `--no-test`.
  - Mỗi lượt 2 epoch.
  - Hai ứng viên LR 3e-4 và 1e-4; sau đó các pha 5e-5, 2e-5, 1e-5, dừng khi điểm validation tăng dưới 0,005.
  - Điểm validation là trung bình F1 known và reading trên `val_known`/`val_reading` của vòng robust.
  - Chạy thử 20 bước: dừng ở bước 8 rồi resume đến bước 20 cho model, optimizer và chỉ số trùng từng bit với chạy liền.
- **Ba dòng huấn luyện, chọn bằng validation, không dùng test:**

| Dòng | Khởi tạo | Seed gốc | Checkpoint chọn | Validation | Known | Reading |
|---|---|---:|---|---:|---:|---:|
| A1 | `gpt-wiki-v4` | 3101 | phase-3-last | 0,855 | 0,763 | 0,947 |
| A2 → **v5** | `gpt-wiki-v4` | 3102 | phase-3-last | **0,861** | 0,784 | 0,938 |
| B (đối chứng) | GPT-L v3 | 3101 | phase-2-last | 0,775 | 0,730 | 0,819 |
| `gpt-instruction-v4` | — | — | — | 0,801 | 0,773 | 0,828 |

- **Checkpoint của v5:**
  - Đi qua ba lượt: LR 3e-4, rồi 5e-5, rồi 2e-5, mỗi lượt 2 epoch.
  - Tổng 55.499.856 answer target, 22.314 update, khoảng 26 phút trên RTX 5090 (bf16).
  - SHA-256 của checkpoint huấn luyện: `04e41c303ad71d212514acd999f35cc7ec02c8ef7d2eb82d8b19ba2d42c509bc`.
  - Mã huấn luyện chạy từ bản `git archive` của commit `2a5b6d5`. Bản này không có thư mục `.git`, nên trường `commit` trong khóa thiết kế để trống. Hash nguồn `ff154383…` khớp với bản xuất của commit đó. Commit này là commit phát triển trước khi lịch sử nhánh được gộp, nên không có trong lịch sử chung.
- **Luật chọn bản triển khai:** chọn A2 vì điểm validation cao hơn. Luật này được khóa trước khi mở bất kỳ test nào.

## Kiểm định w4: không đạt

**Bộ test** `configs/instruction-eval-w4`, tám khuôn hỏi mới:
- 128 câu đã học (`known`);
- 120 bài đọc đoạn từ val/test v3, ngoài mọi dữ liệu huấn luyện (`reading`);
- 128 chủ thể có trong pretrain nhưng không có trong dữ liệu tinh chỉnh (`pretrain`);
- 64 chủ thể chỉ có trong dữ liệu v4 (`v4only`).

**Điều kiện ghi trước,** so A với `gpt-instruction-v4` (D), cả hai seed:
- **G1:** F1 nhóm pretrain có cận dưới khoảng tin cậy 95% lớn hơn 0.
- **G2:** known và reading không kém quá 0,03 F1.

| Nhóm | A1 | A2 | B | D |
|---|---:|---:|---:|---:|
| known | 0,800 | 0,787 | 0,719 | 0,768 |
| reading | 0,973 | 0,975 | 0,871 | 0,871 |
| pretrain | 0,297 | 0,272 | 0,278 | 0,273 |
| v4only | 0,272 | 0,285 | 0,269 | 0,263 |

**Kết quả: không đạt.**
- **G1 không đạt.** A2 − D trên pretrain là −0,001, khoảng [−0,023; +0,021].
- **G2 không đạt.** Trên known, A1 − D là +0,032 [−0,032; +0,095] và A2 − D là +0,019 [−0,046; +0,082]: trung bình dương nhưng cận dưới thấp hơn −0,03.
- **Đọc đoạn tăng rõ.** A − D trên reading là +0,10 [+0,06; +0,15] ở cả hai seed. B chỉ ngang D, nên phần tăng đến từ base `gpt-wiki-v4`, không phải từ công thức tinh chỉnh.
- **Không có bằng chứng base mới giúp nhớ sự thật chỉ học lúc pretrain.** F1 nhóm pretrain và v4only chỉ khoảng 0,27–0,30 ở mọi mô hình.

Vì không đạt, w4 không được dùng để đổi mô hình mặc định. Bộ test này đã mở và không dùng lại.

## Kiểm định w5: đạt

Câu hỏi của w5: lúc đó ứng dụng dùng một bundle cho cả câu hỏi có đoạn văn người dùng dán và câu hỏi không kèm đoạn; nay mô hình hỏi đáp chỉ chạy qua `scripts.answer`. Vậy A có đọc đoạn tốt hơn D mà không kém D quá 0,03 F1 khi không kèm đoạn không?

**Bộ test** `configs/instruction-eval-w5`, tám khuôn hỏi khác mọi khuôn cũ. Mọi bài, đoạn văn và tên chủ thể đều mới so với các vòng trước, kể cả w4:

| Nhóm | Số câu | Nội dung |
|---|---:|---|
| `reading_pair` | 150 | đoạn gồm câu định nghĩa đích và một câu định nghĩa của bài khác (định dạng đã tinh chỉnh) |
| `reading_lead` | 150 | đoạn là nguyên đoạn mở đầu bài, nhiều câu, còn ngoặc đơn; 44–202 token |
| `known` | 768 | sự thật trong dữ liệu tinh chỉnh, hỏi không kèm đoạn |
| `pretrain` | 256 | chủ thể có trong train v3 và v4, ngoài dữ liệu tinh chỉnh |
| `unanswerable` | 24 | hỏi về bài không có trong đoạn; chỉ sinh để đọc, không chấm |

**Điều kiện ghi trong** `scripts/analysis/compare_instruction_w5.py` trước khi sinh. A1 và A2 đều phải đạt khi so với D. Bootstrap ghép cặp 10.000 lần, khoảng 95%:
- **R1:** hai nhóm đọc gộp lại, cận dưới A − D > 0.
- **R1L:** riêng `reading_lead`, cận dưới > −0,03.
- **R2:** `known`, cận dưới > −0,03.
- **R3:** `pretrain`, cận dưới > −0,03.
- **R4 (hành vi):** không có ký tự thay thế; tỷ lệ dừng bằng EOS ≥ 0,95; lặp trigram không quá D + 0,02.

| Nhóm | A1 | A2 (v5) | D (v4) | A2 − D [95%] |
|---|---:|---:|---:|---|
| Đọc đoạn gộp (300) | 0,849 | 0,863 | 0,749 | +0,115 [+0,081; +0,150] |
| `reading_pair` | 0,946 | 0,955 | 0,872 | +0,083 [+0,047; +0,122] |
| `reading_lead` | 0,753 | 0,772 | 0,625 | +0,147 [+0,090; +0,204] |
| `known` | 0,741 | 0,726 | 0,594 | +0,132 [+0,105; +0,160] |
| `pretrain` | 0,311 | 0,296 | 0,266 | +0,031 [+0,014; +0,048] |

**Kết quả: R1–R4 đều đạt ở cả hai seed.**
- **Hành vi:** tỷ lệ EOS của A từ 0,96 trở lên ở mọi nhóm, không có ký tự thay thế, lặp trigram trong khoảng D ± 0,015.
- **Exact match:** `reading_lead` 0,41 so với 0,15 của D; `known` 0,55 so với 0,34.
- **Hai seed:** khác nhau không có ý nghĩa ở mọi nhóm.

**Cách hỏi tạo ra phần lớn chênh lệch ở `known`.**
- Với "Bạn giải thích {title} là gì được không?" cả ba mô hình gần như đúng tuyệt đối (F1 ≈ 1,0).
- Với "Bạn mô tả ngắn {title} giúp tôi nhé.", D đạt 0,447, A1 đạt 0,788.
- Với "Tôi chưa rõ {title} là gì, bạn nói giúp.", D đạt 0,371, A2 đạt 0,779.
- D hay chép trợ từ của câu hỏi vào tên chủ thể, ví dụ "Dòng tia giúp tôi nhé là một bộ phim…". A2 ít gặp lỗi này hơn nhưng vẫn có.
- Khuôn hỏi của w4 dễ hơn với D, nên chênh lệch known ở w4 nhỏ hơn.

**Câu hỏi không có đáp án trong đoạn (24 câu, không chấm).**
- Không mô hình nào trả lời rằng đoạn văn không có thông tin.
- A1 và A2 chép một câu của đoạn, nói về chủ thể khác, ở 15–16/24 câu.
- D bịa thuộc tính cho chủ thể được hỏi ở phần lớn câu.

## Kiểm bundle

**Xuất bundle.** `artifacts/models/gpt-instruction-v5` được xuất bằng `scripts.export_model` từ checkpoint `04e41c30…`:
- manifest là `outputs/instruction-wiki-v4/manifest.json`;
- `scripts.export_model` kiểm phiên bản dữ liệu, hash manifest, tokenizer, các split và context trước khi xuất;
- trọng số suy luận có 27.684.096 tham số.

**`scripts.analysis.validate_instruction_bundle`:** `outputs/instruction-v5-results/bundle-validation.json`.
- Logits của bundle trùng từng bit với checkpoint ở 8, 128 và 256 token.
- Sinh greedy lặp lại cho cùng kết quả.
- Không gọi tra cứu.
- Hủy trước khi sinh hoạt động.
- Prompt quá dài bị từ chối, không bị cắt ngầm.
- Bundle v3 không được nhận làm mô hình hỏi đáp.

**Mẫu dòng lệnh:** `outputs/instruction-v5-results/cli-samples/`, greedy, seed 42.

| Câu hỏi | Đoạn văn | v5 trả lời |
|---|---|---|
| Hà Nội là gì? | — | Hà Nội là thủ đô, thành phố trực thuộc trung ương và là một trong hai đô thị loại đặc biệt của nước Cộng hòa xã hội chủ nghĩa Việt Nam. |
| Hà Nội là gì? | "Hà Nội là thủ đô của Việt Nam. Sao Hỏa là hành tinh thứ tư tính từ Mặt Trời." | Hà Nội là thủ đô của Việt Nam. |
| Sao Hỏa là gì? | như trên | Sao Hỏa là hành tinh thứ tư tính từ Mặt Trời. |
| Phở là gì? | — | **Sai:** "Phở là một hình thức sân khấu…" |
| Thủ đô của Việt Nam là thành phố nào? | — | **Sai:** "Thủ đô của Việt Nam là thành phố ở phía đông quốc gia Việt Nam…", không nêu tên thành phố. |
| Phở là gì? | "Phở là một món ăn truyền thống của Việt Nam, gồm bánh phở, nước dùng và thịt bò hoặc gà." | Chép đúng câu của đoạn. |

Với ví dụ đọc đoạn về Hà Nội và Sao Hỏa, `gpt-instruction-v4` trả "Hà Nội là thủ đô của Việt Nam là hành tinh thứ tư tính từ Mặt Trời.". Đây là lỗi trộn hai thực thể đã ghi ở [RESULTS_INSTRUCTION_V4](RESULTS_INSTRUCTION_V4.md); v5 không mắc lỗi này ở ví dụ đó.

## Cách dùng

Mô hình hỏi đáp chỉ chạy bằng dòng lệnh; ứng dụng giao diện không liệt kê bundle hỏi đáp.

```powershell
.venv\Scripts\python.exe -m scripts.answer "Hà Nội là gì?"
.venv\Scripts\python.exe -m scripts.answer "Sao Hỏa là gì?" --context "Hà Nội là thủ đô của Việt Nam. Sao Hỏa là hành tinh thứ tư tính từ Mặt Trời."
.venv\Scripts\python.exe -m scripts.answer "Hà Nội là gì?" --bundle artifacts/models/gpt-instruction-v4
```

Hai bundle `gpt-instruction-v5` (mặc định của `scripts.answer`) và `gpt-instruction-v4` (lệnh cuối) không có trong release nào, nên các lệnh trên chỉ chạy được khi đã có bundle; mẫu đầu ra v5 đã lưu nằm trong `outputs/instruction-v5-results/cli-samples/`. Không có bộ tìm kiếm tự động trong đường gọi này. Kết quả trả `knowledge_verified=false`.

## Giới hạn

- **Tác vụ hẹp:** mô hình học trả lời câu định nghĩa và chép câu phù hợp từ đoạn văn. Không phải trợ lý hội thoại; không làm toán, so sánh hay câu hỏi "ai/khi nào/thành phố nào" một cách đáng tin. Ví dụ "Hà Nội là gì?" đúng nhưng "Thủ đô của Việt Nam là thành phố nào?" sai, dù Hà Nội có trong dữ liệu tinh chỉnh.
- **Chủ thể ngoài dữ liệu tinh chỉnh:** vẫn bịa, ví dụ "Phở là gì?" sai; Phở không có trong dữ liệu tinh chỉnh. F1 nhóm pretrain chỉ khoảng 0,3.
- **Đoạn không chứa câu trả lời:** mô hình thường trả lại một câu của đoạn văn như thể đó là đáp án. Người dùng cần tự kiểm.
- **Chấm tự động:** F1 và exact match đo trùng từ với câu đầu bài Wikipedia 2023. Câu trả lời trùng cao vẫn có thể sai tên hoặc ngày.
- **Nguồn đọc đoạn đã gần cạn:** hai kiểm định dùng gần hết bài val/test v3 phù hợp để kiểm đọc đoạn sạch; kiểm định sau cần nguồn mới.

## Bằng chứng và tái tạo

`outputs/instruction-v5-results/` chứa các tệp sau:
- khóa thiết kế, khóa chọn checkpoint và điểm validation của ba dòng;
- khóa test, kết quả gate và toàn bộ câu trả lời test của w4 và w5;
- kết quả kiểm bundle và các mẫu dòng lệnh ở trên (`cli-samples/`).

Mã liên quan:
- dựng bộ test: `data/build_instruction_eval_w4.py`, `data/build_instruction_eval_w5.py`;
- chấm và gate: `scripts/analysis/evaluate_instruction.py`, `scripts/analysis/compare_instruction_w4.py`, `scripts/analysis/compare_instruction_w5.py`;
- xuất bundle: `scripts/export_model.py`.
