# Đối chứng nguồn văn kể cho mô hình viết tiếp — 02/12/2026

Thí nghiệm hỏi: với cùng mô hình gốc, cùng lượng học và cùng nguồn báo, thêm văn kể có nhân vật và diễn biến có cải thiện viết tiếp tiếng Việt hơn thêm văn thuyết minh không. Kết quả: **không đạt**. Mô hình gốc được giữ làm mặc định; không chạy dài theo công thức này.

## Thiết kế đã khóa

- Mô hình gốc:
  - GPT 6 lớp, 8 head, chiều 512, context 256, tokenizer 8.192 token;
  - do nhóm tự huấn luyện trên corpus chủ yếu là tin tức;
  - hai nhánh nạp cùng weights và cùng tokenizer, mỗi nhánh dùng optimizer mới.
- Hai nhánh dữ liệu, cùng lấy từ VnExpress, mỗi pool khoảng 32.768 target sau khi đóng khối:
  - candidate: văn kể, 32 bài;
  - control: văn thuyết minh, 28 bài.
- Lịch học:
  - 128 update, batch 32, context 256;
  - một phần mười sáu số target lấy từ pool mới: 65.536 trên 1.048.576 target mỗi nhánh; phần còn lại là replay từ dữ liệu gốc, thứ tự replay giống hệt nhau giữa hai nhánh;
  - AdamW, learning rate 6e-5, BF16;
  - seed huấn luyện 19411 là seed chính, 19421 là seed xác nhận.
- Đánh giá:
  - chỉ dùng checkpoint cuối ở update 128, không chọn checkpoint;
  - mỗi nhánh 56 prompt: 24 development, 4 regression, 12 truyện cổ tích, 16 câu đời thường;
  - decoder khóa: temperature 0,8, top-k 40, top-p 0,9, repetition penalty 1,15, cấm lặp trigram, tối đa 48 token, seed 42.
- Rubric 0–2 cho ba tiêu chí: liên quan prompt, thực thể, mạch lạc. Một đầu ra đạt khi tổng ≥ 5 và không tiêu chí nào bằng 0.
- Gate, khóa trước khi chạy:

  | Gate | Ngưỡng |
  |---|---|
  | Development của candidate | ≥ 8/24 |
  | Hơn control | ≥ 4 |
  | Hơn v3 | ≥ 6 |
  | NLL news_val | candidate thấp hơn control |
  | NLL wiki_val | ≤ 3,98688 |

  Seed thứ hai phải lặp lại kết quả đạt trước khi được chạy dài.

Kiểm tra cơ chế đều đạt:
- dừng rồi chạy tiếp cho kết quả khớp trên cả hai nhánh;
- số target đúng thiết kế;
- kế hoạch replay giống nhau giữa hai nhánh;
- tái sinh 28 mẫu đã lưu của mô hình gốc trên RTX 5090 khớp token 28/28.

## Kết quả

Hai phiếu chấm mù A và B chấm độc lập 112 đầu ra mỗi seed. Không có phân xử từng trường hợp: mỗi số đạt được tính theo bốn cách là theo phiếu A, theo phiếu B, đạt khi cả hai cùng cho đạt, và đạt khi ít nhất một phiếu cho đạt. Một gate chỉ được tính là đạt khi đạt ở cả bốn cách tính.

| Gate | Seed 19411 (chính) | Seed 19421 (xác nhận) |
|---|---|---|
| Development candidate | 2/24 ở cả bốn cách tính → **không đạt** | 1–2/24 → **không đạt** |
| Hơn control | +2 (control 0/24) → **không đạt** | từ −1 đến 0 (control 1–3/24) → **không đạt** |
| Hơn v3 | Chưa đánh giá vì không có số development của v3 trên cùng 24 prompt. Candidate tối đa 2/24 nên không thể đạt | như seed chính |
| NLL news_val | 3,19727 < 3,19831 → đạt | 3,19723 < 3,19804 → đạt |
| NLL wiki_val | 3,82096 → đạt | 3,82282 → đạt |

Mô hình gốc có news_val 3,19811 và wiki_val 3,81962. Hai phiếu cùng kết luận đạt/không đạt ở 105/112 đầu ra trên mỗi seed.

**Chỉ số phụ** (không đổi kết luận):
- NLL trên tập held-out văn kể giảm 0,012 (seed 19411) và 0,013 (seed 19421) ở candidate, so với 0,001 và 0,002 ở control.
- NLL trên tập held-out thuyết minh giảm khoảng 0,006 ở control và 0,001 ở candidate.
- Mỗi nhánh dịch NLL theo đúng loại văn bản của pool mình, nhưng mức dịch rất nhỏ.

## Phân tích

1. **Mô hình gốc đã ở mức thấp trên rubric này.** Cùng 56 prompt, cùng rubric và cùng nguồn nhãn, mô hình gốc với decoder khóa đạt 2/3/1/4 trên 24 development (lần lượt theo phiếu A, phiếu B, cả hai cùng cho đạt, ít nhất một phiếu cho đạt). Sau 128 update, cả hai nhánh không vượt mức này. Loại nguồn dữ liệu không phải yếu tố quyết định ở liều đã thử.
2. **Mạch lạc là điểm nghẽn.** Ở seed 19411:
   - tiêu chí mạch lạc bằng 0 ở 58/112 (phiếu A) và 44/112 (phiếu B) đầu ra;
   - chỉ 1 và 4 đầu ra được 2 điểm mạch lạc.
   Vì không tiêu chí nào được bằng 0 và tổng phải ≥ 5, một đầu ra gần như phải đạt 2 điểm ở cả liên quan lẫn thực thể. Lỗi hay gặp: bỏ tình huống của prompt, đổi vai hoặc đại từ không có dẫn nhập, nối câu không thành quan hệ nghĩa.
3. **Liều nguồn nhỏ.** 65.536 target mới chỉ làm NLL news và wiki đổi khoảng 0,001. Dịch chuyển trên held-out văn kể đúng hướng nhưng không đủ để đổi chất lượng câu sinh.
4. **Biến thể decoder chỉ phạt lặp trên phần sinh** (`repetition_scope=generated`), chấm trên mô hình gốc bằng cùng rubric:
   - development đạt 0/2/0/2, so với 2/3/1/4 của decoder khóa;
   - 6/56 đầu ra trùng hẳn giữa hai decoder.
   Không đủ cơ sở thay decoder đã khóa.

Kết quả không đạt ở liều nhỏ không bác bỏ mọi giả thuyết về chất lượng dữ liệu, nhưng không ủng hộ việc chạy dài công thức này. Hướng tiếp theo cần nhắm trực tiếp vào độ mạch lạc của mô hình gốc, với thiết kế và gate mới khóa trước khi chạy.

## Giới hạn

- **Hai phiếu chưa phải nhãn của hai người chấm độc lập.** Thiết kế yêu cầu nhãn người độc lập; kết luận được ghi kèm giới hạn này. Hai phiếu có thể có thiên lệch chung.
- Phiếu A để trống nhận xét ở phần lớn đầu ra không đạt. Công cụ so sánh của dự án từ chối phiếu thiếu nhận xét, nên số đạt được tính bằng cùng hàm `score()` ngoài công cụ đó; điểm từng tiêu chí giữ nguyên.
- Nhánh của ba cặp đầu (P001–P003) ở seed chính bị lộ trước khi lập biên bản phân xử. Quy tắc phân xử cố định và không xét từng cặp, nên không làm đổi số đạt.
- 24 prompt development đã được dùng nhiều lần trong các vòng trước; đây không phải tập nghiệm thu độc lập.
- Hai pool lệch nhau:
  - theo chuyên mục: văn kể 15/15/2, thuyết minh 9/1/18;
  - theo ngày đăng: trung vị cách nhau khoảng bảy tháng;
  - bốn bài văn kể có xen đoạn phân tích.
- Mỗi khối nguồn được học hai lần. Có 14/128 update (seed 19411) và 19/128 update (seed 19421) không chứa khối nguồn nào.
- Chênh NLL news khoảng 0,001 qua được quy tắc đã khóa, nhưng rất nhỏ.

## Hồ sơ

Hồ sơ chạy nằm ngoài Git, trong `runs/continuation-recovery-20261129/`:
- gói thiết kế đã khóa: `member-c-paired-quality-20261202-package/`;
- kết quả: `member-c-paired-quality-20261202-results/`, gồm `automatic-summary.json`, `decision.json`, checkpoint và log từng nhánh.

Hai phiếu chấm, kết quả kiểm tra phiếu và biên bản phân xử cũng nằm ngoài Git, trong `outputs/member-c-review-forms-20261202/returned-20261202/`. Mã chạy đối chứng là `train/paired_continuation.py`; chấm NLL theo split dùng `scripts/analysis/heldout_nll.py`.
