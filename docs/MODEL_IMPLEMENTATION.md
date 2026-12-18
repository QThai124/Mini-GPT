# Kết quả thực hiện - Thành viên B

## Mô hình đã cài đặt

- **LSTM baseline:** token embedding 256 chiều, LSTM hai tầng với hidden size 512, dropout 0,1 giữa các tầng và linear head dự đoán token kế tiếp. Mỗi lần `forward` khởi tạo trạng thái mới cho cửa sổ độc lập. Cấu hình `configs/lstm_v1.json` có 9.977.856 tham số.
- **Mini-GPT:** token embedding và positional embedding học được; bốn decoder block gồm pre-LayerNorm, multi-head causal self-attention, residual và feed-forward GELU. Mỗi block có sáu head, embedding 384 chiều, feed-forward 1536 chiều, dropout 0,1. Linear head đầu ra không dùng chung trọng số với token embedding. Context tối đa 128, vocab 8192. Cấu hình `configs/gpt_v1.json` có 13.439.232 tham số.
- **Giao diện chung:** `model(input_ids)` nhận tensor `torch.long` dạng `[B,T]` và trả logits `[B,T,8192]`. `models/factory.py` khởi tạo model từ cấu hình JSON. Target đã dịch một token và dùng `-100` ở vị trí đệm.

## Kết quả kiểm thử cấu hình v1 ngày 14/11/2026

| Kiểm tra | Kết quả |
|---|---|
| Bộ kiểm thử `python -B -m unittest discover -s tests -v` | 7/7 test đạt: shape, causal mask, padding bên phải, backward, loss giảm trên batch nhỏ và lưu/nạp `state_dict`. |
| Batch v1 của nhóm (`outputs/ngay-3/batch-v1.json`) | LSTM và GPT trả logits `[2,128,8192]`; 131 target hợp lệ; loss hữu hạn. Gradient của attention GPT hữu hạn. |
| LSTM trên batch nhỏ tự tạo | Loss giảm sau 12 bước Adam; dùng để xác nhận luồng học. |
| GPT trên một batch v1 | Với seed 42 và AdamW `lr=0.001`, loss giảm từ 9,260110 xuống 0,952 sau 8 bước. Đây là kiểm tra overfit một batch, không phải perplexity trên validation/test. |

## Mã nguồn và cấu hình

- `models/lstm.py`: LSTM baseline.
- `models/gpt.py`: causal attention, decoder blocks và mini-GPT.
- `models/factory.py`: khởi tạo model từ cấu hình.
- `configs/lstm_v1.json`, `configs/gpt_v1.json`: cấu hình cố định.
- `tests/test_lstm.py`, `tests/test_gpt.py`, `tests/test_model_handoff.py`: kiểm thử model và lưu/nạp.

## Review bản tích hợp ngày 02/12/2026

Phần model của B được kiểm cùng runner đối chứng và công cụ chấm do C bổ sung. Các kết quả dưới đây là kiểm thử phần mềm trên CPU, chưa phải kết quả cải thiện chất lượng văn bản.

Môi trường: Python 3.13.7, PyTorch 2.13.0+cpu, NumPy 2.3.3, tokenizers 0.23.3.

| Phạm vi | Kết quả |
|---|---|
| Model, attention, cache, prompt boundary, tied embeddings và matched replay | 32 test đạt; 1 test CUDA bỏ qua do máy không có GPU. |
| Runner đối chứng và phiếu chấm độc lập | 9/9 test đạt. Kiểm thử bao gồm tỷ lệ nguồn 1/16, thứ tự replay, dừng ở bước 3 rồi chạy tiếp đến bước 8, nhãn trống và bảo toàn bất đồng giữa người chấm. |
| Đối chiếu mã với bản đã kiểm checkpoint parent | `models/gpt.py`, `evaluate/generation.py` và `evaluate/gpt_cache.py` có SHA256 trùng bản đã kiểm. Phép kiểm này chỉ đối chiếu mã nguồn, không chạy suy luận checkpoint. |

Lệnh kiểm thử:

```powershell
python -B -m unittest tests.test_gpt tests.test_lstm tests.test_model_handoff tests.test_attention_backend tests.test_gpt_cache tests.test_prompt_boundary tests.test_tied_embeddings tests.test_paired_review -v
```

### Hai điểm phát hiện trước khi sửa

1. **Tokenizer giữa các nguồn chưa được đối chiếu.** Với cùng văn bản, hai tokenizer có cùng kích thước từ vựng và ID đặc biệt nhưng hoán đổi ID của token thường, `paired_data` vẫn chấp nhận hai pool. Các token khi đó không còn cùng ý nghĩa đối với model. Cần đối chiếu SHA256 tokenizer của control/candidate với replay trước khi tạo dữ liệu train.
2. **Tham số chạy chưa được đối chiếu với thiết kế.** Một ca kiểm `load_contract` có đủ checksum và hồ sơ admission giả lập vẫn được nhận khi learning rate là `0.01`, trong khi `common_settings.learning_rate` của thiết kế là `0.00006`. Hash của thiết kế được kiểm, nhưng giá trị bên trong chưa được so với cấu hình chạy. Cần kiểm các tham số đã khóa và thêm ca hồi quy cho cấu hình lệch.

Hai ca trên chỉ dùng fixture, không chạy optimizer hoặc nạp checkpoint thật. Chúng chứng minh thiếu kiểm tra đầu vào, không chứng minh các thí nghiệm đã lưu của C dùng sai tokenizer hoặc learning rate. Kết quả sửa và kiểm lại được ghi ở mục cuối.

## Kiểm lô dữ liệu mới của A ngày 02/12/2026

Đã tích hợp bản `419dfc8` của A vào nhánh `thai`. Dataset/DataLoader, token cache, GPT và runner đối chứng giữ nguyên mã so với bản C đã kiểm.

- Đối chiếu 25 file nguồn và nội dung trích khớp hash bàn giao. Tokenizer của lô nhận khớp SHA256 tokenizer parent.
- Nạp đủ 12 truyện trong `datasets/reviewed-narrative-20261202/accepted/manifest.json`: 31 cửa sổ context 256, 6.060 target, 12 EOS và 1.876 vị trí padding. Dtype, dịch target một token và padding đúng quy ước.
- Packing với `full_batch_size=1` cho 23 block, 5.888 target, bỏ 183 target cuối; với `full_batch_size=32` không có batch đầy đủ. Đây là kiểm cách nạp, chưa phải train hoặc đánh giá chất lượng.
- Chạy các module `test_manifest_loader`, `test_narrative_handoff`, `test_reviewed_batch`, `test_diverse_restore`, `test_diverse_vi`: 11 test đạt; hai module `test_reviewed_batch` và `test_diverse_vi` chưa nạp được do môi trường thiếu `pyahocorasick` và `mwparserfromhell`.

Corpus gần 100 triệu token được phân phối riêng. Phép kiểm chưa bao gồm toàn bộ corpus và các tệp val/test mà manifest tham chiếu. Lô 12 truyện chưa có xác nhận đối chiếu tham chiếu riêng và nhận dữ liệu cuối của nhóm; chưa thay thế hai pool đối chứng trong thiết kế của C. Lô 12 truyện, mã dựng và các module kiểm thử nêu trong mục này nằm trong [snapshot 90daa1b](https://github.com/QThai124/Mini-GPT/tree/90daa1be56f429d1fe7be9f5e39b5f03c620d9d6).

## Bản sửa và bàn giao kiểm tích hợp

Runner đối chứng, các test `test_paired_*`, `test_matched_replay` và script `check_model_handoff` nhắc trong các mục dưới nằm trong [snapshot e4bc10f](https://github.com/QThai124/Mini-GPT/tree/e4bc10fd783fabbeb267d73be8d41c37f428466f); thí nghiệm đối chứng không dùng cho mô hình trong báo cáo.

Đã bổ sung kiểm tra trong `train/paired_continuation.py`: đối chiếu tokenizer giữa replay/control/candidate, kiểm checksum tokenizer và batch contract trước nạp dữ liệu; đối chiếu tham số chạy với nội dung thiết kế. Quality run từ chối thiết kế chưa cho phép chạy; pilot vẫn giới hạn 8 bước. Không đổi model, tiêu chí chấm hoặc dữ liệu.

Thêm `tests/test_paired_inputs.py` với 9 test hồi quy. Chạy cùng hai module paired hiện có: **18/18 test đạt**. Các ca gồm tokenizer khác ánh xạ, file bị đổi, cấu hình lệch thiết kế, bản nháp chưa được duyệt, cả hai seed đúng và cùng tokenizer tại đường dẫn khác. Sai learning rate bị chặn trước khi nạp parent.

Kiểm thêm parent thật với lô của A bằng `scripts/analysis/check_model_handoff.py`: nạp strict 77 tensor, 27.435.008 tham số; batch `[2,256]` có 307 target hợp lệ, logits `[2,256,8192]`, loss `3.823646068572998`, logits/loss/gradient hữu hạn. Không optimizer step, weights giữ nguyên; đây không phải điểm validation hoặc kết quả cải thiện chất lượng. Toàn lô có 6.060 target đúng như manifest.

Tài liệu bàn giao: [model, checkpoint/cache, patch và lệnh kiểm](MEMBER_B_HANDOFF.md). Config, log và số liệu nằm trong [outputs/member-b-integration-20261202/](https://github.com/QThai124/Mini-GPT/tree/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-integration-20261202). Bản sửa runner cần C review và khóa source hash mới trước thí nghiệm. Chưa nghiệm thu GPU, chấm độc lập đầu ra đối chứng hoặc đổi bundle mặc định.

## Chẩn đoán lỗi sinh theo danh sách bổ sung của C

Đã kiểm 28 ca (24 development, 4 regression) bằng parent và tokenizer đúng hash bàn giao. Trên 1.323 bước token lịch sử, cả 28 ca đạt so manual/SDPA, cache/full và kiểm causal prefix; sai số tuyệt đối lớn nhất `9.5367432e-6`. Bốn tổ hợp sinh trên CPU cho cùng chuỗi token và điều kiện dừng ở từng ca. Không có ca nào trùng toàn bộ token CUDA lịch sử, nên chưa xác nhận exact replay trên runtime của C.

Đã lưu phân phối token đầu và đầu trích đoạn lỗi, đối chiếu prefix C lưu với prefix CPU tự sinh, lập bảng ca → bằng chứng → giả thuyết → người kiểm chính. Gói chưa có continuation đúng làm tham chiếu; phép đối chiếu này không xác định chắc chắn lỗi do dữ liệu hay khả năng học của model. Phạt lặp làm đổi token đứng đầu tại 5/28 prompt; C cần đánh giá riêng biến thể chỉ phạt phần sinh theo kế hoạch, chưa có kết quả chất lượng của biến thể đó.

Kết luận phía B: chưa phát hiện lỗi triển khai forward, attention hoặc cache trên các ca và runtime đã kiểm. Không đổi kiến trúc, tokenizer, decoder mặc định hoặc gate; trọng số parent không đổi. Bảng chi tiết và lệnh tái kiểm nằm trong [chẩn đoán 28 ca](MEMBER_B_ERROR_ANALYSIS.md), số liệu trong [outputs/member-b-error-analysis-20261202/](https://github.com/QThai124/Mini-GPT/tree/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-error-analysis-20261202).

Đã tách diff riêng hai file runner/test của bản sửa runner, kiểm patch khớp bản hiện tại và chạy lại **18/18 test đạt**. Patch cùng hướng dẫn review ở [outputs/member-b-runner-patch-20261202/](https://github.com/QThai124/Mini-GPT/tree/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-runner-patch-20261202). (Đã đóng: thí nghiệm đã bỏ.) Chờ C review, khóa snapshot mới và kết quả đối chứng để cập nhật Method/Related Work; không dùng kiểm thử phần mềm thay cho đánh giá chất lượng.

## Nhận hai pool VnExpress từ A

Đã tích hợp commit `5d021ba` vào `thai`. Giữ hướng dẫn môi trường mới của A và thông tin kết quả LSTM/GPT hiện có khi giải quyết xung đột README; model, generation, cache, runner và hai loader chính không đổi.

Hồ sơ A ghi 32 bài văn kể, 28 bài control, mỗi pool 128 block/32.768 target. Đã kiểm khớp 5 hash cho mỗi manifest: tokenizer, selection, sources, review và reference audit. Phép đếm target và forward trên hai pool chưa được thực hiện do thiếu ZIP nguồn và hai tệp `train.jsonl`. Hai manifest vẫn chưa cho phép chạy thí nghiệm.

Kiểm các module `test_paired_news`, `test_reviewed_batch`, `test_diverse_vi`: 12 test đạt; 2 test dò cụm từ và 1 module trích nguồn được bỏ qua do thiếu phụ thuộc dữ liệu. Các module kiểm thử này nằm trong [snapshot 90daa1b](https://github.com/QThai124/Mini-GPT/tree/90daa1be56f429d1fe7be9f5e39b5f03c620d9d6).
