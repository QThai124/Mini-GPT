# Dữ liệu v2: chia theo nhóm khuôn câu

## Kết quả đã kiểm tra

Ngày 15/11/2026: đã khôi phục corpus từ đúng revision Wikipedia của A. Corpus thô, corpus sạch và ba split v1 đều khớp SHA-256 gốc. Giữ nguyên v1 để đối chiếu; thí nghiệm mới của C dùng `outputs/v2-grouped/manifest.json`.

| Split v2 | Bài | Tỷ lệ byte văn bản | Target có EOS | Cửa sổ T=128 |
|---|---:|---:|---:|---:|
| Train | 2.031 | 89,386% | 2.147.023 | 18.004 |
| Validation | 126 | 5,277% | 119.909 | 1.030 |
| Test | 124 | 5,337% | 123.408 | 1.055 |

Tổng 2.281 bài, 1.486 nhóm. Kiểm tra ID trùng, text trùng và nhóm xuyên split đều bằng 0. Audit khuôn câu của A giảm từ **67 nhóm xuyên split ở v1 xuống 0 ở v2**. Tokenizer mới học riêng trên train v2, vocab 8192, BOS/EOS/PAD = 0/1/2; round-trip toàn bộ 2.281 bài đạt. DataLoader đã đối chiếu mọi target, EOS và padding trên cả ba split.

Bigram chọn `k=20`, `alpha=0.1` bằng validation; test v2 đạt NLL **5,300861**, PPL **200,509413** trên **123.408 target**, lưu tại `outputs/ngram-v2-grouped/test.json`. Bigram v1 chạy lại đạt đúng PPL 189,567248. Không so trực tiếp hai PPL như cùng benchmark vì tokenizer và tập chấm đã đổi.

## Quy tắc và giới hạn

Chuẩn hóa NFC; với bài ngắn dưới 250 ký tự có tiêu đề xuất hiện nguyên văn trong text, thay mọi lần xuất hiện của tiêu đề bằng cùng một ký hiệu rồi gộp khoảng trắng. Các bài cùng khuôn nằm trọn trong một split. Bài còn lại được nhóm theo hash text. Xếp nhóm theo kích thước, dùng seed 42 để phân xử, phân bổ nhằm cân bằng sai số tương đối của số bài và byte UTF-8 so với mục tiêu 90/5/5.

Không tách nhóm để ép tỷ lệ đúng tuyệt đối. Bản thử đầu tiên đã bị loại vì validation/test chỉ nhận khoảng 1,1% byte mỗi tập; bản hiện hành đã sửa hàm cân bằng và có regression test cho corpus nhiều bài ngắn xen bài dài. Cân bằng bằng byte trước khi học tokenizer tránh học tokenizer trên holdout chỉ để cân bằng số token.

Quy tắc này xử lý khuôn câu ngắn theo audit của A, **không chứng minh đã loại mọi dạng gần trùng/ngữ nghĩa**. Corpus vẫn là tập con từ 1.024 dòng đầu mỗi shard, không đại diện ngẫu nhiên cho toàn Wikipedia. Dữ liệu nhỏ; cần nêu giới hạn khi diễn giải chất lượng sinh và scaling.

## Tái tạo

Chạy từ gốc repo. Lấy corpus theo [hướng dẫn pipeline dữ liệu](DATA_PIPELINE.md); không thay checksum để chấp nhận dữ liệu khác. Chuẩn bị corpus sạch hoặc ba split v1 trước khi tái tạo v2.

Với clone có manifest/tokenizer v2 nhưng thiếu JSONL, tái tạo split vào thư mục mới, đối chiếu hash với manifest v2 đã lưu rồi chép ba JSONL vào đúng chỗ:

```powershell
python -m data.split_grouped_vi_wikipedia --input outputs/ngay-2/wiki-vi-tap-con-sach.jsonl --output-dir runs/rebuild-v2/splits
```

Có thể thay `--input ...` bằng `--from-v1-splits outputs/ngay-2/splits`. Script xác minh hash từng split và khôi phục thứ tự corpus trước khi chia.

Nếu cần xây lại toàn bộ dataset trong thư mục trên, tiếp tục:

```powershell
python -m data.prepare_grouped_dataset --dataset-dir runs/rebuild-v2
python -m data.audit_dataloader --manifest runs/rebuild-v2/manifest.json --output runs/rebuild-v2/dataloader-audit.json
python -m data.run_ngram_baseline --manifest runs/rebuild-v2/manifest.json --output-dir runs/rebuild-v2/bigram
```

Splitter và tokenizer builder từ chối ghi đè. Tokenizer học lại có thể khác byte theo môi trường thư viện; khi so sánh cùng benchmark hãy dùng tokenizer đóng băng, không tự thay hash tham chiếu.

## Xác minh dữ liệu

```powershell
python -m data.audit_dataloader --manifest outputs/v2-grouped/manifest.json --output runs/verification-v2/dataloader-audit.json
python -m data.run_ngram_baseline --manifest outputs/v2-grouped/manifest.json --output-dir runs/verification-v2/bigram
python -m unittest discover -s tests -v
```

`NextTokenDataset` nhận `manifest_path`; audit/bigram nhận `--manifest`. Mặc định cũ vẫn là v1 để tương thích A/B. Config C chỉ rõ v2. Không trộn tokenizer, checkpoint, loss hoặc PPL hai phiên bản.

Manifest trong `splits/` mô tả riêng bước chia nên vẫn giữ trạng thái `splits_only_requires_new_tokenizer_and_baseline`. Manifest hoàn chỉnh là `outputs/v2-grouped/manifest.json`, có hash tokenizer/split/audit. Không sửa manifest trung gian đã được dùng hash để đóng băng dataset.

