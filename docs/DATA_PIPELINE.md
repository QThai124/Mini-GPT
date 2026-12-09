# Mini-GPT tiếng Việt · Dữ liệu, tokenizer và baseline của manhnguyen

Hai pool VnExpress mới gồm **32 bài văn kể** và **28 bài thuyết minh/nghị luận**, mỗi pool đúng **32.768 target sau packing** (128 block × 256). Có hồ sơ nguồn, quyết định toàn bộ 100 bài, đối chiếu 49 nhóm train được gửi kèm, manifest, thống kê và lệnh dựng lại từ ZIP nguồn riêng. [Cách dùng và giới hạn đối chứng](../datasets/paired-news-20261202/README.md).

Bản 100M là **kho nền**, giữ nguyên theo thống nhất nhóm. Hai pool tin tức có nguồn riêng để làm đối chứng; kho nền chỉ dùng cho thí nghiệm khác khi nhóm chốt. Các nguồn phụ giúp đa dạng ngôn ngữ/thể loại của kho nền, chưa có bằng chứng chúng cải thiện lỗi viết tiếp. Lô 12 truyện Global African Storybook bên dưới là phần phụ.

Bản mở rộng ngày 02/12/2026 có 99.999.991 token train, dùng tokenizer gốc và val/test v3. Chạy `python -m data.restore_diverse_vi` từ thư mục gốc để khôi phục. [Nguồn, kiểm tra và cách tích hợp bản mới](data/DIVERSE_VI_100M.md)

[Tải ZIP dữ liệu](https://github.com/QThai124/Mini-GPT/releases/download/data-manhnguyen-20261202/mini-gpt-manhnguyen-data-100m.zip), giải nén vào gốc repo rồi chạy lệnh khôi phục. ZIP đã được tải lại và xác minh SHA-256.

Các số liệu v1 bên dưới là hồ sơ baseline lịch sử.

Lô văn kể đã đọc riêng gồm 25 ứng viên, nhận 12 truyện với 6.060 target, giữ chờ 4 và loại 9. Có raw, ghi công, quyết định từng truyện và kiểm họ bài. [Hồ sơ lô văn kể](../datasets/reviewed-narrative-20261202/README.md)

Môi trường dữ liệu có thể cài từ `requirements-data.txt`. Khi tích hợp model/trainer, dùng môi trường PyTorch của lần chạy tương ứng.

Trong môi trường nhóm đã có PyTorch, cài phụ thuộc dữ liệu và chạy test bằng các lệnh sau. File phụ thuộc dữ liệu giữ runtime PyTorch do nhóm chọn.

```powershell
python -m pip install -r requirements-data.txt
python -m unittest discover -s tests
```

Các test cần bộ trích nguồn sẽ báo skip kèm lệnh cài khi thiếu `pyahocorasick`, `mwparserfromhell` hoặc `pyarrow`.

Pipeline dữ liệu gồm Wikipedia tiếng Việt, tokenizer v1, Dataset/DataLoader và baseline unigram/bigram. Kết quả so sánh LSTM/GPT được trình bày trong `docs/RESULTS_MULTISEED.md`.

## Dữ liệu và tokenizer v1

Dữ liệu đến từ Wikipedia tiếng Việt `20231101.vi` ở revision `859a94672c6c0a0cfd1c19c5506d02e0e4604cda`. Mỗi dòng JSONL gồm `id`, `url`, `title`, `text`. [Ghi công và cách lấy tập con](../outputs/ngay-2/wiki-vi-tap-con-nguon.json), [quy tắc làm sạch](../outputs/ngay-2/bao-cao-lam-sach.md).

| Tập | Tệp | Số bài | Token nội dung | Target dự kiến có EOS |
|---|---|---:|---:|---:|
| Train | `train.jsonl` | 2.052 | 2.072.373 | 2.074.425 |
| Validation | `val.jsonl` | 114 | 210.981 | 211.095 |
| Test | `test.jsonl` | 115 | 104.624 | 104.739 |

Đặt ba tệp JSONL trong `outputs/ngay-2/splits/` theo hướng dẫn bên dưới. [Manifest v1](../outputs/ngay-2/manifest-v1.json) ghi checksum, số bài và ID đặc biệt. Danh sách ID từng tập, seed `42` và kết quả kiểm tra trùng theo ID/hash nằm trong [manifest chia tập](../outputs/ngay-2/splits/manifest-chia-tap.json). [Báo cáo kiểm tra tokenizer v1](../outputs/ngay-2/tokenizer-v1/bao-cao-kiem-tra-v1.md) ghi số byte, phép kiểm tra giải mã và cách nạp tokenizer.

### Quy ước tích hợp

- Nạp [tokenizer v1](../outputs/ngay-2/tokenizer-v1/tokenizer.json) qua `load_text_tokenizer`. Hàm mã hóa chuỗi `<bos>`, `<eos>` hoặc `<pad>` trong prompt như văn bản thường. Dataset chèn các ID điều khiển khi cần.
- Cấu hình `vocab_size=8192`, `BOS=0`, `EOS=1`, `PAD=2` và `T=128`. `input_ids` và `targets` có dạng `[B, T]`, dtype `torch.long`. Model trả logits `[B, T, 8192]`.
- Mã hóa từng bài thành `[BOS, ..., EOS]`. Dùng cửa sổ dài tối đa `T+1` với bước `T`. Dataset dịch `targets` một token. Đệm bên phải bằng `PAD` cho đầu vào và `-100` cho target. Trainer dùng `ignore_index=-100` và đối chiếu tổng target hợp lệ với bảng trên.
- Kiểm tra số tham số thực tế của GPT khi dùng vocab v1, theo yêu cầu đề bài khoảng 10–30 triệu tham số. Lần tích hợp cần model hoặc `forward`, trainer và lệnh chạy thử 20–50 bước.

```python
from data.vi_tokenizer import load_text_tokenizer

tokenizer = load_text_tokenizer("outputs/ngay-2/tokenizer-v1/tokenizer.json")
ids = tokenizer.encode("Đà Nẵng có nắng.", add_special_tokens=False).ids
```

### Chuẩn bị dữ liệu từ bản clone

Chạy lệnh từ thư mục dự án với [môi trường Python bên dưới](#chạy-thử-trên-windows). Đặt ba tệp corpus JSONL vào `outputs/ngay-2/splits/` theo đúng manifest trước khi chạy. Lệnh sau đối chiếu checksum với tokenizer và manifest.

```powershell
.\.venv\Scripts\python.exe -B .\data\freeze_vi_dataset.py
```

Nếu cần tải lại dữ liệu, chạy các lệnh sau trên PowerShell. Hai script lấy mẫu và chọn tập con đọc đúng snapshot từ Hugging Face. Bước chọn tập con dùng tokenizer thử đã có trong repo để tính ngân sách lấy mẫu. Bước cuối đối chiếu ba split với tokenizer v1.

```powershell
.\.venv\Scripts\python.exe -m pip install "huggingface-hub==2.4.0" "pyarrow==26.0.1"
.\.venv\Scripts\python.exe -B .\data\sample_vi_wikipedia.py
.\.venv\Scripts\python.exe -B .\data\select_vi_wikipedia_subset.py
.\.venv\Scripts\python.exe -B .\data\clean_vi_wikipedia.py
.\.venv\Scripts\python.exe -B .\data\split_vi_wikipedia.py
.\.venv\Scripts\python.exe -B .\data\freeze_vi_dataset.py
```

Nếu cần huấn luyện lại tokenizer trên tập train vừa tạo, chạy `train_vi_tokenizer.py`, `audit_vi_tokenizer.py` và `freeze_vi_dataset.py` theo thứ tự.

## DataLoader và baseline

```python
from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader

train_loader = build_dataloader(NextTokenDataset("train"), batch_size=16, seed=42)
val_loader = build_dataloader(NextTokenDataset("val"), batch_size=16)
test_loader = build_dataloader(NextTokenDataset("test"), batch_size=16)
```

Sau khi có ba split, chạy các lệnh dưới đây để ghi kết quả kiểm tra và baseline mới. Train shuffle theo seed, còn validation/test giữ thứ tự và batch cuối. Audit đối chiếu mọi cửa sổ và target sau khi bỏ padding với cặp token gốc của từng bài.

```powershell
.\.venv\Scripts\python.exe -B -m data.audit_dataloader --output outputs/ngay-3/doi-chieu-target-chay-lai.json
.\.venv\Scripts\python.exe -B -m data.run_ngram_baseline --output-dir outputs/ngram-v1-chay-lai
```

Baseline đếm cặp trên train, so sánh `k=1,5,20` trên validation với `alpha=0,1`, lưu mô hình đã chọn rồi mới chấm test. Bộ đếm nén v1 vẫn nằm trong `outputs/ngram-v1`; kết quả validation/test và mẫu sinh v1 ở [hồ sơ lịch sử](https://github.com/QThai124/Mini-GPT/tree/157910fb77d59c784e569f2393d99563928df296/outputs/ngram-v1). Đọc `test.json` để lấy NLL/PPL, số target, cấu hình, thời gian và checksum. Kết quả test đã xác minh là PPL 189,567 trên 104.739 target. [Báo cáo dữ liệu và baseline](../outputs/bao-cao-manhnguyen.md).

## Bộ mẫu ngày 1

Bản `trial-day-1` dùng để kiểm tra đầu vào của model và trainer. Corpus gồm 30 bài Wikipedia tiếng Việt. Tokenizer thử học từ 27 bài và dành 3 bài riêng để kiểm tra.

### Tệp của bản thử

| Tệp | Nội dung |
|---|---|
| `outputs/ngay-1/wiki-vi-mau-tho.jsonl` | 30 bài thô do `data/sample_vi_wikipedia.py` tạo. |
| [Ghi chú nguồn](../outputs/ngay-1/wiki-vi-mau-tho-nguon.md) | Snapshot `20231101.vi`, revision đã ghim, cách chọn bài, ghi công và SHA-256. |
| [Tokenizer thử](../outputs/ngay-1/tokenizer-thu/tokenizer.json) | Byte-level BPE. Chuẩn hóa xuống dòng về LF và Unicode về NFC. |
| [Batch mẫu](../outputs/ngay-1/tokenizer-thu/batch-mau.json) | Hai mảng `input_ids` và `targets` để nạp thành tensor. |
| [Thông số bản thử](../outputs/ngay-1/tokenizer-thu/thong-so-thu.json) | Phiên bản thư viện, kích thước vocab, ID đặc biệt, nguồn từng hàng và checksum. |

### Quy ước ghép model và trainer của bản thử

- Mỗi tensor có dạng `[B, T]`, kiểu `torch.long`. Batch mẫu có `B=2`, `T=128`. Model trả logits `[B, T, V]` với `V=8192` cho tokenizer đi kèm gói.
- ID đặc biệt của bản thử là `BOS=0`, `EOS=1`, `PAD=2`. Dữ liệu đầu vào dùng ID `PAD` ở phần đệm bên phải. Target đệm dùng `-100` để `cross_entropy` bỏ qua.
- Dữ liệu đã dịch nhãn một token. Logits tại vị trí `t` được chấm với `targets[:, t]`. Hàng thứ nhất có 128 target hợp lệ. Hàng thứ hai có 22 target hợp lệ, gồm `EOS`, và 106 vị trí đệm. Tổng cộng có 150 target được chấm.
- Đọc `vocab_size` và ID đặc biệt từ thông số của đúng tokenizer đang dùng. Nạp tệp `tokenizer.json` đi kèm để dùng cùng ánh xạ token cho lần ghép thử.

### Chạy thử trên Windows

Môi trường đã kiểm tra là Python 3.12.14 x64, PyTorch 2.15.0 bản CPU và `tokenizers` 0.23.3. Từ thư mục gốc repository, nếu cần tạo môi trường mới, dùng Python 3.12 và chạy các lệnh sau trong PowerShell. Nếu đã có `.venv` của dự án, dùng Python trong môi trường đó.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install "tokenizers==0.23.3"
```

Đoạn sau kiểm tra dữ liệu và tensor đầu vào. Thay `logits` giả bằng đầu ra model khi tích hợp.

```powershell
@'
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

folder = Path("outputs/ngay-1/tokenizer-thu")
meta = json.loads((folder / "thong-so-thu.json").read_text(encoding="utf-8"))
raw = json.loads((folder / "batch-mau.json").read_text(encoding="utf-8"))
batch = {key: torch.tensor(value, dtype=torch.long) for key, value in raw.items()}
tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))

x, y = batch["input_ids"], batch["targets"]
assert x.shape == y.shape == tuple(meta["batch_shape"])
assert tokenizer.get_vocab_size() == meta["vocab_size"]
ignore_index = meta["ignore_index"]
assert (y != ignore_index).sum().item() == meta["scored_targets"]

logits = torch.zeros((*x.shape, meta["vocab_size"]), dtype=torch.float64)
loss = torch.nn.functional.cross_entropy(
    logits.flatten(0, 1), y.flatten(), ignore_index=ignore_index
)
print(f"batch={tuple(x.shape)}, dtype={x.dtype}, loss={loss.item():.6f}")
'@ | .\.venv\Scripts\python.exe -
```

Kết quả mong đợi với logits giả bằng 0 là `batch=(2, 128), dtype=torch.int64, loss=9.010913` (xấp xỉ).

### Tạo lại dữ liệu mẫu và batch

Nếu chưa có corpus mẫu, chạy `sample_vi_wikipedia.py` như ở phần chuẩn bị dữ liệu. Lệnh sau tạo tokenizer thử và batch từ corpus đó.

```powershell
.\.venv\Scripts\python.exe .\data\build_trial_batch.py --output-dir outputs/ngay-1/tokenizer-thu-chay-lai
```
