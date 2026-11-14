# Ngày 3 · Việc 2 · DataLoader và padding

DataLoader trả `input_ids` và `targets` là tensor `torch.long` dạng `[B, 128]`. Cửa sổ ngắn được đệm phải bằng `PAD=2` ở đầu vào và `-100` ở target.

| Tập | Cửa sổ | Số batch với B=16 | B của batch cuối | Target hợp lệ |
|---|---:|---:|---:|---:|
| train | 17.487 | 1.093 | 15 | 2.074.425 |
| val | 1.720 | 108 | 8 | 211.095 |
| test | 892 | 56 | 12 | 104.739 |

Đã duyệt cả ba loader để kiểm tra shape, dtype, miền ID, padding phải và mỗi hàng có ít nhất một target hợp lệ. Train shuffle tái tạo được với seed 42. Validation và test duyệt tuần tự và giữ batch cuối.

[Batch mẫu v1](batch-v1.json) là batch thứ 9 của train khi dùng B=2 và seed 42. Hai hàng có lần lượt 3 và 128 target hợp lệ. Với logits giả bằng 0, loss là 9.010913 sau khi bỏ target đệm.

Nạp Dataset một lần cho mỗi tập rồi truyền vào DataLoader.

```python
from data.next_token_dataset import NextTokenDataset
from data.next_token_loader import build_dataloader

train_data = NextTokenDataset("train")
train_loader = build_dataloader(train_data, batch_size=16, seed=42)
batch = next(iter(train_loader))
```

Dùng `NextTokenDataset("val")` hoặc `NextTokenDataset("test")` để tạo loader đánh giá. Mặc định `num_workers=0` cho lần ghép đầu trên Windows.
