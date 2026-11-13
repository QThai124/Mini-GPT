# Ngày 3 · Việc 1 · Kiểm tra cửa sổ Dataset v1

Mỗi bài bắt đầu bằng BOS và kết thúc bằng EOS. Cửa sổ có tối đa 129 token, bước 128. Dataset trả hai tensor torch.long một chiều dài từ 1 đến 128. Mỗi target là token liền sau trong cùng bài.

| Tập | Bài | Cửa sổ | Cửa sổ ngắn | Target gồm EOS |
|---|---:|---:|---:|---:|
| train | 2.052 | 17.487 | 2.049 | 2.074.425 |
| val | 114 | 1.720 | 113 | 211.095 |
| test | 115 | 892 | 115 | 104.739 |

Đã ghép lại các target theo bài và đối chiếu với tokenizer v1 trên toàn bộ ba tập. Mỗi bài có đúng một EOS ở cuối target. Hai cửa sổ liền nhau trong cùng bài dùng chung một token biên, và bài sau bắt đầu lại bằng BOS.

Ví dụ sáu ID đầu từ bài train ID 973374.

```text
input_ids [0, 3180, 1237, 86, 834, 4479]
targets   [3180, 1237, 86, 834, 4479, 306]
```

Kiểm tra sát biên với T=128 cho bốn bài có 127, 128, 255 và 1 token nội dung. Các cửa sổ lần lượt dài [128], [128, 1], [128, 128] và [2]. Bài có đúng bội số 128 target kết thúc ở cửa sổ đầy. Dataset cũng từ chối dữ liệu có checksum khác manifest.

Nạp Dataset từ thư mục dự án.

```python
from data.next_token_dataset import NextTokenDataset
dataset = NextTokenDataset("train")
first_window = dataset[0]
```

DataLoader sẽ ghép các cửa sổ thành batch và đệm bên phải ở việc 2.
