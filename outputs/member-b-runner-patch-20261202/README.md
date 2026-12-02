# Patch kiểm đầu vào runner đối chứng

Diff riêng từ `0bb7ad39db2942746aca3516ea77a6a3fb235875` đến `6c04105abf597c84c128225d783f0d995ac7c9f3`, chỉ gồm:

- `train/paired_continuation.py`: kiểm tokenizer, hợp đồng batch và tham số chạy theo design.
- `tests/test_paired_inputs.py`: 9 ca hồi quy.

File: `paired-input-validation.patch`, 263 dòng thêm trong hai tệp. SHA256: `0b23be2f606fe4f7d432c78421b88e518b556070b100243fb5dddc3b9a2996c9`.

Đã kiểm `git apply --reverse --check` thành công tại `6c04105`. Kiểm tra này xác nhận patch khớp mã hiện tại, không sửa file hoặc lịch sử Git. Nếu đã có `6c04105` thì không áp dụng lại patch.

Trên bản C chưa có phần sửa, kiểm trước khi áp dụng:

```powershell
git apply --check outputs/member-b-runner-patch-20261202/paired-input-validation.patch
```

Sau khi C review và áp dụng tại nhánh của C, chạy:

```powershell
python -B -m unittest tests.test_paired_inputs tests.test_paired_continuation tests.test_paired_review -v
```

B đã chạy lại ngày 02/12/2026: **18/18 test đạt**, 15,295 giây; Python 3.13.7, PyTorch 2.13.0+cpu. Test resume dùng model nhỏ và dữ liệu fixture, không phải pilot parent trên dữ liệu thật. C cần kiểm lại ở môi trường của mình và khóa source hash cho run mới; giữ nguyên hồ sơ của các run cũ.

Không có tài liệu, output, checkpoint hoặc thay đổi model trong patch này.
