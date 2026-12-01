# Gói dữ liệu manhnguyen

`diverse-vi-100m/distribution.json` ghi checksum bản train 99.999.991 token đích, tokenizer gốc và val/test v3. Các phần gzip được chia sẻ qua ZIP ngoài lịch sử Git theo phân công. Giải nén ZIP dữ liệu vào gốc repo để có đầy đủ các phần trước khi chạy lệnh khôi phục.

Từ thư mục gốc repository, chạy `python -m data.restore_diverse_vi`. [Hướng dẫn và nguồn dữ liệu](../docs/data/DIVERSE_VI_100M.md)
