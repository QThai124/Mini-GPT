# Dựng báo cáo

Nguồn `mini-gpt.tex`, XeLaTeX, Times New Roman/Arial/Consolas. Style ACL và BibTeX lấy từ https://github.com/acl-org/acl-style-files (16/11/2026); giữ nguyên chú thích và nguồn gốc. Dùng chế độ `final` không ẩn danh theo đề môn học; không tuyên bố đây là bài được ACL chấp nhận.

Từ thư mục report chạy XeLaTeX, BibTeX, XeLaTeX hai lần. Bảng `results-table.tex` tái tạo bằng `python -m scripts.analysis.reproduce_course_tables --output outputs/course-tables-new` từ gốc repo, rồi chép bảng đã kiểm vào report; hình lấy từ kết quả thật. PDF nhóm 14 là `output/pdf/Nhom14_DeTai09.pdf`; PDF cũ được giữ riêng.

Không thay số thủ công để làm đẹp kết quả. Khi cập nhật run phải chạy lại kiểm tra/summarizer và dựng lại bảng/hình. Nguồn tham khảo chính được ghi trong `references.bib`.

Bản kỹ thuật ngày 29/11 gồm scaling/validation ba seed, khảo sát cân bằng 432 mẫu, phân tích thiên lệch corpus và chấm lại validation năm bundle. Biểu đồ mới ở `outputs/course-training-analysis-20261129-r2`, tái tạo theo `docs/COURSE_TECHNICAL.md`. Bản đó dài 8 trang, nội dung chính kết thúc trang 6.

Bản nguồn hiện hành thêm bộ đo bách khoa với `gpt-wiki-v4`, mô hình hỏi đáp `gpt-instruction-v5` (chỉ chạy qua dòng lệnh), ứng dụng viết tiếp với đoạn nguồn Wikipedia, hai hướng giảm chi tiết sai không đạt và thí nghiệm thơ lục bát. Đối chứng văn kể và phân tích attention nằm ở phụ lục F. Khi dựng, báo cáo dài 12 trang; nội dung chính kết thúc trang 8, phần sau gồm giới hạn, đóng góp, nguồn dữ liệu, tài liệu tham khảo và phụ lục. Giới hạn 8 trang chỉ tính nội dung chính.
