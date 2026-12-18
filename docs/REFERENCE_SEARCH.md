# Tra cứu có nguồn ngoại tuyến

Công cụ dòng lệnh `scripts.ask` trả đoạn nguyên văn cùng tên bài và URL Wikipedia. Nó không gọi mô hình để viết lại hoặc suy đoán câu trả lời. Có thể dùng công cụ này để đối chiếu câu mô hình sinh với đoạn nguồn.

Ứng dụng viết tiếp dùng cùng kho theo cách khác: tìm bài của chủ thể trong đoạn mở đầu theo tên bài, tên ngắn, tên gọi khác ở câu đầu bài hoặc tên không dấu, rồi đặt đoạn đầu bài trước đoạn mở đầu (`inference/grounding.py`). Thanh trạng thái và tệp kết quả ghi tên bài, URL đã dùng. Kho không dùng để train hoặc chấm perplexity. Cách làm, kết quả trên dev và trên bộ test thứ ba ở [RESULTS_WIKI_EVAL](RESULTS_WIKI_EVAL.md#đọc-đoạn-mở-đầu-bài-wikipedia-trước-prompt); cách tra tên và kết quả đo ở [mục tra tên chủ thể](RESULTS_WIKI_EVAL.md#tra-tên-chủ-thể-gõ-tự-nhiên).

## Kho tài liệu

Kho của gói hiện hành, `wiki-reference-v8`, gồm phần giới thiệu của 227.086 bài, 599.707 đoạn. Nó kèm bảng tên `names.sqlite` (318.902 tên đổi hướng của Wikipedia, tên của 934.061 bài ngắn) và kho câu thân bài `deep.sqlite`, hai thứ ứng dụng viết tiếp dùng để nhận chủ thể và chọn câu. Kho trước, `wiki-reference-v3-alias`, có 226.145 bài, 596.919 đoạn. Nguồn là đủ bốn shard `wikimedia/wikipedia`, cấu hình `20231101.vi`, revision `859a94672c6c0a0cfd1c19c5506d02e0e4604cda`. Mỗi shard đã kiểm hash theo metadata nguồn. URL, attribution và license tags CC BY-SA 3.0/GFDL được giữ lại. Thông tin chốt năm 2023; câu hỏi có dấu hiệu cần thời điểm hiện tại được báo thiếu nguồn cập nhật.

`scripts.prepare_reference_corpus` trích tối đa ba đoạn văn xuôi đầu, bỏ phần tham khảo và các dòng quá ngắn/thiếu chữ. Kho trước loại 947 ID validation/test v3 và bỏ đoạn đầu ngắn hơn 120 ký tự; kho hiện hành giữ các đoạn đầu ngắn và có 941 trong 947 bài đó. Kho không dùng để huấn luyện mô hình. Bài có thể không nằm trong kho nếu ngắn hoặc bị lọc. Đoạn dẫn không bao phủ toàn bộ bài.

Kho sử dụng SQLite FTS5, ưu tiên tên bài chính xác, sau đó tên đồng nghĩa ghi rõ ở đầu bài và đoạn có từ khóa liền nhau. Truy vấn không dấu có thể khớp nhiều tên khác nhau; kết quả ghi tên có dấu để người dùng phân biệt. Kho mở chỉ đọc sau khi kiểm SHA-256. Không có truy vấn mạng tự động.

## Bằng chứng kiểm tra

`outputs/retrieval-study/acceptance-v2` khóa 230 câu trước khi chạy: 100 tên bài chọn theo SHA256(ID), 100 bản không dấu, 20 chủ đề cố định và 10 trường hợp cần từ chối. Bản trước bổ sung bảng tên đồng nghĩa đạt:

| Nhóm | Số câu | Đúng bài đầu | Đúng trong ba bài |
|---|---:|---:|---:|
| Tên chính xác, có dấu | 100 | 100% | 100% |
| Tên không dấu | 100 | 99% | 100% |
| Chủ đề cố định | 20 | 95% | 95% |

Cả 10 trường hợp thời sự/không tìm thấy đều trả trạng thái từ chối dự kiến. Toàn bộ 221 đoạn trả lại đều là chuỗi con nguyên văn của bài nguồn và có đúng URL/tên bài. Tên bài lấy trực tiếp từ corpus nên nhóm 200 câu đo khả năng tìm lại nguồn đã có, không đo hỏi đáp tổng quát.

Một chủ đề bị bỏ sót là “Cacbon”, trong khi nguồn ghi “Carbon hay Cacbon”. Đã bổ sung chỉ mục tên đồng nghĩa từ câu mở đầu, kiểm bằng unit test và trên bài thật; bằng chứng `alias-regression.json`. Đây là sửa hồi quy sau khi xem kết quả, không phải thành tích trên bộ kiểm tra mới chưa thấy. Trường hợp không dấu “Mộ Dung Hoảng/Hoằng” cần ngữ cảnh thêm nên giữ cả hai bài, không đoán ý người hỏi.

Sau sửa alias, chạy lại cùng bộ câu để kiểm hồi quy (`acceptance-final`): 20/20 chủ đề đúng bài đầu, các nhóm khác giữ kết quả; 222/222 đoạn và URL khớp corpus. Nhãn kỳ vọng “Cacbon” được đối chiếu với tên bài nguồn “Carbon”. Đây là phép kiểm hồi quy đã thấy câu hỏi, không phải bộ đánh giá độc lập mới.

## Cách chạy

```powershell
.\.venv\Scripts\python.exe -m scripts.ask "Hà Nội là gì?"
.\.venv\Scripts\python.exe -m scripts.ask "Cacbon là gì?" --output results/cacbon.json
.\.venv\Scripts\python.exe -m scripts.doctor --require-models --require-knowledge
```

Release `assets-gpt-wiki-v5-20261214` cài `artifacts/knowledge/wiki-reference-v8` gồm bốn tệp, tổng khoảng 1,4 GB: `knowledge.sqlite` (đoạn văn, tên bài, URL và chỉ mục FTS5), `names.sqlite` (bảng tên), `deep.sqlite` (kho câu thân bài) và `index.json` (SHA-256 từng tệp, số bài, nguồn, attribution và license tags). Tệp nguồn `articles.jsonl` không đi kèm. Dùng `scripts.build_reference_index` dựng lại vào thư mục mới, không ghi đè kho hiện có. Tìm kiếm theo từ không thay thế kiểm chứng độc lập nội dung Wikipedia và không bảo đảm tài liệu còn đúng ở hiện tại.
