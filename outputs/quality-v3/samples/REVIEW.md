# Nhận xét toàn bộ mẫu v2/v3

Đã đọc đủ 72 mẫu trong all.md, gồm cả các bản greedy giống nhau giữa ba seed. Đây là nhận xét định tính nội bộ trên bộ prompt nhỏ, không phải đánh giá mù bởi người, không có điểm factual accuracy hoặc fluency tổng hợp.

PPL test giảm 75,54% trên cùng context 128, nhưng chưa có bằng chứng từ các mẫu này rằng mô hình trả lời đúng kiến thức phổ thông. V3 vẫn thường gán sai loại đối tượng, trộn địa danh, bịa số liệu và chuyển chủ đề. Không đổi checkpoint hoặc hyperparameter sau khi xem test/mẫu.

| Prompt | Quan sát qua các seed |
|---|---|
| Hà Nội là | V2 gọi là tỉnh hoặc trộn họ bọ cánh cứng. V3 chuyển sang khuôn bài xã/phường, vẫn ghép sai huyện/tỉnh và số dân. |
| Việt Nam có | Cả hai trộn tên gọi/lịch sử. V3 greedy lặp tên Việt Nam; demo có mẫu chuyển thành tiểu sử một người. |
| Trí tuệ nhân tạo | V2 hay chuyển sang bọ/cây/hạt nhân. V3 có câu giống định nghĩa lĩnh vực hơn ở một số mẫu nhưng vẫn gán sai phim/trình duyệt và diễn giải không đáng tin. |
| Trong tương lai | Cả hai tạo lời giải thích rời rạc. V3 greedy lặp “một số trường hợp”; demo có câu liên quan khoa học nhưng không phát triển luận điểm nhất quán. |
| Mặt Trời là | Cả hai gán sai hành tinh/địa danh. V3 có vùng ngập nước, thành phố hoặc vành đai Kuiper; không đạt kiểm tra kiến thức cơ bản. |
| Máy tính là | Có nhiều cụm đúng miền máy tính hơn các chủ đề khác, nhưng lặp hoặc ghép khái niệm tùy tiện. Chưa phải câu trả lời giải thích đáng tin. |

Tỷ lệ trigram token lặp của greedy tăng từ 35,22% lên 44,89%. Demo giảm về 0% ở cả hai model do cấm lặp trigram, không phải bằng chứng weights học cách tránh lặp. Tất cả mẫu không có U+FFFD do ràng buộc UTF-8. Greedy chỉ có 6 đầu ra khác nhau/model; không xem 18 mẫu gồm các bản lặp là 18 quan sát độc lập.

Quyết định sản phẩm: mở sẵn tab **Tra cứu có nguồn** khi có kho, dùng nguyên văn tài liệu và URL. Tab **Thử mô hình viết tiếp** vẫn cho đối chiếu năm model và sampling, có nhãn nội dung sinh có thể sai. Không trình bày đoạn trích là câu trả lời do GPT tự biết, không dùng bộ query truy hồi thay phép chấm LM. Không tuyên bố mô hình đã đạt chất lượng chatbot/QA chỉ dựa trên PPL.

Muốn nâng chất lượng hội thoại cần một nghiên cứu riêng với dữ liệu chỉ dẫn được kiểm soát nguồn, validation/test độc lập và đánh giá nội dung, không tiếp tục tối ưu trên test v3 đã mở.
