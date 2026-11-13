# Làm sạch tập con Wikipedia tiếng Việt

- Số bài đầu vào **2,289**. Giữ lại **2,281**. Loại **8**.
- Số byte trường `text` trước và sau lần lượt là **11,502,429** và **11,464,162**.
- Ngưỡng tối thiểu **80 ký tự** sau làm sạch. Trong dữ liệu thô có 240 bài dưới 100 ký tự, gồm nhiều bài ngắn còn nội dung.
- Loại do rỗng sau làm sạch **0**. Loại do còn dưới 80 ký tự **8**.
- SHA-256 đầu vào `b1da48e88dec65a4942fcff4056b0dbfa177651c7977e4ce0103a41ae4c9c63e`. SHA-256 đầu ra `cec672c50bed3705b34ceb98a7ece7f372b45574eb77c0c27bf7d6e1c6c8b29d`.

Chuẩn hóa UTF-8, NFC và xuống dòng về LF. Bỏ một số ký tự vô hình đã gặp, chú thích `<ref>` có cấu trúc hoàn chỉnh, bảng wiki có đủ dấu mở/đóng và template metadata đã nhận diện. Giữ phần văn bản của trích dẫn và liên kết khi nhận diện được. Bảng wiki và dòng tệp ảnh/danh mục được loại khỏi corpus văn xuôi. Giữ hoa/thường, dấu tiếng Việt, dấu câu, số trong đoạn văn và ngắt đoạn. Giữ thẻ HTML trong ví dụ mã và ký hiệu khoa học. [Cú pháp bảng](https://www.mediawiki.org/wiki/Help:Tables), [cú pháp chú thích](https://www.mediawiki.org/wiki/Help:Cite).

| Quy tắc | Số bài có thay đổi |
|---|---:|
| NFC hoặc xuống dòng | 0 |
| Ký tự điều khiển/vô hình | 33 |
| Chú thích hoặc comment | 5 |
| Bảng wiki | 18 |
| Template thông tin/điều hướng | 3 |
| Template trích dẫn hoặc nowrap | 4 |
| Dòng danh mục/tệp ảnh hoặc dấu đóng rời | 5 |
| Liên kết wiki | 0 |
| Khoảng trắng cuối dòng hoặc biên bài | 1,886 |

Sau làm sạch còn **5 bài** có dấu hiệu wiki cần xem lại. Pipeline giữ các đoạn chưa xác định được ranh giới để tránh xóa văn xuôi. Còn 16 bài chứa chuỗi giống thẻ HTML, gồm các ví dụ mã hoặc ký hiệu khoa học.

| ID | Bài còn dấu hiệu wiki |
|---|---|
| 5005 | [Câu lệnh (khoa học máy tính)](https://vi.wikipedia.org/wiki/C%C3%A2u%20l%E1%BB%87nh%20%28khoa%20h%E1%BB%8Dc%20m%C3%A1y%20t%C3%ADnh%29) |
| 3216 | [Lịch sử Hoa Kỳ (1493–1776)](https://vi.wikipedia.org/wiki/L%E1%BB%8Bch%20s%E1%BB%AD%20Hoa%20K%E1%BB%B3%20%281493%E2%80%931776%29) |
| 742 | [Liên Hợp Quốc](https://vi.wikipedia.org/wiki/Li%C3%AAn%20H%E1%BB%A3p%20Qu%E1%BB%91c) |
| 3057 | [Planctomycetes](https://vi.wikipedia.org/wiki/Planctomycetes) |
| 2041 | [Cân bằng nội môi](https://vi.wikipedia.org/wiki/C%C3%A2n%20b%E1%BA%B1ng%20n%E1%BB%99i%20m%C3%B4i) |

## Đối chiếu trước–sau

Bảng có 30 bài, gồm các trường hợp cần rà và mẫu bổ sung chọn theo hash với seed `42`. Các dòng có quy tắc cụ thể trích đoạn ngay trước và sau quy tắc đó. Ký hiệu `↵` biểu diễn xuống dòng.

| ID và bài nguồn | Lý do chọn | Ký tự trước → sau | Trước | Sau | Kết quả |
|---|---|---:|---|---|---|
| [3827 · HQ](https://vi.wikipedia.org/wiki/HQ) | Bài bị loại | 61 → 61 | HQ có thể là từ viết tắt của: ↵  ↵ hải quan ↵ hải quân ↵ Hàn Quốc ↵  ↵ HQ | HQ có thể là từ viết tắt của: ↵  ↵ hải quan ↵ hải quân ↵ Hàn Quốc ↵  ↵ HQ | Loại · Quá ngắn |
| [779 · Chiến tranh Việt Nam](https://vi.wikipedia.org/wiki/Chi%E1%BA%BFn%20tranh%20Vi%E1%BB%87t%20Nam) | Chú thích | 189,730 → 189,499 | …m kết chấp thuận chính thức.&lt;ref name=&quot;Đại cương 125&quot;&gt;Lê Mậu Hãn (chủ biên), Trần Bá Đệ, Nguyễn Văn Thư..., Đại cương Lịch sử Việt Na… | …m kết chấp thuận chính thức. Tới Hiệp định Paris 1973, tất cả các bên tham gia bao gồm Mỹ, Việt Nam Dân chủ Cộng hòa, Cộng hòa miền N… | Giữ |
| [4073 · Bắc Bộ](https://vi.wikipedia.org/wiki/B%E1%BA%AFc%20B%E1%BB%99) | Bảng wiki | 27,561 → 23,071 | …ia các tỉnh thành Việt Nam. ↵ {&#124;class= &quot;wikitable&quot; ↵ &#124;- ↵ !width= &quot;1%&quot; &#124;STT ↵ !width= &quot;16%&quot; &#124;Tỉnh thành  ↵ !width= &quot;18%&quot; &#124;Thủ phủ ↵ !width= &quot;5%&quot; … | …ia các tỉnh thành Việt Nam. ↵  ↵  ↵ Văn hoá ↵  ↵ Ngày nay, khi có các công trình nghiên cứu và khảo sát về các hình mẫu hoa văn trên trống đồng… | Giữ |
| [4997 · Nhà Nguyễn](https://vi.wikipedia.org/wiki/Nh%C3%A0%20Nguy%E1%BB%85n) | Template trích dẫn | 115,239 → 115,159 | …ản năm 1971 cũng cho rằng: ↵  ↵ {{cquote&#124;Triều Nguyễn là vương triều phong kiến cuối cùng dựng lên bằng một cuộc chiến tranh phản cách mạ… | …ản năm 1971 cũng cho rằng: ↵  ↵ Triều Nguyễn là vương triều phong kiến cuối cùng dựng lên bằng một cuộc chiến tranh phản cách mạng nhờ th… | Giữ |
| [5065 · Đồng](https://vi.wikipedia.org/wiki/%C4%90%E1%BB%93ng) | Template thông tin | 24,417 → 24,343 | {{dablink&#124;Xem các nghĩa khác của đồng tại Đồng (định hướng).}}Đồng là nguyên tố hóa học trong bảng tuần h… | Đồng là nguyên tố hóa học trong bảng tuần hoàn nguyên tố có ký hiệu là Cu (từ tiếng Latinh: cuprum), có s… | Giữ |
| [4353 · Liên Xô](https://vi.wikipedia.org/wiki/Li%C3%AAn%20X%C3%B4) | Ký tự vô hình | 197,741 → 197,647 | … 60.000 km (37.000 mi), hay [U+200B] chu vi của Trái Đất. Hai phần ba số đó là đường biên giới trên biển. Liên Xô giáp với Afghanistan, Trun… | … 60.000 km (37.000 mi), hay  chu vi của Trái Đất. Hai phần ba số đó là đường biên giới trên biển. Liên Xô giáp với Afghanistan, Trung… | Giữ |
| [3293 · Pêtamét](https://vi.wikipedia.org/wiki/P%C3%AAtam%C3%A9t) | Dòng metadata wiki | 915 → 883 | …ánh sáng ↵ Parsec ↵  ↵ Tham khảo ↵  ↵ ]] ↵  ↵ [[Thể loại:Đơn vị đo chiều dài ↵  ↵ nl:Petameter | …ánh sáng ↵ Parsec ↵  ↵ Tham khảo ↵  ↵  ↵  ↵  ↵  ↵ nl:Petameter | Giữ |
| [5005 · Câu lệnh (khoa học máy tính)](https://vi.wikipedia.org/wiki/C%C3%A2u%20l%E1%BB%87nh%20%28khoa%20h%E1%BB%8Dc%20m%C3%A1y%20t%C3%ADnh%29) | Markup chưa hoàn chỉnh | 2,267 → 2,259 | …o ↵  ↵ Xem thêm ↵ tiến học hacker ↵ [[Chỉ thị (máy tính)&#124;Mệnh lệnh ↵  ↵ Khái niệm ngôn ngữ lập trình ↵ Tuyên bố | …o ↵  ↵ Xem thêm ↵ tiến học hacker ↵ [[Chỉ thị (máy tính)&#124;Mệnh lệnh ↵  ↵ Khái niệm ngôn ngữ lập trình ↵ Tuyên bố | Giữ |
| [4797 · CSS](https://vi.wikipedia.org/wiki/CSS) | Ví dụ HTML/CSS | 5,193 → 5,183 | …ịnh bằng thuộc tính style: ↵  ↵ &lt;span style=&quot;font-weight:bold; text-decoration:underline; color:#FF0000;&quot;&gt;Đoạn text cần in đậm, gạch chân… | …ịnh bằng thuộc tính style: ↵  ↵ &lt;span style=&quot;font-weight:bold; text-decoration:underline; color:#FF0000;&quot;&gt;Đoạn text cần in đậm, gạch chân… | Giữ |
| [3216 · Lịch sử Hoa Kỳ (1493–1776)](https://vi.wikipedia.org/wiki/L%E1%BB%8Bch%20s%E1%BB%AD%20Hoa%20K%E1%BB%B3%20%281493%E2%80%931776%29) | Bài dài | 102,485 → 102,463 | … trong chiến tranh. ↵  ↵ Tân Anh  ↵  ↵ Thuộc địa thành công kế tiếp của Anh được thành lập với mục đích khác. Thuộc địa này được thành lập bở… | … trong chiến tranh. ↵  ↵ Tân Anh ↵  ↵ Thuộc địa thành công kế tiếp của Anh được thành lập với mục đích khác. Thuộc địa này được thành lập bởi… | Giữ |
| [4022 · Ngữ tộc Celt](https://vi.wikipedia.org/wiki/Ng%E1%BB%AF%20t%E1%BB%99c%20Celt) | Mẫu ngẫu nhiên theo hash | 1,150 → 1,149 | …g nhóm hải đảo. ↵  ↵ Tham khảo ↵  ↵   ↵ Ngữ hệ Ấn-Âu | …g nhóm hải đảo. ↵  ↵ Tham khảo ↵  ↵  ↵ Ngữ hệ Ấn-Âu | Giữ |
| [1586 · Sao Hỏa](https://vi.wikipedia.org/wiki/Sao%20H%E1%BB%8Fa) | Mẫu ngẫu nhiên theo hash | 66,504 → 66,466 | …uống và khám phá. ↵  ↵ Tổng quan  ↵ Cho đến khi tàu Mariner 4 lần đầu tiên bay ngang qua Sao Hỏa vào năm 1965, đã có nhiều suy đoán về sự c… | …uống và khám phá. ↵  ↵ Tổng quan ↵ Cho đến khi tàu Mariner 4 lần đầu tiên bay ngang qua Sao Hỏa vào năm 1965, đã có nhiều suy đoán về sự có… | Giữ |
| [1836084 · Crotalaria rhizoclada](https://vi.wikipedia.org/wiki/Crotalaria%20rhizoclada) | Mẫu ngẫu nhiên theo hash | 143 → 142 | …. ↵  ↵ Chú thích ↵  ↵ Liên kết ngoài  ↵  ↵ R | …. ↵  ↵ Chú thích ↵  ↵ Liên kết ngoài ↵  ↵ R | Giữ |
| [932 · Lá cờ Ohio](https://vi.wikipedia.org/wiki/L%C3%A1%20c%E1%BB%9D%20Ohio) | Mẫu ngẫu nhiên theo hash | 1,021 → 1,021 | Lá cờ Ohio là một cờ đuôi nheo (tiếng Anh: burgee), được chấp nhận vào năm 1902 và được vẽ bởi John Eisen… | Lá cờ Ohio là một cờ đuôi nheo (tiếng Anh: burgee), được chấp nhận vào năm 1902 và được vẽ bởi John Eisen… | Giữ |
| [3630 · Nông lịch](https://vi.wikipedia.org/wiki/N%C3%B4ng%20l%E1%BB%8Bch) | Mẫu ngẫu nhiên theo hash | 24,810 → 24,789 | …hính thức. ↵  ↵ Lịch sử ↵  ↵ Bắt đầu  ↵ Truyền thuyết về sự khởi đầu của lịch Trung Quốc cho rằng lịch này có từ trước thiên niên kỷ 1 TCN. Tru… | …hính thức. ↵  ↵ Lịch sử ↵  ↵ Bắt đầu ↵ Truyền thuyết về sự khởi đầu của lịch Trung Quốc cho rằng lịch này có từ trước thiên niên kỷ 1 TCN. Truy… | Giữ |
| [2268 · Ngũ hành](https://vi.wikipedia.org/wiki/Ng%C5%A9%20h%C3%A0nh) | Mẫu ngẫu nhiên theo hash | 2,602 → 2,600 | …Ghi chú ↵  ↵ Tham khảo ↵  ↵ Đọc thêm  ↵  Feng Youlan (Yu-lan Fung), A History of Chinese Philosophy, volume 2, p. 13. ↵  Joseph Needham, Science … | …Ghi chú ↵  ↵ Tham khảo ↵  ↵ Đọc thêm ↵  Feng Youlan (Yu-lan Fung), A History of Chinese Philosophy, volume 2, p. 13. ↵  Joseph Needham, Science a… | Giữ |
| [5128 · Sách đỏ IUCN](https://vi.wikipedia.org/wiki/S%C3%A1ch%20%C4%91%E1%BB%8F%20IUCN) | Mẫu ngẫu nhiên theo hash | 12,451 → 12,421 | …p. ↵  ↵ Các văn bản đã phát hành  ↵  ↵ Sách đỏ IUCN công bố văn bản năm 2004 (Sách đỏ 2009) vào ngày 17 tháng 11 năm 2004. Văn bản này đã đán… | …p. ↵  ↵ Các văn bản đã phát hành ↵  ↵ Sách đỏ IUCN công bố văn bản năm 2004 (Sách đỏ 2009) vào ngày 17 tháng 11 năm 2004. Văn bản này đã đánh… | Giữ |
| [2719 · Tiếng Pháp](https://vi.wikipedia.org/wiki/Ti%E1%BA%BFng%20Ph%C3%A1p) | Mẫu ngẫu nhiên theo hash | 22,233 → 21,425 | …tại cho đến thế kỷ thứ VI ở [U+200B][U+200B]Pháp, mặc dù đã bị La Mã hóa đáng kể. Cùng tồn tại với tiếng Latinh, tiếng Gaul đã giúp định hình các p… | …tại cho đến thế kỷ thứ VI ở Pháp, mặc dù đã bị La Mã hóa đáng kể. Cùng tồn tại với tiếng Latinh, tiếng Gaul đã giúp định hình các phư… | Giữ |
| [4151 · Ngôn ngữ](https://vi.wikipedia.org/wiki/Ng%C3%B4n%20ng%E1%BB%AF) | Mẫu ngẫu nhiên theo hash | 78,511 → 78,463 | …ra lời nói. Tuy nhiên, kiến [U+200B][U+200B]thức của chúng ta về các cơ sở thần kinh liên quan đến ngôn ngữ vẫn còn rất hạn chế mặc cho những tiến … | …ra lời nói. Tuy nhiên, kiến thức của chúng ta về các cơ sở thần kinh liên quan đến ngôn ngữ vẫn còn rất hạn chế mặc cho những tiến bộ… | Giữ |
| [973125 · Paroster michaelseni](https://vi.wikipedia.org/wiki/Paroster%20michaelseni) | Mẫu ngẫu nhiên theo hash | 156 → 155 | …1908. ↵  ↵ Chú thích ↵  ↵ Tham khảo ↵   ↵  ↵ Bọ nước ↵ Paroster | …1908. ↵  ↵ Chú thích ↵  ↵ Tham khảo ↵  ↵  ↵ Bọ nước ↵ Paroster | Giữ |
| [973030 · Oreodytes productotruncatus](https://vi.wikipedia.org/wiki/Oreodytes%20productotruncatus) | Mẫu ngẫu nhiên theo hash | 160 → 159 | …1944. ↵  ↵ Chú thích ↵  ↵ Tham khảo ↵   ↵  ↵ Bọ nước ↵ Oreodytes | …1944. ↵  ↵ Chú thích ↵  ↵ Tham khảo ↵  ↵  ↵ Bọ nước ↵ Oreodytes | Giữ |
| [1835543 · Crotalaria hoffmannii](https://vi.wikipedia.org/wiki/Crotalaria%20hoffmannii) | Mẫu ngẫu nhiên theo hash | 145 → 144 | …. ↵  ↵ Chú thích ↵  ↵ Liên kết ngoài  ↵  ↵ H | …. ↵  ↵ Chú thích ↵  ↵ Liên kết ngoài ↵  ↵ H | Giữ |
| [2566985 · Obrium oculatum](https://vi.wikipedia.org/wiki/Obrium%20oculatum) | Mẫu ngẫu nhiên theo hash | 95 → 94 | …idae. ↵  ↵ Chú thích ↵  ↵ Tham khảo ↵   ↵  ↵ Obrium | …idae. ↵  ↵ Chú thích ↵  ↵ Tham khảo ↵  ↵  ↵ Obrium | Giữ |
| [1836412 · Danais hispida](https://vi.wikipedia.org/wiki/Danais%20hispida) | Mẫu ngẫu nhiên theo hash | 181 → 181 | Danais hispida là một loài thực vật có hoa trong họ Thiến thảo. Loài này được Baker mô tả khoa học đầu ti… | Danais hispida là một loài thực vật có hoa trong họ Thiến thảo. Loài này được Baker mô tả khoa học đầu ti… | Giữ |
| [4489 · Côn Đảo](https://vi.wikipedia.org/wiki/C%C3%B4n%20%C4%90%E1%BA%A3o) | Mẫu ngẫu nhiên theo hash | 17,743 → 17,738 | …m khảo ↵  ↵ Chú thích ↵  ↵ Thư mục ↵  ↵   ↵   ↵    ↵  . Xem nội dung  ↵  ↵ Huyện đảo Việt Nam ↵ Quần đảo Việt Nam ↵ Cựu thuộc địa và xứ bảo hộ Anh tại châu Á ↵ Đ… | …m khảo ↵  ↵ Chú thích ↵  ↵ Thư mục ↵  ↵  ↵  ↵  ↵  . Xem nội dung ↵  ↵ Huyện đảo Việt Nam ↵ Quần đảo Việt Nam ↵ Cựu thuộc địa và xứ bảo hộ Anh tại châu Á ↵ Đảo Bi… | Giữ |
| [1835962 · Coussarea psychotrioides](https://vi.wikipedia.org/wiki/Coussarea%20psychotrioides) | Mẫu ngẫu nhiên theo hash | 208 → 208 | Coussarea psychotrioides là một loài thực vật có hoa trong họ Thiến thảo. Loài này được C.M.Taylor &amp; Hamm… | Coussarea psychotrioides là một loài thực vật có hoa trong họ Thiến thảo. Loài này được C.M.Taylor &amp; Hamm… | Giữ |
| [2567960 · Ostedes subochreosparsus](https://vi.wikipedia.org/wiki/Ostedes%20subochreosparsus) | Mẫu ngẫu nhiên theo hash | 105 → 104 | …idae. ↵  ↵ Chú thích ↵  ↵ Tham khảo ↵   ↵  ↵ Ostedes | …idae. ↵  ↵ Chú thích ↵  ↵ Tham khảo ↵  ↵  ↵ Ostedes | Giữ |
| [2567993 · Oxathres proxima](https://vi.wikipedia.org/wiki/Oxathres%20proxima) | Mẫu ngẫu nhiên theo hash | 98 → 97 | …idae. ↵  ↵ Chú thích ↵  ↵ Tham khảo ↵   ↵  ↵ Oxathres | …idae. ↵  ↵ Chú thích ↵  ↵ Tham khảo ↵  ↵  ↵ Oxathres | Giữ |
| [2567881 · Orsidis flavosticticus](https://vi.wikipedia.org/wiki/Orsidis%20flavosticticus) | Mẫu ngẫu nhiên theo hash | 103 → 102 | …idae. ↵  ↵ Chú thích ↵  ↵ Tham khảo ↵   ↵  ↵ Orsidis | …idae. ↵  ↵ Chú thích ↵  ↵ Tham khảo ↵  ↵  ↵ Orsidis | Giữ |
| [4271 · Ngữ hệ Kra-Dai](https://vi.wikipedia.org/wiki/Ng%E1%BB%AF%20h%E1%BB%87%20Kra-Dai) | Mẫu ngẫu nhiên theo hash | 5,744 → 5,736 | …uốc gia của Thái Lan và Lào.  ↵  ↵ Khoảng 93 triệu người nói tiếng Tai-Kdai, 60% trong số họ nói tiếng Thái. Ethnologue liệt kê 95 ngôn n… | …uốc gia của Thái Lan và Lào. ↵  ↵ Khoảng 93 triệu người nói tiếng Tai-Kdai, 60% trong số họ nói tiếng Thái. Ethnologue liệt kê 95 ngôn ng… | Giữ |

Chạy lại từ thư mục dự án.

```powershell
.\.venv\Scripts\python.exe -B .\data\clean_vi_wikipedia.py
```
