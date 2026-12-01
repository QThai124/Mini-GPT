# Khảo sát decoding cố định

52 mẫu, checkpoint seed42 cố định, CPU torch2.10.0, tối đa48token/prompt. Không chọn mẫu đẹp hoặc tuning bằng test. Bốn prompt và seed42–45 được ghi trước trong design.json.

| Profile | Mẫu | Trigram token lặp trung bình | Ký tự thay thế |
|---|---:|---:|---:|
| demo | 16 | 0.0000 | 0 |
| greedy | 4 | 0.2772 | 0 |
| temperature_0.7 | 4 | 0.0272 | 0 |
| temperature_1.0 | 16 | 0.0122 | 0 |
| temperature_1.3 | 4 | 0.0000 | 0 |
| top_k_40 | 4 | 0.0326 | 0 |
| top_p_0.9 | 4 | 0.0870 | 0 |

Các profile greedy/temperature0.7/1.3/topk/topp chỉ cóGPT-L; temperature1 vàdemo có cả4model. Không so trung bình giữa nhóm khác kiến trúc như một ablation hoàn chỉnh. Tỷ lệ lặp thấp không chứng minh văn bản đúng hoặc mạch lạc.

Ví dụ cố định GPT-L, prompt đầu tiên “Hà Nội là”, seed42:

## greedy

Hà Nội là một tỉnh thuộc tỉnh Quảng Nam, Việt Nam, Việt Nam, Việt Nam, Việt Nam.

Năm 2018, tỉnh Quảng Nam có tổng diện tích 1.540.000 ha, chiếm khoảng 1.000 ha, trong đó


## temperature_1.0

Hà Nội là một tỉnh hành chính, còn là một tỉnh bằng sông Hồng, tỉnh thành Việt Nam.

Ngày 5 tháng 11 năm 1997, tỉnh lỵ Đà Nẵng được chia thành 3 tỉnh: Tân Chài thành 2 huyện Văn Gianh, Tịnh


## demo

Hà Nội là một tỉnh của Việt Nam, là một trong họ Dytiscidae.

Trong hệ thống sông Mê Kông, Việt Nam được chia thành hai nhánh: các khu vực có diện tích đất khác nhau từ 8 đến 10.500 mét,5 

Cả ba mẫu đều sai thông tin hoặc đổi chủ đề. Chế độdemo giúp mã hóa/giảm lặp, không sửa tri thức mô hình. Toàn bộ52mẫu tại outputs/sampling-study/samples.md.
