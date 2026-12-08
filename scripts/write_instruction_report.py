"""Write the v4 report from audited metrics and retained qualitative reviews."""
from pathlib import Path

from train.common import read_json


def main():
    output = Path('outputs/instruction-v4-results')
    summary = read_json(output / 'summary.json')
    audit = read_json(output / 'run-audit.json')
    lock = read_json(output / 'selection-lock.json')
    review = read_json(output / 'qualitative-review-robust.json')
    assert audit['status'] == 'verified'
    assert review['checkpoint_sha256'] == lock['selected']['sha256']
    lines = ['# Kết quả Mini-GPT v4 — 16/11/2026', '',
        'V4 tiếp tục mô hình do dự án tự huấn luyện để trả lời định nghĩa ngắn và đọc đoạn văn người dùng cung cấp. '
        'Đường sinh câu trả lời dùng trực tiếp trọng số, không tìm kiếm, không đổi câu hỏi thành mẫu có sẵn và không dùng mô hình pretrained bên ngoài. '
        'Các kết quả dưới đây chứng minh mức cải thiện trong hai tác vụ hẹp; chưa chứng minh năng lực trợ lý hội thoại tổng quát.', '',
        '## Bộ test mới của vòng robust', '',
        'Đối chứng là bản diverse đã chốt trước vòng robust. Cả hai model được chấm cùng 128 câu hỏi kiến thức đã học '
        'và 128 bài đọc, mỗi nhóm có tám cách hỏi không xuất hiện trong train hoặc validation mới. '
        'Các ID dùng làm probe không trùng probe cũ; kiến thức của nhóm known vẫn có trong tập huấn luyện. '
        'Nhóm reading cung cấp hai định nghĩa, trong đó có đáp án; đây không phải bài kiểm tra suy luận nhiều bước.', '',
        '| Nhóm | Model | F1 trùng từ | Khớp đáp án chuẩn hóa | Lặp trigram |',
        '|---|---|---:|---:|---:|']
    for kind, title in [('known', 'Kiến thức đã học, cách hỏi mới'), ('reading', 'Đọc đoạn mới')]:
        for key, label in [('baseline_diverse', 'Diverse đối chứng'), ('selected_robust', 'Robust bản sửa')]:
            row = summary['test'][key][kind]
            lines.append(f"| {title} | {label} | {row['token_f1']*100:.2f}% | {round(row['exact_match']*128)}/128 | {row['word_trigram_repeat']*100:.2f}% |")
    lines += ['', '**F1 đo độ trùng từ, không phải tỷ lệ đúng sự thật.** Exact match bỏ khác biệt chữ hoa/dấu câu theo '
        '`evaluate.instruction`; không phải so từng byte. Một đáp án vẫn có thể sai tên hoặc ngày dù F1 cao. '
        'Đáp án Wikipedia cũng không phải bộ nhãn đã được chuyên gia kiểm chứng. Chưa có đánh giá mù nhiều người hoặc lặp nhiều seed cho v4.', '',
        '![So sánh test mới](../outputs/instruction-v4-results/figures/robust-test-comparison.png)', '',
        '## Ảnh hưởng của cách hỏi', '',
        'Mỗi hàng có 16 câu trong từng nhóm; mẫu nhỏ, không suy rộng thành độ chính xác chung.', '',
        '| Cách hỏi | Known F1 đối chứng → mới | Known EM đối chứng → mới | Reading F1 đối chứng → mới |',
        '|---|---:|---:|---:|']
    base = summary['test_by_template']['baseline_diverse']; final = summary['test_by_template']['selected_robust']
    for template in sorted(base['known']):
        a, b = base['known'][template], final['known'][template]
        c, d = base['reading'][template], final['reading'][template]
        lines.append(f"| {template} | {a['token_f1']*100:.1f} → {b['token_f1']*100:.1f} | {round(a['exact_match']*16)} → {round(b['exact_match']*16)} /16 | {c['token_f1']*100:.1f} → {d['token_f1']*100:.1f} |")
    lines += ['', '## Vòng trước thất bại và cách xử lý', '',
        'Vòng balanced có hai ứng viên sáu epoch; chọn candidate-1-last bằng validation, chưa mở test. '
        'Vòng diverse thêm nhiều cách hỏi, chạy sáu pha tổng 32 epoch, chọn phase-6-last sau plateau. '
        'Known validation F1 đạt 77,64%, nhưng test cách hỏi “Cho tôi biết…” chỉ đạt 44,12%, khớp 1/128. '
        'Reading test đạt 90,45%, khớp 65/128. Các đầu ra cho thấy chép cụm hỏi và sai thực thể. '
        'Không dùng điểm validation tốt để che kết quả này.', '',
        'Vòng robust được thiết kế sau khi xem lỗi test diverse. Hai khuôn validation/test cũ được đưa vào train một cách công khai. '
        'Vì vậy test cũ trở thành bằng chứng lịch sử, không còn là test độc lập cho robust. '
        'Vòng robust dùng ID probe và tám khuôn riêng cho mỗi bộ mới, khóa trước huấn luyện. '
        'Chỉ sau khi khóa checkpoint mới sinh đáp án test mới. Config, selection lock và dữ liệu đánh giá của từng vòng nằm trong `outputs/instruction-v4-results/evidence/`.', '',
        '## Huấn luyện và lựa chọn', '',
        'GPT 12 lớp, 6 head, d_model 384, 27.684.096 tham số, tokenizer BPE 8.192 token, context 256. '
        'Khởi tạo robust từ diverse phase-6-last. Dữ liệu có 11.908 bài Wikipedia 2023, 237.972 mẫu và '
        '9.249.976 answer/EOS targets mỗi epoch. Prompt được mask khỏi loss. Không cắt mẫu quá dài.', '',
        'Huấn luyện trên RTX 5090 với BF16, batch 32 × accumulation 2, deterministic, TF32 tắt. '
        'Pilot chạy liền 20 bước và dừng 8/resume 20 khớp model, optimizer, train metrics và validation. '
        'Pilot chỉ kiểm tính đúng của quy trình, không thay benchmark.', '',
        f"Checkpoint chọn: **{lock['selected']['label']}**, SHA-256 `{lock['selected']['sha256']}`. "
        f"Khóa lúc `{lock['created']}`; lý do dừng `{lock['stop_reason']}`. "
        'Mỗi pha chấm best-NLL và last bằng trung bình F1 known/reading trên validation. '
        'Dừng khi pha tiếp theo tăng dưới 0,005; đây là quy tắc dừng thực nghiệm, không chứng minh tối ưu toàn cục.', '',
        f"Vòng robust đã chi {summary['current_round_answer_targets_spent']:,} answer targets, "
        f"{summary['current_round_training_seconds']/60:.2f} phút huấn luyện chính (không gồm validation, pilot, test và đóng gói). "
        f"Cả ba vòng v4 đã chi {audit['all_candidate_answer_targets_spent']:,} answer targets; "
        f"lineage đi tới model được chọn chứa {audit['selected_v4_answer_targets_in_lineage']:,}. "
        'Hai số khác nhau vì có ứng viên không được chọn và checkpoint best có thể nằm trước cuối epoch. '
        'Ngân sách pretraining v2/v3 được báo riêng, chưa cộng vào đây.', '',
        '![Validation robust](../outputs/instruction-v4-results/figures/robust-validation-progress.png)', '',
        '## Toàn bộ 16 câu thử công khai', '',
        'Bộ câu và tiêu chí đã ghi trước khi chọn model diverse, được giữ nguyên cho robust. '
        'Đây là minh họa công khai, không phải mẫu đại diện hoặc thước đo độ chính xác mù. '
        'Tám định nghĩa đầu đã có trong train. Các câu sau kiểm tra yêu cầu rộng hơn, gồm hội thoại, tính toán, định dạng, tin hiện hành và tên bịa.', '',
        '| Câu hỏi | Đầu ra nguyên bản | Đánh giá |', '|---|---|---|']
    esc = lambda text: str(text).replace('|', '\\|').replace('\n', '<br>')
    for row in review['results']:
        lines.append('| ' + ' | '.join(esc(row[key]) for key in ('question', 'answer', 'review')) + ' |')
    legacy = read_json(output / 'robustness-robust-legacy.json')
    lines += ['', '## Kiểm tra bổ sung và giao diện', '',
        f"Bộ diagnostic cũ 128 câu đạt F1 {legacy['summary']['token_f1']*100:.2f}%, "
        f"khớp {round(legacy['summary']['exact_match']*128)}/128 ở robust; diverse đạt 35,61%, khớp 5/128. "
        'Đây là bộ bổ sung có kết quả diverse đã được xem, không gọi là test mới độc lập của robust và không dùng để chọn checkpoint.', '',
        'Đã thử giao diện Windows thật: chọn mặc định gpt-instruction-v4, sinh câu hỏi Hà Nội, mở đoạn cung cấp, '
        'sinh và lưu nhanh cả hai lượt, đọc lại JSON và kiểm hash checkpoint. Bố cục khi mở ô đoạn giữ đủ nút và trạng thái. '
        'Câu định nghĩa Hà Nội khớp nguồn. **Ví dụ đọc đoạn thất bại về nội dung:** với đoạn “Hà Nội là thủ đô của Việt Nam. '
        'Sao Hỏa là hành tinh thứ tư tính từ Mặt Trời.”, model trả “Hà Nội là thủ đô của Việt Nam là hành tinh thứ tư tính từ Mặt Trời.” '
        'Đây là lỗi trộn hai thực thể, không được coi là demo trả lời đúng. Hồ sơ `gui-validation.json` giữ cả kết quả thành công về thao tác và lỗi nội dung.', '',
        'Chưa xác minh hủy giữa lúc GUI đang sinh hoặc giao diện Linux. API hủy trước sinh đã được kiểm. '
        'Chưa kiểm việc gõ văn bản Unicode tùy ý vào ô Tk; nút ví dụ, đường xử lý đoạn, sinh và lưu đã được thao tác thật.', '',
        '## Bằng chứng, sử dụng và giới hạn', '',
        '- `outputs/instruction-v4-results/summary.json`: số liệu mới và từng khuôn hỏi.',
        '- `outputs/instruction-v4-results/evidence/`: config, metrics từng bước, locks, pilot và mọi đáp án được chấm của cả ba vòng.',
        '- `outputs/instruction-v4-results/run-audit.json`: kiểm bước, target, loss hữu hạn, nguồn, checkpoint cha và tính lại điểm test.',
        '- `outputs/instruction-v4-results/bundle-validation.json`: kiểm logits checkpoint/export, giới hạn ngữ cảnh, greedy, hủy và không gọi tra cứu.',
        '- `outputs/instruction-v4-results/qualitative-review-robust.json`: toàn bộ câu thử và nhận xét; `diverse-round/` giữ kết quả cũ.', '',
        'Chạy bằng `python -m scripts.answer --bundle artifacts/models/gpt-instruction-v4`. '
        'Có thể hỏi định nghĩa hoặc cung cấp đoạn ngắn bằng `--context`; ứng dụng giao diện chỉ có chế độ viết tiếp. '
        'Tab tra cứu có nguồn là chức năng độc lập; không được dùng để tạo điểm test hoặc thay đầu ra của model.', '',
        'V4 chưa phải trợ lý hội thoại tổng quát: không có đủ dữ liệu hội thoại, toán, suy luận nhiều bước hoặc cập nhật sau 2023; '
        'có thể bịa định nghĩa và chưa biết từ chối đáng tin cậy. Đầu ra dài/tên riêng và cách hỏi ngoài miền còn dễ lỗi. '
        'Cải thiện tiếp cần bộ instruction đa dạng có kiểm chất lượng và một vòng đánh giá mới; chỉ lặp thêm dữ liệu định nghĩa hiện tại '
        'không chứng minh sẽ giải quyết các năng lực còn thiếu. Giữ mô hình và kết quả cũ để so sánh, không tự xưng production chatbot.', '',
        'Kiểm tính toàn vẹn gói bằng `python -m scripts.verify_release --root .`; kết quả này chỉ xác nhận nội dung khớp manifest, không thay thế kiểm chất lượng mô hình.', '']
    Path('docs/RESULTS_V4.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Wrote docs/RESULTS_V4.md from audited results')


if __name__ == '__main__':main()
