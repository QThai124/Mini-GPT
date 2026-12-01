"""Write the v3 results table from the completed audit, without editing history."""
from pathlib import Path

from train.common import read_json


def main():
    audit=read_json('outputs/quality-v3/run-audit.json')
    assert audit['status']=='verified'
    selected=audit['selection']['selected'];test=audit['test']
    old=test['baseline-test-common128'];new=test['selected-test-common128'];native=test['selected-test-native']
    lines=['# Kết quả cải thiện v3 trên RTX 5090','',
        f"Trên cùng test v3 và context 128, PPL của GPT-L giảm từ **{old['perplexity']:.6f}** xuống **{new['perplexity']:.6f}**, tương ứng **{audit['common128_test_ppl_reduction_fraction']:.2%}**. Model cuối dùng context {selected['context']} và đạt test PPL {native['perplexity']:.6f} ở context này. Đây là khả năng dự đoán token; không phải tỷ lệ trả lời đúng.",'',
        '![Tiến bộ validation và phép so cùng test](../output/figures/quality-v3.png)','',
        '## Thiết kế và dữ liệu','',
        'V3 quét đủ 1.288.680 dòng của bốn shard Wikipedia 20231101.vi tại revision `859a94672c6c0a0cfd1c19c5506d02e0e4604cda`. Loại mọi ID v2 và đoạn chuẩn hóa dài ≥160 ký tự chung với v2. Nhóm theo đoạn trùng và khuôn mở đầu trước chia. Audit không phát hiện đoạn dài chung giữa train/val/test; chưa bảo đảm loại mọi trùng lặp ngữ nghĩa.','',
        '| Split | Bài | Target gồm EOS |','|---|---:|---:|','| Train | 22.043 | 34.640.415 |','| Validation | 458 | 644.994 |','| Test | 489 | 749.144 |','',
        'Giữ tokenizer v2 8.192 token. GPT-L 12 lớp, 6 head, d_model 384, dropout 0,1. Khởi tạo weights từ GPT-L v2 seed 42 best, tạo optimizer/RNG/lịch LR mới. Context 256 có 27.684.096 tham số, giữ nguyên 128 vị trí đầu. Không gọi đây là một phép train từ đầu độc lập.','',
        'Hai context 128/256 đều học 2 epoch với LR 1,5e-4, batch 32/16, tích lũy 2. Chọn context bằng validation rồi khởi tạo từ best thêm các pha 2 epoch với LR 7,5e-5/5e-5/3e-5/2e-5/1,5e-5/1e-5/5e-6. Mỗi pha có seed riêng bằng 2025 + số pha và optimizer mới. Trước test đã tăng trần từ 8 lên 16 epoch vì validation còn cải thiện rõ. Dừng khi cải thiện validation PPL dưới 1%, hoặc chạm trần. Mọi quyết định và hash lưu trong design-lock.','',
        '## Tất cả ứng viên','',
        '| Context | Pha | Updates | Best step | Val NLL | Val PPL | Giây trainer | Peak VRAM GiB |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in audit['runs']:
        lines.append(f"| {r['context']} | {r['phase']} | {r['updates']} | {r['best_step']} | {r['validation_nll']:.6f} | {r['validation_ppl']:.6f} | {r['trainer_seconds']:.3f} | {r['peak_vram_bytes']/2**30:.3f} |")
    lines += ['',f"Mỗi hàng học đủ 69.280.830 target. Tổng ngân sách tất cả ứng viên: **{audit['total_training_targets_all_candidates']:,} target**. Lineage weights cuối chứa **{audit['selected_lineage_v3_targets']:,} target v3**, cộng **{audit['selected_lineage_v2_targets']:,} target v2** từ checkpoint khởi tạo. Do lấy best thay vì last, lineage có thể ít hơn số target đã chi.",'',
        f"Chọn pha **{selected['phase']}**, context **{selected['context']}**, minimum validation NLL trong toàn bộ ứng viên. Lý do dừng: `{audit['selection']['stop_reason']}`. Khóa lúc `{audit['selection']['locked_utc']}` trước khi mở test v3. Checkpoint SHA256: `{audit['selection']['checkpoint_sha256']}`.",'',
        'Thời gian trainer gồm validation nội bộ, không phải benchmark inference hay tổng thời gian chuẩn bị/tải dữ liệu. Peak VRAM là allocator PyTorch, không phải toàn bộ bộ nhớ GPU trong nvidia-smi. Chỉ một nhánh tiếp tục huấn luyện v3; chưa lặp lại nhiều seed cho toàn bộ quá trình v3.','',
        '## Test sau khi khóa lựa chọn','',
        '| Model | Context chấm | NLL | PPL | Target |','|---|---:|---:|---:|---:|',
        f"| GPT-L v2 seed 42 | 128 | {old['mean_nll']:.6f} | {old['perplexity']:.6f} | 749.144 |",
        f"| GPT-L v3 | 128 | {new['mean_nll']:.6f} | {new['perplexity']:.6f} | 749.144 |",
        f"| GPT-L v3 | {selected['context']} | {native['mean_nll']:.6f} | {native['perplexity']:.6f} | 749.144 |",'',
        'Hai hàng context 128 có cùng provenance đánh giá, bao gồm manifest/tokenizer/split/window. Context 256 thay cửa sổ, nên báo riêng. Không so trực tiếp các số trên với PPL 85,635 của benchmark v2 khác tập test. Phép chấm transfer giữ provenance huấn luyện gốc và ghi provenance đánh giá riêng.','',
        '## Mẫu sinh cố định','',
        'Thiết kế khóa trước final: 6 prompt × 3 seed × 2 chế độ × 2 model = 72 mẫu, tối đa 64 token mới. Toàn bộ tại `outputs/quality-v3/samples/all.md` và `all.json`. Greedy lặp kết quả khi đổi seed; không xem các bản lặp là quan sát độc lập.','',
        '| Model | Chế độ | Mẫu | Tỷ lệ trigram lặp trung bình | Ký tự U+FFFD |','|---|---|---:|---:|---:|']
    for r in read_json('outputs/quality-v3/samples/summary.json'):
        lines.append(f"| {r['model']} | {r['profile']} | {r['samples']} | {r['mean_token_trigram_repeat']:.2%} | {r['replacement_characters']} |")
    lines += ['', 'Chế độ demo dùng T 0,8, top-k 40, top-p 0,9, repetition penalty 1,15, cấm lặp trigram và UTF-8 hợp lệ. Các ràng buộc giảm lặp/mã lỗi không làm đầu ra đúng sự thật và không đổi PPL benchmark. CPU latency mỗi mẫu lưu trong JSON, không thay benchmark huấn luyện 5090. Nhận xét nội dung sau khi đọc đủ mẫu ở `outputs/quality-v3/samples/REVIEW.md`.','',
        '## Sản phẩm và bằng chứng kiểm tra','',
        'Ứng dụng có tab viết tiếp và tab tra cứu nguyên văn. Kho tham khảo 226.145 bài / 596.919 đoạn, loại 947 ID val/test v3, không dùng cho training hoặc LM test. Bộ 230 query truy hồi đạt 100/100 tiêu đề có dấu top 1, 99/100 không dấu top 1, 100/100 không dấu top 3. 20 chủ đề đạt 19 ban đầu, 20 sau sửa alias; kết quả sau là regression đã xem câu hỏi. 222/222 đoạn/URL khớp corpus. Xem `REFERENCE_SEARCH.md` để biết phạm vi và giới hạn.','',
        'Audit đầy đủ: `outputs/quality-v3/run-audit.json`. Checkpoint/log lớn ở `runs/quality-v3*`, bản ghi nhỏ trong `outputs/quality-v3/evidence`. `bundle-validation.json` kiểm logits checkpoint/gói xuất, context, seed và cancel. `release-acceptance.json` ghi nghiệm thu gói sạch sau đóng gói.','',
        'Môi trường: RTX 5090, driver 595.76, WSL Ubuntu 24, Python 3.12.3, torch 2.10.0+cu128, CUDA 12.8, NumPy 2.5.4, tokenizers 0.23.3. Train BF16, eval FP32, 2 CPU thread, deterministic, TF32 tắt, cuDNN bật. Pilot chạy liên tục 20 bước so với dừng 8 rồi resume đến 20 khớp model, optimizer, train metrics và validation.','',
        'Nguồn train SHA256 `c3715b77896072a6548ec0260bb8b2ae2006b8d2972634fefb0734e26ad1210b` được giữ nguyên trong khi huấn luyện. Mã demo tiếp tục cải thiện riêng. Không commit/push/merge hoặc thay dữ liệu/model gốc A/B. Bản 1.0.0 và báo cáo/slide v2 giữ nguyên.','']
    Path('docs/RESULTS_V3.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Wrote docs/RESULTS_V3.md from audited data')


if __name__=='__main__':main()
