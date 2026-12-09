"""Build the v3 report from verified local evidence; keep the historical PDF."""
from pathlib import Path
import json
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak


def main():
    root=Path.cwd()
    audit=json.loads((root/'outputs/quality-v3/run-audit.json').read_text(encoding='utf-8'))
    assert audit['status']=='verified'
    samples=json.loads((root/'outputs/quality-v3/samples/summary.json').read_text(encoding='utf-8'))
    pdfmetrics.registerFont(TTFont('Arial','C:/Windows/Fonts/arial.ttf'))
    pdfmetrics.registerFont(TTFont('ArialBold','C:/Windows/Fonts/arialbd.ttf'))
    navy=colors.HexColor('#14283F');blue=colors.HexColor('#1765A5');muted=colors.HexColor('#526579')
    styles={
        'title':ParagraphStyle('title',fontName='ArialBold',fontSize=27,leading=34,textColor=navy,spaceAfter=18),
        'h1':ParagraphStyle('h1',fontName='ArialBold',fontSize=19,leading=25,textColor=navy,spaceAfter=14),
        'h2':ParagraphStyle('h2',fontName='ArialBold',fontSize=12,leading=17,textColor=blue,spaceBefore=14,spaceAfter=6),
        'body':ParagraphStyle('body',fontName='Arial',fontSize=10,leading=15,textColor=navy,spaceAfter=9),
        'small':ParagraphStyle('small',fontName='Arial',fontSize=8,leading=11,textColor=muted,spaceAfter=7),
        'cell':ParagraphStyle('cell',fontName='Arial',fontSize=9,leading=12,textColor=navy),
    }
    story=[]
    def p(text,style='body'):story.append(Paragraph(escape(text),styles[style]))
    def table(rows,widths):
        content=[[Paragraph(escape(str(x)),styles['cell']) for x in row] for row in rows]
        t=Table(content,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7EFF7')),
            ('LINEBELOW',(0,0),(-1,0),.7,blue),('LINEBELOW',(0,1),(-1,-1),.35,colors.HexColor('#DCE3EA')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
        story.extend([t,Spacer(1,12)])
    test=audit['test'];old=test['baseline-test-common128'];new=test['selected-test-common128'];native=test['selected-test-native']
    selected=audit['selection']['selected'];rows=audit['runs']
    p('Mini-GPT tiếng Việt','title')
    p('Báo cáo cải thiện v3 và sản phẩm cục bộ','h1')
    p('16/11/2026 • Thành viên C • RTX 5090','small')
    p(f"Trên cùng tập test v3 và cửa sổ 128 token, perplexity giảm từ {old['perplexity']:.3f} xuống {new['perplexity']:.3f} ({audit['common128_test_ppl_reduction_fraction']:.2%}). Mô hình cuối dùng context {selected['context']} token. Các con số này đo khả năng dự đoán token, không phải độ đúng câu trả lời.")
    table([['Phép chấm test v3','PPL','Target'],
        ['GPT-L v2, context 128',f"{old['perplexity']:.4f}",'749.144'],
        ['GPT-L v3, context 128',f"{new['perplexity']:.4f}",'749.144'],
        [f"GPT-L v3, context {selected['context']}",f"{native['perplexity']:.4f}",'749.144']],[290,95,110])
    p('Sản phẩm có hai chức năng','h2')
    p('Viết tiếp văn bản bằng mô hình chạy trên CPU. Tra cứu có nguồn trong 226.145 bài Wikipedia lưu cục bộ, hiển thị nguyên văn đoạn tham khảo và URL. Người dùng có thể sao chép hoặc lưu kết quả JSON cùng thông số và hash nguồn.')
    p('Phạm vi kết luận','h2')
    p('V3 là tiếp tục huấn luyện GPT-L từ checkpoint v2, không phải huấn luyện độc lập từ đầu. Chưa có instruction tuning hoặc đánh giá người. Tra cứu là tìm đoạn nguyên văn, không tổng hợp câu trả lời bằng mô hình. Benchmark 12 run v2 và tài liệu cũ được giữ riêng để đối chiếu.')
    p('Bằng chứng: outputs/quality-v3/run-audit.json, selection-lock.json và samples/all.json. Báo cáo v2: docs/RESULTS_MULTISEED.md.','small')
    story.append(PageBreak())
    p('Dữ liệu và thiết kế thí nghiệm','h1')
    p('Wikipedia 20231101.vi, revision 859a94672c6c0a0cfd1c19c5506d02e0e4604cda. Quét đủ 1.288.680 dòng trong bốn shard đã kiểm SHA-256. Loại ID v2 và đoạn chuẩn hóa dài chung với v2 trước khi chọn dữ liệu.')
    table([['Split v3','Bài','Target có EOS'],['Train','22.043','34.640.415'],['Validation','458','644.994'],['Test','489','749.144']],[220,110,165])
    p('Chia theo nhóm','h2')
    p('Nhóm các bài có đoạn chuẩn hóa chung dài ít nhất 160 ký tự và khuôn phần mở đầu trước khi chia. Không phát hiện đoạn dài chung giữa các split. Quy tắc này chưa loại được mọi trùng lặp ngữ nghĩa. Tokenizer BPE 8.192 token của v2 được giữ nguyên.')
    p('Tiếp tục huấn luyện có kiểm soát','h2')
    p('GPT 12 lớp, 6 head, d_model 384, dropout 0,1. Context 256 có 27.684.096 tham số. Giữ nguyên 128 embedding vị trí đầu, mở rộng vị trí bằng lặp cộng nhiễu có seed. Hai ứng viên context 128 và 256 học 2 epoch trước khi chọn bằng validation.')
    p('Mỗi pha tiếp theo học thêm 2 epoch từ best trước đó với optimizer, RNG và lịch LR mới. LR giảm dần 7,5e-5 / 5e-5 / 3e-5 / 2e-5 / 1,5e-5 / 1e-5 / 5e-6. Dừng khi mức cải thiện validation PPL dưới 1%, hoặc đạt trần 16 epoch. Kế hoạch mở rộng được khóa trước test.')
    p('Môi trường và khả năng tái lập','h2')
    p('RTX 5090 32 GB, WSL Ubuntu 24, Python 3.12.3, PyTorch 2.10.0+cu128, CUDA 12.8. Train BF16, validation FP32, deterministic, TF32 tắt. Pilot chạy liên tục 20 bước và dừng ở bước 8 rồi resume đến 20 khớp model, optimizer, train metrics và validation.')
    p('Nguồn train SHA-256: c3715b77896072a6548ec0260bb8b2ae2006b8d2972634fefb0734e26ad1210b. Dữ liệu và frozen source có trong hồ sơ tái lập.','small')
    story.append(PageBreak())
    p('Kết quả và ngân sách thực tế','h1')
    table([['Context / pha','Val PPL','Bước best','Giây train']]+[
        [f"{r['context']} / {r['phase']}",f"{r['validation_ppl']:.3f}",r['best_step'],f"{r['trainer_seconds']:.1f}"] for r in rows],[160,100,110,125])
    p(f"Chọn pha {selected['phase']}, context {selected['context']}, bằng minimum validation NLL trong mọi ứng viên. Lý do dừng: {audit['selection']['stop_reason']}. Hash lựa chọn khóa trước lần chấm test v3 đầu tiên.")
    p(f"Tổng target học trong tất cả ứng viên: {audit['total_training_targets_all_candidates']:,}. Lineage weights được chọn có {audit['selected_lineage_v3_targets']:,} target v3 và {audit['selected_lineage_v2_targets']:,} target v2. Các pha lấy best, vì vậy lineage có thể ít hơn tổng ngân sách đã chi.")
    story.append(PageBreak())
    p('Mẫu sinh và lựa chọn sử dụng','h1')
    p('Giữ toàn bộ 72 mẫu: hai mô hình, hai chế độ greedy/demo, ba seed và sáu prompt; mỗi mẫu tối đa 64 token mới. Greedy cho cùng kết quả khi đổi seed nên không xem là 18 quan sát độc lập. Không chọn mẫu đẹp để thay cho toàn bộ kết quả.')
    table([['Mô hình / chế độ','Lặp trigram','Ký tự lỗi']]+[
        [r['model']+' / '+r['profile'],f"{r['mean_token_trigram_repeat']:.2%}",r['replacement_characters']] for r in samples],[315,100,80])
    p('Chế độ demo áp dụng repetition penalty 1,15, cấm lặp trigram và ràng buộc UTF-8. Các phép kiểm trên chỉ đo lặp và mã hóa, không chứng minh sự mạch lạc, kiến thức hay tính đúng. Đọc toàn bộ mẫu và nhận xét định tính trong docs/RESULTS_V3.md.','small')
    p('Điểm dự đoán tốt hơn chưa giải quyết lỗi kiến thức','h2')
    p('Qua toàn bộ mẫu, v3 vẫn gán sai loại đối tượng, trộn địa danh, bịa số liệu và chuyển chủ đề. Greedy lặp nhiều hơn v2 (44,89% so với 35,22%). Demo không lặp trigram vì có ràng buộc cấm lặp; đây không phải cải thiện tự học của weights.')
    table([['Prompt','Ví dụ lỗi quan sát ở v3'],['Hà Nội là','Gán thành xã/phường và ghép sai huyện, tỉnh.'],
           ['Trí tuệ nhân tạo','Có mẫu gán thành phim truyền hình hoặc trình duyệt.'],
           ['Mặt Trời là','Có mẫu gán thành vùng ngập nước, thành phố hoặc hành tinh.'],
           ['Máy tính là','Giữ nhiều cụm trong miền máy tính nhưng ghép khái niệm tùy tiện.']],[140,355])
    p('Ứng dụng vì vậy mở sẵn Tra cứu có nguồn. Tab Thử mô hình viết tiếp phục vụ thử nghiệm, có nhãn nội dung sinh có thể sai. Không đổi checkpoint dựa trên các mẫu hoặc test đã mở. Muốn nghiên cứu hội thoại cần dữ liệu chỉ dẫn và đánh giá nội dung độc lập, không tiếp tục tối ưu trên test v3 này.')
    story.append(PageBreak())
    p('Tra cứu, sử dụng và giới hạn','h1')
    p('Kho tham khảo độc lập','h2')
    p('226.145 bài, 596.919 đoạn mở đầu Wikipedia 2023. Loại đủ 947 ID thuộc validation/test v3 khỏi kho. Không dùng kho tham khảo để huấn luyện hoặc chấm mô hình. Tìm bằng tiêu đề, alias và từ khóa có ràng buộc độ phủ. Mọi đoạn trả về giữ nguyên văn và URL nguồn.')
    table([['Kiểm tra 230 query','Kết quả'],['100 tiêu đề có dấu','100/100 top 1'],['100 tiêu đề không dấu','99/100 top 1; 100/100 top 3'],['20 chủ đề thủ công','19/20 ban đầu; 20/20 sau sửa alias'],['5 hiện tại + 5 không có nguồn','10/10 từ chối phù hợp'],['Đoạn và URL sau sửa','222/222 khớp corpus']],[300,195])
    p('Tiêu đề kiểm tra lấy từ kho nên đo khả năng tìm lại trong phạm vi đã phủ. Kết quả sau sửa alias là regression trên câu hỏi đã xem, không phải benchmark QA mới. Cơ chế nhận diện câu hỏi thời sự dựa trên mẫu từ và năm, chưa bao quát mọi cách diễn đạt. Nguồn 2023 có thể lỗi thời hoặc thiếu chính xác.')
    p('Mở và kiểm tra','h2')
    p('Windows: mở RUN_DEMO.cmd sau khi cài môi trường theo START_HERE.md. Ứng dụng mở sẵn Tra cứu có nguồn. Tab Thử mô hình viết tiếp mặc định dùng GPT-L v3. Lưu nhanh ghi JSON vào results và không ghi đè file trước. Không có API mạng hoặc telemetry trên đường sinh/tra cứu; mở URL nguồn cần trình duyệt và mạng.')
    p('Kiểm chứng gói sản phẩm','h2')
    p('Manifest SHA-256 của từng file và checksum ZIP đi kèm. scripts.packaging.verify_release kiểm toàn bộ file; scripts.doctor kiểm môi trường, model và kho tham khảo. Kết quả nghiệm thu bản giải nén nằm trong outputs/quality-v3/release-acceptance.json sau khi đóng gói.')
    p('Nguồn: người đóng góp Wikipedia tiếng Việt. Dataset card ghi CC BY-SA 3.0/GFDL; giữ URL, attribution và revision khi chuyển giao. Không tự gán giấy phép thương mại mới cho mã nhóm hoặc dữ liệu. Hồ sơ chi tiết: docs/REFERENCE_SEARCH.md, docs/MODEL_CARD.md, docs/TRAINING_GUIDE.md.','small')
    output=root/'output/pdf/Mini-GPT-v3-report.pdf';output.parent.mkdir(parents=True,exist_ok=True)
    def footer(canvas,doc):
        canvas.setFont('Arial',8);canvas.setFillColor(muted)
        canvas.drawString(50,28,'Mini-GPT · Báo cáo v3 · 16/11/2026')
        canvas.drawRightString(A4[0]-50,28,str(doc.page))
    SimpleDocTemplate(str(output),pagesize=A4,rightMargin=50,leftMargin=50,topMargin=45,bottomMargin=48,
        title='Mini-GPT - Báo cáo cải thiện v3',author='Thành viên C').build(story,onFirstPage=footer,onLaterPages=footer)
    print(output)


if __name__=='__main__':main()
