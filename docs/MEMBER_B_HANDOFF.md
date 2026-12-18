# Bàn giao model và kiểm tra tích hợp — 02/12/2026

Hồ sơ của thành viên B. Thí nghiệm văn kể ghép cặp đã bỏ khỏi repository; mã và dữ liệu ở [snapshot e4bc10f](https://github.com/QThai124/Mini-GPT/tree/e4bc10fd783fabbeb267d73be8d41c37f428466f).

Phạm vi: phần B trên nhánh `thai`, từ bản tích hợp ngày 02/12/2026. Bản sửa runner cần C review trước khi ghép vào phiên bản chạy thí nghiệm. Không đổi kiến trúc, tokenizer, dữ liệu hoặc tiêu chí chấm.

Bổ sung theo danh sách thiếu ngày 02/12: [chẩn đoán 28 ca và kết luận phía model](MEMBER_B_ERROR_ANALYSIS.md), [patch riêng hai file và lệnh kiểm](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-runner-patch-20261202/README.md). Kiểm CPU hoàn tất; exact replay CUDA và xác nhận review của C còn mở.

## Model và giao diện

| Thành phần | Cấu hình |
|---|---|
| LSTM v1 | Embedding 256, hidden 512, 2 tầng, dropout 0,1; 9.977.856 tham số |
| GPT parent hiện hành | 6 decoder block, embedding 512, 8 head, head dimension 64, MLP 2048, context 256, dropout 0,1 |
| Kích thước GPT parent | 27.435.008 tham số; 77 tensor trong state_dict; embedding và output head độc lập |
| Tokenizer | Vocab 8192; BOS=0, EOS=1, PAD=2; SHA256 `491bd90f00cab53cd7909ffee6f595c488faa5a5069190396913c56a763ef305` |
| Đầu vào | `input_ids: torch.long[B,T]`, cùng device với model; GPT nhận `1 <= T <= context_length` |
| Đầu ra | Logits thô `[B,T,8192]`; model không shift nhãn hoặc tự tính loss |
| Nhãn | Dataset dịch đúng một token; PAD đầu vào bằng 2, target padding bằng -100; EOS được chấm |
| Loss | C tính cross-entropy trên target hợp lệ; tổng NLL chia tổng target trước khi tính perplexity |
| LSTM state | Khởi tạo lại ở mỗi forward; không mang hidden state giữa cửa sổ độc lập |

GPT parent 6×512 khác cấu hình benchmark v2 4/8/12×384. Các cấu hình và kết quả benchmark cũ được giữ nguyên.

## Kiến trúc parent và phần tự cài

```mermaid
flowchart TD
    A["Token IDs [B,T]"] --> B["Token embedding + learned position embedding [B,T,512]"]
    B --> C["Embedding dropout"]
    C --> D["Pre-LayerNorm → causal self-attention → residual"]
    D --> E["Pre-LayerNorm → Linear 512→2048 → GELU → Linear 2048→512 → dropout → residual"]
    E --> F["Lặp đủ 6 decoder block"]
    F --> G["Final LayerNorm"]
    G --> H["Linear head 512→8192, không bias"]
    H --> I["Logits [B,T,8192]"]
```

Attention chia Q/K/V thành 8 head, tính `softmax(QKᵀ / sqrt(64) + causal_mask)V`. Nhánh manual tự triển khai tách head, mask tam giác, softmax và phép nhân attention. Nhánh SDPA dùng hàm attention của PyTorch; hai nhánh dùng cùng trọng số và kiểm theo sai số số học đã định. Decoder dùng pre-LayerNorm, residual và feed-forward GELU. Vị trí là embedding học được, không phải rotary embedding.

Phần nhóm cài gồm cấu trúc GPT, ghép decoder, causal attention manual, quy tắc model/forward và kiểm thử. Các lớp embedding, linear, LayerNorm, `nn.LSTM`, phép toán tensor và autograd dùng PyTorch. Tokenizer dùng thư viện tokenizers. Trọng số parent được huấn luyện trong dự án, không nạp pretrained bên ngoài. Related Work và hình benchmark hiện có trong `report/mini-gpt.tex`; cấu hình parent ở đây là phần bổ sung kỹ thuật cho Method, chưa thay kết quả benchmark trong báo cáo ACL.

Cache chỉ dùng khi suy luận, trong `eval()` và không tính gradient. Nó lưu K/V theo prefix; vị trí token mới phải tiếp nối đúng offset. Khi trượt cửa sổ learned absolute positions, cần dựng lại cache theo cửa sổ mới. Không dùng cache giữa các yêu cầu độc lập hoặc bật cache như một thay đổi decoder chưa kiểm.

## Bản sửa kiểm đầu vào

| Trước sửa | Sau sửa | Kiểm hồi quy |
|---|---|---|
| Hai tokenizer cùng kích thước nhưng khác ánh xạ vẫn qua `paired_data` | Đối chiếu SHA256, vocab, special IDs giữa cả ba manifest; kiểm byte tokenizer và hợp đồng batch trước tạo dataset | Hoán đổi ID token thường bị từ chối; cùng byte tokenizer ở đường dẫn khác vẫn hợp lệ |
| Design có checksum đúng nhưng learning rate thực thi khác thiết kế vẫn được nhận | So model, optimizer, lịch LR, seed, precision, TF32, ngân sách và tỷ lệ nguồn với nội dung design | LR `0.01` trái `0.00006` bị chặn trước nạp parent; cấu hình đúng và cả hai seed được nhận |
| Trạng thái bản nháp chưa được dùng để chặn quality run | Quality run yêu cầu `launch_allowed=true`, cùng admission đã kiểm hash | Bản nháp không mở quality run; pilot vẫn giới hạn 8 bước |

Pilot CPU được dùng FP32 để kiểm cơ chế; pilot GPU giữ precision của design. Đây không phải bằng chứng nghiệm thu runtime GPU. Quality run giữ ngân sách 128 update, batch32, context256, nguồn mới 1/16; không tự sửa giá trị thiết kế để vượt kiểm tra.

File thay đổi: `train/paired_continuation.py`; test mới: `tests/test_paired_inputs.py`. Runner, các test này và `scripts/analysis/check_model_handoff.py` nằm trong [snapshot e4bc10f](https://github.com/QThai124/Mini-GPT/tree/e4bc10fd783fabbeb267d73be8d41c37f428466f). Lệnh kiểm (chạy trên snapshot đó):

```powershell
python -B -m unittest tests.test_paired_inputs tests.test_paired_continuation tests.test_paired_review -v
```

Kết quả: 18/18 test đạt trên Python 3.13.7/PyTorch 2.13.0+cpu. Trong đó có kiểm dừng ở update 3 rồi chạy tiếp đến 8 trên model nhỏ và tensor fixture. Không coi đó là pilot parent trên dữ liệu thật. Log nằm trong [outputs/member-b-integration-20261202/paired-tests.log](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-integration-20261202/paired-tests.log).

Source runner đã thay đổi nên contract dùng source hash cũ sẽ bị từ chối. Run mới cần snapshot/hash mới; các hồ sơ thí nghiệm cũ giữ nguyên. `launch_allowed=true` là điều kiện kiểm tra của runner.

## Checkpoint và kiểm với dữ liệu A

Checkpoint xuất nhận từ C có SHA256 `c288c39040ca054184b351fb1908d42811d81b6b4ca661d6ff418fb9e6a74c13`. Bản xuất không chứa optimizer/RNG, dùng để suy luận hoặc warm-start với optimizer mới; không exact-resume lần train parent. Khi nạp phải kiểm hash, config, tokenizer và `load_state_dict(strict=True)`; không dùng `strict=False` để bỏ qua khác biệt kiến trúc.

Script `scripts/analysis/check_model_handoff.py` ([snapshot e4bc10f](https://github.com/QThai124/Mini-GPT/tree/e4bc10fd783fabbeb267d73be8d41c37f428466f)) kiểm CPU với checkpoint thật và manifest nhận từ A. Lô dữ liệu này không còn trong repository hiện hành; lấy thư mục `datasets/reviewed-narrative-20261202` từ [snapshot 90daa1b](https://github.com/QThai124/Mini-GPT/tree/90daa1be56f429d1fe7be9f5e39b5f03c620d9d6) trước khi chạy. Thay `<checkpoint.pt>` bằng đường dẫn checkpoint đã tải và chọn thư mục kết quả mới:

```powershell
python -B -m scripts.analysis.check_model_handoff --checkpoint "<checkpoint.pt>" --checkpoint-sha256 c288c39040ca054184b351fb1908d42811d81b6b4ca661d6ff418fb9e6a74c13 --manifest datasets/reviewed-narrative-20261202/accepted/manifest.json --output outputs/member-b-integration-new
```

Kết quả đã lưu trong [outputs/member-b-integration-20261202/integration.json](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-integration-20261202/integration.json):

- Nạp strict đủ 77 tensor, 27.435.008 tham số.
- Nạp toàn lô 12 truyện: 31 cửa sổ, 6.060 target, 12 EOS, 1.876 padding; đúng shift/dtype/PAD.
- Batch kiểm `[2,256]` có 307 target hợp lệ; logits `[2,256,8192]`, loss `3.823646068572998`, logits/loss/gradient hữu hạn.
- Không optimizer step; weights không đổi. Loss một batch không phải NLL toàn tập, perplexity benchmark hoặc bằng chứng chất lượng tăng.
- Runtime CPU FP32, SDPA, 2 thread, dropout tắt trong phép kiểm; chưa xác nhận parity CUDA từ kết quả này.

Config thực tế sau nạp nằm trong [outputs/member-b-integration-20261202/model-config.json](https://github.com/QThai124/Mini-GPT/blob/157910fb77d59c784e569f2393d99563928df296/outputs/member-b-integration-20261202/model-config.json). Có thêm `tie_embeddings=false` mặc định; giá trị này không sửa checkpoint gốc.

## Đầu vào còn thiếu cho thí nghiệm và nghiệm thu

(Đã đóng: thí nghiệm đã bỏ.) Lô A mới là Global African Storybook, không phải cặp VnExpress văn kể/thuyết minh của thiết kế C hiện hành. Packing1 có 23 block/5.888 target, chưa đạt 128 block/32.768 target mỗi pool theo giới hạn hai lượt/block của quality run. Corpus100M được phát hành riêng và không tự trở thành control phù hợp. Manifest lô A còn chờ đối chiếu tham chiếu riêng và xác nhận nhận dữ liệu của nhóm.

Cập nhật sau khi nhận `5d021ba` của A: repo đã có mã dựng và hồ sơ hai pool VnExpress, 32 bài văn kể và 28 bài control. A ghi mỗi pool 128 block/32.768 target. Đã đối chiếu hash tokenizer, selection, sources, review và reference audit của cả hai manifest. Phép đếm target và kiểm batch thật chưa được thực hiện do thiếu ZIP nguồn và hai tệp `train.jsonl`. Hai manifest vẫn đặt `experiment_ready=false`; C còn phải kiểm tham chiếu riêng và nhóm xác nhận nhận dữ liệu. Lô 12 truyện phía trên giữ vai trò nguồn phụ.

C cần review patch, chốt design cùng A, khóa parent/source/data/evaluation hashes và chạy pilot trên runtime đích khi được phép. Sau đối chứng, A/B chấm riêng toàn bộ đầu ra theo ba tiêu chí bám prompt/giữ chủ thể/mạch lạc, mỗi mục 0–2; đạt khi tổng ≥5 và không có điểm0. Giữ bất đồng và lý do; không điền sẵn nhãn người chấm bằng kết quả kiểm phần mềm.

Kiểm tra CPU xác nhận cơ chế nạp model và runner. Kết quả này chưa bao gồm đánh giá chất lượng, chấm độc lập, nghiệm thu GPU hoặc kiểm gói phát hành.
