# Số đếm tham số/FLOPs và nguồn gốc dữ liệu

Đợt này **không** chạy phép đo mới; chỉ thu thập output và script đã có.

## 1. Tham số và FLOPs

### 1.1. Nguồn của từng con số

| Con số trong ghi chú | Số nguyên chính xác | Output gốc (lần đầu xuất hiện) | Script | Đếm lại sau này |
|---|---|---|---|---|
| Decoder SEQ "1,11M" | **1.107.968** | 2026-09-10T08:44Z, transcript L23613 (benchmark harness, expansion = 1) | `MV/evidence/raw_t_gt1/test_function__compare_generators.py` và các script bench ad-hoc | `JEP/evidence/D_architecture/counts_banhmi_recomputed.json` (04/10, nạp checkpoint 1442) |
| Decoder MRF "1,15M" | **1.154.560** | 2026-09-19T16:40Z, L28740 (export/bench decoder riêng) | `/tmp/export_and_bench_dec_only.py` (bản sao trong `JEP/evidence/F_device_listening/…`) | như trên (checkpoint 1386) |
| Decoder baseline "1,66M" | **1.662.976** | 2026-09-10T08:44Z, L23613 (cùng bảng benchmark với 1.107.968); lặp lại ở L28740 và L28903 (`count_flops.py`) | `source-files/count_scripts/count_flops.py` | như trên (checkpoint 1489); Piper cũng 1.662.976 |
| GFLOPs/s MRF 1,23 | **1,2306** (T = 86) | L28903 (19/09) | `count_flops.py` | 1,2306 @T86; 1,2325 @1 giây chính xác |
| GFLOPs/s SEQ 0,98 | **0,9846** (T = 86) | 2026-09-30T17:50Z, L32267 | `source-files/count_scripts/count_flops_seq.py` | 0,9846 / 0,9861 |
| Baseline 3,90 GFLOPs/s | **3,9016** | L28903 | `count_flops.py` | khớp |
| Tổng inference 17.052.464 (SEQ) / 16.412.464 (Piper) | như trái | 2026-10-03T20:33Z, L33836 | `source-files/count_scripts/count_params.py` | khớp (04/10) |
| Flow 8.285.568 / Piper 7.090.560 | như trái | L33836 | `count_params.py` | khớp |
| "33%" | 1 − 1.107.968/1.662.976 = **33,37%** | Tính trong hội thoại 03/10 | — | `JEP/…/counts_*` |
| "3,9%" | 17.052.464/16.412.464 − 1 = **3,90%** | Tính trong hội thoại 03/10 | — | như trên |

Output gốc nguyên văn: [source-files/count_scripts/count_outputs_transcript_records.md](source-files/count_scripts/count_outputs_transcript_records.md), kèm số dòng transcript và hash bản ghi.

### 1.2. Quy ước và danh tính artifact

| Mục | `count_flops.py` / `count_flops_seq.py` (09/2026) | `count_params.py` (03/10) và `recompute_D_counts.py` (04/10) |
|---|---|---|
| Artifact | **Dựng mới** `Generator` từ config hằng số trong script (initial_channel 192; kernel 3/5/7; dilation; upsample 8/8/4, 256, 16/16/8). **Không nạp checkpoint.** Danh tính artifact chỉ suy từ việc config trùng hparams của checkpoint | Nạp `state_dict` của checkpoint đã chọn bằng `torch.load(weights_only=False)` (**unsafe**, đã dùng ở các đợt trước) |
| Ranh giới | Chỉ decoder (`Generator`) | Từng module `model_g.*`; "inference" = enc_p + dp + flow + dec (+ emb_g = 0); enc_q và discriminator tính riêng |
| Tham số | `sum(p.numel() for p in gen.parameters())` **sau** `remove_weight_norm` | Cộng mọi tensor trong state_dict, **bỏ `weight_g`** (tương đương sau `remove_weight_norm`). Có **tính cả buffer** nếu có trong state_dict (decoder không có buffer; MRD có 2.040 phần tử `hann_window` không train) |
| Trainable / non-trainable | Không tách riêng | Không tách. Decoder: mọi tensor đều là tham số. **Unsupported** nếu cần báo riêng hai loại cho toàn model |
| FLOPs | MAC của Conv1d = out_elements × C_in/groups × k; ConvTranspose1d = in_elements × C_out/groups × k; **FLOPs = 2 × MAC**; không tính activation, bias, tanh. Hook thủ công, không dùng thư viện | Như trái (04/10 đếm lại cùng quy ước) |
| Input | Latent ngẫu nhiên `[1, 192, T]`, T = 86 frame (86 × 256 = 22.016 mẫu = 0,998 giây ở 22.050 Hz) | T = 86 và T = 1000 (quy về 1 giây chính xác) |
| Thư viện | PyTorch (bản lúc chạy không ghi) | torch 2.13.0 (đợt 04/10, quan sát hiện tại) |

**Kết luận:** các con số đều có script và output gốc, với quy ước được mô tả rõ. Ghi chú về chênh lệch giữa docx của tác giả (1.664.768 / 1.157.024) và số đếm gộp weight-norm: chênh lệch đúng bằng tổng `weight_g` (1.792 / 2.464), xem `MV/expansion-sweep.md §7.2`.

## 2. Nguồn gốc dữ liệu và model

| Câu hỏi | Bằng chứng | Trạng thái |
|---|---|---|
| Trùng giữa Harvard và transcript LJSpeech | Output **gốc** lúc dựng bộ câu: "LJSpeech utterances checked: 13100 / Exact sentence overlap: 0 / Sentences sharing any 6-gram with LJSpeech: 0" (2026-10-03T18:53:44Z, transcript L33635, **mới** trong `source-files/transcript_excerpts_2026-10-03.md`). Script chuẩn hóa: `JEP/evidence/B_harvard/raw/scripts_original/build_harvard_testset.py`. Kiểm lại 04/10 với 2 cách chuẩn hóa + n-gram 4/5/6 + phoneme ID: `JEP/evidence/C_data_split/data_split_checks_recomputed.json` | **Already supplied** + output gốc (**mới**) |
| Phạm vi của kiểm trùng | Chỉ so với 13.100 transcript trong `dataset.jsonl` của BanhmiTTS | Không suy được "unseen by every model": chưa kiểm transcript train của Piper, audio, hay dữ liệu train của scorer |
| Harvard có dùng để tuning/chọn checkpoint không | Mốc thời gian: callback chọn checkpoint kết thúc 09-02/09-17/09-29; Harvard xuất hiện lần đầu 2026-10-03T18:50Z (`JEP/…/JOURNAL_EVIDENCE_CONTEXT.md §4.4`) | **Already supplied.** Ngoài phạm vi transcript: UNKNOWN. Harvard đã ảnh hưởng tới cách viết claim Q02 |
| Split train của Piper | hparams: `validation_split = 0.05`, `num_test_examples = 0`, `max_phoneme_ids = 400`; không có manifest | **Unrecoverable** từ nguồn hiện có (cần tác giả Piper) |
| Baseline kế thừa Piper từ commit nào | Commit đầu của BanhmiTTS `9fe33bd` (2026-07-22, "first commit", 67 file) **không** ghi upstream; README chỉ có 1 dòng, không ghi nguồn; repo không có LICENSE. Comment trong code nhắc `piper_train` như tham chiếu theo từng phần (ví dụ `say.py:4` "Mirrors piper_train's say.py"; `commons.py:3–7`; `transforms.py:21` "Ported from upstream Piper/VITS"; `flows.py:41,62`; `normalization.py:69`). Clone `piper` local ở HEAD `73c04d8` **không** được liên kết với BanhmiTTS. **Lời tác giả (05/10):** không fork hay clone Piper; viết lại theo ý tưởng Piper, kết hợp một phần VITS2 (`followup-2026-10-05.md §1`) | **Author account only.** Không suy lineage từ cấu trúc giống nhau. Repo **không có LICENSE**, trong khi code tự ghi port từ code MIT (Piper/VITS), nên cần ghi attribution khi công bố code |
| Upstream / license của khối IR | Không tìm thấy upstream; block được viết trong dự án ngày 09/09/2026 (`MV/mobilenetv2-verification.md §1`) | **Already supplied** |
