# Confounder huấn luyện và MRD

**Ký hiệu:**

- **[CUR]**: code hiện tại.
- **[HSC]**: source candidate lịch sử (lịch sử sửa file khôi phục, git).
- **[CON]**: bằng chứng ghi lúc chạy (log, hparams.yaml, callback/state trong checkpoint, TensorBoard).
- **[MIS]**: thiếu.

Phép so sánh giữa các model **không** phải ablation chỉ thay topology.

## 1. Bảng đối chiếu

| Yếu tố | HiFi-GAN ResBlock2 | Parallel-IR | Sequential-IR | Nguồn |
|---|---|---|---|---|
| **MRD có/không** | Không: checkpoint không có key `model_d_mrd` | Có | Có | [CON] `derived/mrd_hann_window_keys_static.json` (tìm chuỗi trong byte, không unpickle) |
| **MRD: 3 bộ STFT** | — | (512,50,240), (1024,120,600), (2048,240,1200) | Như MRF | [CUR] `banhmi_train/vits/modules/discriminators.py:157`. [HSC] giống hệt ở commit đầu `9fe33bd` (dòng 152). Hparams **không** lưu giá trị này, nên lúc chạy chưa được ghi trực tiếp |
| **MRD: cửa sổ STFT** | — | **Hann**: checkpoint có buffer `model_d_mrd.discriminators.{0,1,2}.hann_window` | **Hann** (như MRF) | [CON] key trong checkpoint (**mới**). Commit `9fe33bd` (22/07) **không** truyền window, tức cửa sổ chữ nhật; HEAD có Hann + STFT fp32. **Follow-up 05/10:** đã có Hann trong working tree lúc **2026-07-28T11:09:42Z** (transcript L228), trước mọi checkpoint MRD; 57/57 checkpoint họ HiFi-GAN có MRD đều có key Hann. **Thời điểm:** trong khoảng 22/07–28/07, trước khi train MRF/SEQ. **Người sửa: MIS** ([followup-2026-10-05.md §2](followup-2026-10-05.md)) |
| MRD qua các lần resume | — | "Restored all states" ở 2 lần resume, với chế độ load strict mặc định (code không ghi đè), nên buffer có từ phiên được resume | Như MRF | [CON] log + [CUR] code |
| **Manifest train/val/test lưu lúc train** | Không lưu manifest; đối chiếu bằng TensorBoard (5 câu val đầu) và tái dựng | Không lưu; tái dựng và đối chiếu (`JEP/…/MRF_SPLIT_RECONSTRUCTED_VALIDATED.json`) | Log ghi "Loaded canonical … split"; timestamp kernel của `canonical_split.json` | [CON] (đã có ở gói cũ) / manifest gốc lúc train: [MIS] |
| **Số bước bị bỏ do gradient không hữu hạn** | Không áp dụng: code giai đoạn này chưa có cơ chế này, nên log không thể ghi | Không áp dụng (như trái) | **22 bước khác nhau** của generator (optimizer_idx 0): 17 ở phiên v0 (epoch 453–1115), 5 ở v1 (epoch 1224–1350), 0 ở v2. Mỗi bước được ghi ở cả 2 rank | [CON] `derived/training_log_events.json` (**mới**: khử trùng theo (optimizer_idx, epoch, batch)) |
| **Cảnh báo SDP sinh duration NaN** | **140** cảnh báo "degenerate duration … w_ceil=[nan]": 70 trước lần restore đầu (log dòng 553), 70 giữa hai lần restore, **0** sau khi resume từ epoch 870 | 0 | 0 | [CON] log baseline (**mới**). Phù hợp với lịch sử sập NaN rồi resume từ checkpoint trước đó (Q03) |
| **Gradient clipping** | null (v0) → **1,0** (v1, v2) | null | null | [CON] hparams từng phiên (`source-files/hparams/`) |
| **Clamp `dp`** | `_EXP_CLAMP_MAX` 30 → **10** và thêm clamp `logw` khi infer, trước khi resume epoch 870 | 10 (code lúc đó) | 10 | [HSC] diff khôi phục (`JEP/…/baseline_v0_to_baseline_v2_flows.py.diff`) + transcript |
| **Cổng chọn checkpoint** | Không có | Không có | Có kiểm sức khỏe SDP trước khi log `val_loss_mel`. Log SEQ **không** có dòng nào báo epoch bị loại | [HSC] diff `mrf_v0_to_seq_v0_training.py.diff` + [CON] log |
| Cơ chế bỏ update khi gradient không hữu hạn | Không | Không | Có | [HSC] cùng diff |
| Split | Canonical | Riêng (95,4% train chung) | Canonical | [CON]/tái dựng (gói cũ) |
| Backbone (enc_p/flow/dp/enc_q) | Cùng hparams và schema | = | = | [CON] hparams; schema đọc 04/10 (unsafe load) |
| Activation decoder | LeakyReLU 0,1 | SnakeBeta | SnakeBeta | [CON] hparams `use_snake`; [CUR] code |
| Discriminator | MPD + scale + DurDisc | + MRD | + MRD | [CON] key checkpoint |
| Precision / batch / GPU | bf16 / 16 × 2 DDP | = | = | [CON] hparams |
| `num_workers` | 8 | 1 | 1 | [CON] hparams |
| Thời lượng train | 1500 epoch, có 2 lần resume từ checkpoint cũ hơn | 1500 (500 → 1000 → 1500) | 1500 | [CON] log/hparams |

## 2. Diễn giải phạm vi

- Mọi so sánh giữa ba model nội bộ là **so sánh cấp hệ thống**. Ít nhất 6 yếu tố khác nhau ngoài cách bố trí block: activation, MRD, clipping, clamp, split và code ổn định số/chọn checkpoint.
- Số bước SEQ bị bỏ chiếm tỷ lệ rất nhỏ: counter mỗi rank lên tới 17 (v0) và 5 (v1). Ở lần bỏ đầu tiên, log tự in "Skipped 1 of 177860 steps so far (0.0006%)". Dù vậy, đây vẫn là một khác biệt recipe.
- Baseline đã sập SDP hai lần rồi resume từ checkpoint cũ hơn, có thêm clip và clamp. Đây là lịch sử huấn luyện khác hẳn MRF/SEQ.
- **Cửa sổ STFT trong MRD (cập nhật 05/10):** việc đổi từ chữ nhật sang Hann xảy ra giữa 22/07 và 28/07/2026, ngoài các phiên transcript, và **trước** mọi checkpoint MRD còn lưu (sớm nhất là 05/08). MRF và SEQ train toàn bộ với Hann; không có run MRD nào của họ HiFi-GAN còn checkpoint dùng cửa sổ chữ nhật. Đây không phải confounder giữa MRF và SEQ.
