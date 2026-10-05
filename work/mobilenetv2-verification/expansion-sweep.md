# Khám phá expansion factor t > 1: từ MobileNetV2 mặc định (t = 6) đến t = 1

Tác giả đã yêu cầu ngày 05/10/2026: "Các t > 1 đưa vào kèm giải thích chi tiết". Tài liệu này tập hợp **mọi bằng chứng còn lại** về các cấu hình t > 1, ghi rõ mức tin cậy của từng nguồn, và đề xuất cách đưa vào bài.

**Mức nguồn:**

- **B**: checkpoint hoặc log của run lịch sử.
- **H**: output công cụ được transcript ghi lại, có timestamp. Sweep không tự lưu file kết quả.
- **D**: báo cáo Markdown của tác giả/agent.
- **R**: tính lại hoặc đọc lại trong lượt này.

Nguồn chi tiết:

- [evidence/expansion_sweep_transcript_extract.md](evidence/expansion_sweep_transcript_extract.md): 50 lệnh kèm output nguyên văn.
- [evidence/expansion_runs_state_dict.json](evidence/expansion_runs_state_dict.json): shape đọc từ checkpoint.
- [evidence/raw_t_gt1/](evidence/raw_t_gt1/): log, kết quả và hparams gốc còn trên đĩa, kèm `SHA256SUMS`.

---

## 1. Dòng thời gian (UTC)

| Thời điểm | Sự kiện | Nguồn |
|---|---|---|
| 2026-09-09 18:04–18:09 | Tác giả mô tả chuỗi Pointwise → Depthwise → Pointwise (Linear) + residual; `ResBlockInverted` được tạo với mặc định k = 7, t = 2, **chưa** có zero-init | H ([transcript_excerpt](evidence/transcript_excerpt_2026-09-09.md)) |
| 18:10–18:47 | Overfit sweep lần 1–3: t = 2 (k7), t = 2 "matched", t = 6 k3 ("mbv2"); một phần chạy với lr 2e-4, phần sau với lr 1e-4 | H |
| 18:49 | Thêm zero-init cho `pw_project` (lần sửa cuối của `resblocks.py`, cũng là bản đã dùng cho mọi run MRF/SEQ) | C (`SOURCE_HISTORY_RECOVERY.json`) + D (báo cáo §3) |
| 19:03–19:55 | Sweep lại sau zero-init: t = 6 và t = 2 thắng baseline; thêm t = 4 (1.500 bước) | H |
| 2026-09-09 ~20:50 → 21:03 | Run thật `mbconv_run_100ep`: t = (6,6,6), không MRD; dừng ở epoch 7 | B |
| 2026-09-09 21:13 → 09-10 09:13 | Run thật `mbconv_mrd_run_100ep`: t = (6,6,6), có MRD; best epoch 74/82/90 | B |
| 2026-09-10 07:37–08:27 | Eval LJ-500 PyTorch của t = 6 (ckpt epoch 74), **chạy song song với quá trình train của chính run này** | B (log, mtime ckpt) |
| 09:02–09:13 | Sweep: t = (6,6,"tiny") và t = (4,4,1) | H |
| ~09:19 → 18:17 | Run thật `mbconv_441_run_100ep`: t = (4,4,1), có MRD; best epoch 58/61/63 | B |
| 11:05–12:14 | Eval LJ-500 PyTorch của (4,4,1) ở **epoch 12** (sớm), song song với train | B |
| 16:53–17:17 | Sweep: (4,4,1) / (2,2,1) / (1,1,1); kernel 3/5/7 ở (1,1,1); micro-benchmark tốc độ | H |
| 17:18–18:38 | Sweep MRF song song: (1,1,1) / (2,2,1) / (4,4,1) / (6,6,1); ablation bỏ `pw_expand` | H + log `/tmp/mrf_sweep.log`, `/tmp/mrf_noexpand.log` (B) |
| 18:42 | Khởi chạy MRF (1,1,1) dài hạn (`mrf_111_run_500ep`) | B (Q03) |
| 2026-09-23 16:56 | Khởi chạy SEQ (1,1,1) cuối (`seq111_final`) | B (Q03) |

---

## 2. Phương pháp của overfit sweep (`test_function/compare_generators.py`)

Bản sao script: `evidence/raw_t_gt1/test_function__compare_generators.py`, file hiện tại.

- **Mục đích:** so sánh nhanh kiến trúc generator, cô lập generator khỏi phần còn lại của VITS.
- **Đầu vào:** phổ STFT tuyến tính **513 kênh** của 1 câu (LJ018-0126, cắt tối đa 2 giây), thay cho latent z 192 kênh. Do `conv_pre` lớn hơn, số tham số ở đây (ví dụ hifigan 2.240.000) **khác** decoder thật (1.662.976).
- **Huấn luyện:** overfit N bước (thường 800, một lần 1.500) trên đúng câu đó. Chỉ dùng loss mel L1 (×c_mel), **không có discriminator/GAN**. AdamW (0,8; 0,99), seed 1234. Mặc định lr 2e-4; 12 lần chạy dùng `--lr 1e-4`. Chạy trên CPU.
- **Code block:** script import **đúng** `ResBlockInverted` của production (`compare_generators.py:54`). Phần vỏ generator (`_HiFiGANInverted`, `_HiFiGANInvertedMRF`, …) được cài riêng trong script.
- **Giới hạn:**
  - 1 câu, 1 seed, 1 lần chạy; không có phép đo chất lượng giọng nói nào khác.
  - Chỉ so được **trong cùng một bảng**: giá trị của `hifigan` đổi giữa các bảng (9,21 → 10,51 → 8,57) theo lr, số bước, và bản `ResBlockInverted` trước/sau zero-init.
  - Đây là tín hiệu định hướng để chọn cấu hình, không phải kết quả thực nghiệm của bài.

### 2.1. Các bảng kết quả (Final `loss_mel` sau N bước, thấp hơn là tốt hơn; mức H)

Mỗi bảng là một lần chạy; locator là dòng JSONL trong transcript `e735f766`.

| Thời điểm (UTC) | Bước | Điều kiện | Kết quả (tham số, loss_mel) | Locator |
|---|---:|---|---|---|
| 09-09 18:14 | 800 | Trước zero-init; t = 2, k = 7 | hifigan 2.240.000 → 9,213; inverted (t2,k7) 1.686.336 → **11,066** (thua) | L22536 |
| 09-09 18:30 | 800 | Trước zero-init | inverted_matched (t2,k7, 7 block/tầng) 2.245.440 → 8,829; hifigan 9,213; inverted 11,066 | L22614 |
| 09-09 18:47 | 800, lr 1e-4 | Trước zero-init | hifigan 10,509; **mbv2 (t6,k3, 2 block)** 2.139.712 → 11,894; matched 12,970 (cả hai thua) | L22670 |
| 09-09 19:03 | 800, lr 1e-4 | **Sau zero-init** | matched 9,245; **mbv2 9,246**; hifigan 10,509 (cả hai thắng) | L22721 |
| 09-09 19:55 | 1.500, lr 1e-4 | Sau zero-init | mbv2 7,375; t4 2.140.160 → 7,439; matched 7,696; hifigan 8,566 | L22772 |
| 09-10 09:02 | 800, lr 1e-4 | t tầng cuối nhỏ | mbv2_lasttiny (6,6,tiny) 2.115.712 → 8,912; mbv2 9,246; hifigan 10,509 | L23693 |
| 09-10 09:13 | 800, lr 1e-4 | | lasttiny 8,912; **(4,4,1)** 1.943.424 → 9,379; hifigan 10,509 | L23729 |
| 09-10 17:03 | 800, lr 1e-4 | Tuần tự | **(1,1,1)** 1.684.992 → **8,974**; (2,2,1) 1.771.136 → 9,046; (4,4,1) 9,379; hifigan 10,509 | L24103 |
| 09-10 17:16 | 800, lr 1e-4 | Kernel ở (1,1,1) | k3 8,974; k7 1.686.784 → 9,132; k5 1.685.888 → 9,501 | L24356 |
| 09-10 17:36 | 800, lr 1e-4 | MRF song song 3/5/7 | MRF(4,4,1) 2.123.360 → 8,973; **MRF(1,1,1) 1.732.256 → 9,079**; MRF(6,6,1) 2.384.096 → 9,327; MRF(2,2,1) 1.862.624 → 9,452; hifigan 10,509 | L24453; `/tmp/mrf_sweep.log` (B) |
| 09-10 18:38 | 800, lr 1e-4 | **Ablation bỏ `pw_expand`** ở MRF(1,1,1) (kiểu MobileNetV1: depthwise → pointwise) | MRF(1,1,1) 9,079; **noexpand 1.665.056 → 9,773**; hifigan 10,509 | L24768; `/tmp/mrf_noexpand.log` (B) |

**Diễn giải trong phạm vi sweep:**

1. Sau zero-init, block với t = 6, k = 3, 2 block/tầng ("mặc định MobileNetV2" theo cách gọi của dự án) cho loss overfit thấp hơn baseline cùng bảng.
2. **Giảm t ở các tầng sau không làm loss tệ đi** trong bảng 17:03: (1,1,1) < (2,2,1) < (4,4,1).
3. Ở t = 1, k = 3 tốt hơn k = 5 và k = 7.
4. Với MRF song song, (1,1,1) không phải tốt nhất về loss: (4,4,1) thấp hơn 0,1.
5. **Bỏ lớp pointwise thứ nhất ở t = 1 làm loss tăng** (9,079 → 9,773). Đây là căn cứ lịch sử cho việc giữ `pw_expand` dù không mở rộng kênh.

Tất cả chỉ trên 1 câu và 1 seed.

### 2.2. Micro-benchmark tốc độ generator (mức H, có nhiễu)

Lúc 09-10 17:10Z: `hifigan` 40,3 ms/lần gọi (2.240.000 tham số); `inverted_mbv2_111` 17,2 ms (1.684.992); `inverted_mrf_111` 24,1 ms (1.732.256), xem dòng tương ứng trong transcript extract.

Báo cáo của tác giả tự ghi rằng các phép đo này chạy **song song với một job train**, và cùng một cấu hình cho kết quả chênh tới ~66% giữa hai lần (`mbconv_resblock_report.md:16–24`, mức D). **Không dùng làm số liệu của bài.**

---

## 3. Các run train thật với t > 1 (mức B: shape và metadata đọc từ checkpoint)

| Run | t mỗi tầng (từ shape `pw_expand`) | Kernel / block mỗi tầng | MRD | Tham số decoder | Epoch tối đa / best | `val_loss_mel` best |
|---|---|---|---|---:|---|---:|
| `mbconv_run_100ep` | (6,6,6). Hparams **không lưu** `mb_expansion` | 3 / 2 | Không | 1.558.208 | Dừng ở epoch 7 / best 6 | 30,83 |
| `mbconv_mrd_run_100ep` | (6,6,6). Hparams không lưu | 3 / 2 | Có | 1.558.208 | 100 (kế hoạch) / best 90 | 21,88 |
| `mbconv_441_run_100ep` | (4,4,1) (`mb_expansion` = [4,4,1]) | 3 / 2 | Có | 1.364.096 | 100 (kế hoạch) / best 58 | 22,30 |
| `seq111_final` (để so sánh) | (1,1,1) | 3 / 2 | Có | 1.107.968 | 1500 / best 1442 | 19,01 |

**`val_loss_mel` không so sánh được giữa các run.** Các run trước 19/09 chia train/val bằng RNG chung, sau bước khởi tạo trọng số. Vì vậy mỗi kiến trúc (số tham số khác nhau) có **tập validation khác nhau**; thêm vào đó, số epoch cũng khác nhau (≤100 so với 1500). `seq111_final` dùng split canonical.

### 3.1. Đánh giá LJ-500 của các run t > 1 (PyTorch CPU; manifest LJ-500 baseline)

| Model | Checkpoint | RTF | UTMOSv2 | WER | Ghi chú |
|---|---|---:|---:|---:|---|
| t = (6,6,6) + MRD | epoch 74 | 0,1599 | 2,685 | 0,1384 | Eval song song với train của chính run (ckpt epoch 82/90 ghi lúc 07:52Z/09:13Z, trong lúc eval chạy 07:37–08:27Z) |
| t = (4,4,1) + MRD | **epoch 12** (checkpoint này không còn trên đĩa) | 0,0685 | 0,912 | 0,7354 | Model chưa hội tụ; chất lượng **không có ý nghĩa so sánh**; eval song song với train |
| Baseline (tham chiếu, eval sạch hơn) | epoch 1489 | 0,0429 | 3,136 | 0,1206 | Ngày 13/09, log ghi "máy rảnh" |

Nguồn: `evidence/raw_t_gt1/scripts__eval_mbconv_*.{py,log}`, `eval_mbconv_*_results.json`, `scripts__eval_baseline_best_500_clean.log`.

**Đối chiếu nhận định "RTF chậm hơn baseline ~3,7×"** (báo cáo §4, mức D): 0,1599 / 0,0429 = **3,73**. Số này tái lập được, nhưng là hai phép đo khác ngày, và lần đo t = 6 bị tranh chấp tài nguyên do train chạy song song. Chỉ coi là chỉ báo định hướng.

Các run t > 1 chia dữ liệu theo RNG chung, nên manifest LJ-500 baseline có thể trùng với tập train của chúng. Ngoài ra chúng chỉ train ≤100 epoch. Vì vậy **không** so chất lượng của chúng với các model cuối.

### 3.2. Lý do chuyển sang t = 1 theo hồ sơ dự án (mức D, có bằng chứng H/B hỗ trợ một phần)

Báo cáo `mbconv_resblock_report.md:87–107` ghi:

- Profiling từng lớp (CPU, 1 luồng) cho thấy chi phí của pointwise expand/project tăng theo **t × T**. Ở t = 6 đồng đều, riêng resblock của tầng cuối (T = 8192) chiếm khoảng 47 ms trong khoảng 84 ms forward.
  - Số liệu profiling này **không có file gốc** trong gói (mức D).
  - Phù hợp về mặt cơ chế với phép đếm MAC: số MAC của hai lớp 1×1 tỷ lệ với C·(C·t)·T.
- Vì thế dự án giảm t ở các tầng sau, theo trình tự (6,6,6) → (6,6,tiny) → (4,4,1) → (2,2,1) → (1,1,1).
- Trong sweep, giảm t vừa nhanh hơn vừa **không** làm loss overfit kém đi (bảng §2.1).

---

## 4. Đối chiếu với MobileNetV2

- Paper dùng **t = 6** cho các thí nghiệm chính, và ghi rằng t trong khoảng 5–10 cho kết quả gần nhau (§4, tr.4). Theo §3.4 (tr.4), "expansion ratio greater than 1 is the most useful". Bottleneck đầu tiên của MobileNetV2 có t = 1 (Bảng 2, tr.5).
- Dự án **bắt đầu đúng từ thiết lập t = 6, kernel 3 của paper**, nhưng chuyển sang t = 1 sau khi đo chi phí tính toán tại tầng có độ phân giải thời gian cao nhất. Đây là một điều chỉnh có lý do cho decoder waveform, nơi T lên tới 8192 ở tầng cuối. Nó **không** mâu thuẫn với paper (paper không xét bối cảnh này), nhưng là một khác biệt cần nêu rõ.
- Với t = 1, block mất đặc tính "mở rộng" của inverted residual. Ablation `noexpand` chỉ cho thấy lớp pointwise thứ nhất vẫn có ích trong sweep overfit.

---

## 5. Đề xuất đưa vào manuscript

**Vị trí:** một đoạn "Design exploration" ngắn trong Methods, bảng chi tiết đưa vào Appendix. Không đưa số overfit vào phần Results chính.

> **Design exploration.** We first instantiated the blocks with the MobileNetV2 setting of expansion factor t = 6 and depthwise kernel size 3 (Sandler et al., 2018, §4), two blocks per upsampling stage. In a single-utterance overfitting comparison (800 AdamW steps on one LJSpeech clip, mel-L1 loss only, generator fed linear spectrograms, fixed seed), and after zero-initializing the projection, this configuration reached a lower reconstruction loss than the HiFi-GAN ResBlock2 decoder under identical settings. However, a 100-epoch training run with t = 6 at every stage was markedly slower at inference than the baseline in an informal, uncontrolled CPU measurement, and layer-wise profiling attributed most of the cost to the pointwise expansion/projection layers of the final stage, whose cost scales with t and with the time resolution, which is highest at the final, full-sample-rate stage. We therefore reduced t progressively at the later stages: (6, 6, 6) → (4, 4, 1) → (2, 2, 1) → (1, 1, 1). In the same overfitting comparison, lower expansion did not increase the reconstruction loss (8.97 for (1, 1, 1) versus 9.05 for (2, 2, 1) and 9.38 for (4, 4, 1); baseline 10.51), kernel size 3 outperformed 5 and 7 at t = 1, and removing the first pointwise convolution at t = 1 increased the loss (9.08 → 9.77, parallel variant). All models reported in this paper therefore use t = 1. These exploratory measurements use a single utterance and a single seed and were used only to select configurations; they are not part of the evaluation.

Ghi chú cho tác giả về đoạn trên:

- Câu "markedly slower… informal, uncontrolled" là cách nói thận trọng cho tỷ số 3,7×. Không nên nêu con số 3,7× nếu không đo lại trong điều kiện sạch.
- Câu về profiling dựa trên báo cáo Markdown (mức D), không có file profiling gốc. Nếu không tìm được log, có thể bỏ câu này và chỉ giữ lập luận rằng MAC của hai lớp 1×1 tỷ lệ với t.

**Bảng Appendix đề xuất:** dùng bảng §2.1 (cột tham số, `loss_mel`) và bảng §3 (t thực tế từ checkpoint, tham số decoder). Ghi rõ: "single-utterance overfitting, not comparable across tables; parameter counts refer to the 513-channel proxy input".

---

## 6. Giới hạn và việc nên làm nếu muốn mạnh hơn

| Giới hạn | Hệ quả | Nếu cần claim mạnh hơn |
|---|---|---|
| Sweep chạy trên 1 câu, 1 seed, không GAN, đầu vào proxy | Chỉ là tín hiệu chọn cấu hình | Lặp lại với nhiều câu/seed, hoặc chỉ mô tả định tính |
| Kết quả sweep chỉ còn trong transcript (H); không có file kết quả gốc, trừ 2 log MRF | Có thể trích dẫn nhưng không tái lập được từ file | Chạy lại script với manifest và seed cố định nếu cần số tái lập |
| RTF của t = 6 và (4,4,1) đo song song với train | Không dùng như kết quả tốc độ | Đo lại sạch (cần checkpoint; epoch 12 của (4,4,1) đã mất) |
| Run t > 1 dùng split và số epoch khác | Không so chất lượng hay `val_loss_mel` với model cuối | Train có kiểm soát nếu muốn ablation t |
| Profiling 47/84 ms chỉ có trong báo cáo | Mức D | Profile lại decoder theo t và T (Q10) |

---

## 7. Lý do chọn t = 6 rồi (X,X,1), theo tài liệu của tác giả (bổ sung 05/10/2026)

**Nguồn:** `MRF_1_1_1_vs_HiFiGAN_baseline (2).docx` (tác giả cung cấp 05/10/2026; SHA-256 `99bb95ae68be0ce2ce5f5cda16b7278e3ff6e26d056558ec79c55809575fa568`). Bản sao và text trích xuất nằm ở `evidence/author_docs/`. Mức D, tài liệu của tác giả. Các số liệu trong tài liệu được đối chiếu với nguồn gốc ở bảng 7.2.

### 7.1. Lập luận của tác giả (tóm tắt trung thành)

1. **Điểm xuất phát t = 6:** đây là thiết lập chuẩn của MobileNetV2. Comment trong code gọi là "true MobileNetV2 defaults" (`generator.py:45`); bảng ablation nội bộ ghi "MobileNetV2 defaults thật (expansion=6, kernel=3)" (`docs/ablation_table_consolidated.md:22`). **Đã kiểm với paper:** MobileNetV2 dùng t = 6 cho các thí nghiệm chính, t trong khoảng 5–10 cho kết quả gần nhau (§4, tr.4).
2. **Vì sao giảm dần theo tầng, dạng (X,X,1)** (docx §4.1):
   - Chi phí của mỗi block (pointwise-expand + depthwise + pointwise-project) tỷ lệ với **expansion × T**.
   - T tăng nhanh qua các tầng (256 → 2048 → 8192 với segment train 8192 mẫu), trong khi số kênh giảm (128 → 64 → 32 sau mỗi upsample). Do đó tầng cuối là nơi một đơn vị expansion đắt nhất.
   - Với MRF, chi phí còn nhân thêm 3 nhánh song song, nên ưu tiên giảm t về 1 ở tầng cuối và giữ t cao ở hai tầng đầu.
3. **Vì sao chốt (1,1,1) cho MRF** (docx §4.2–4.3):
   - Trong 4 schedule (6,6,1), (4,4,1), (2,2,1), (1,1,1), chỉ (1,1,1) nhanh hơn baseline ở cả 1 và 12 luồng.
   - Loss overfit của (1,1,1) chỉ kém (4,4,1) khoảng 1,2%, trong khi (4,4,1) nhiều hơn khoảng 22% tham số.
   - (1,1,1) nhẹ nhất.
4. **Vì sao weight_norm thay BatchNorm** (docx §3):
   - BatchNorm nhạy với batch nhỏ và có độ lệch train/eval trong huấn luyện GAN.
   - weight_norm được gộp lại khi suy luận nên không tốn thêm chi phí.
   - Zero-init chỉ cho identity thật khi dùng với weight_norm.
   - BatchNorm cần SyncBatchNorm khi chạy DDP.

### 7.2. Đối chiếu số liệu trong docx với nguồn gốc

| Nhận định trong docx | Kết quả kiểm | Nguồn kiểm |
|---|---|---|
| Tham số generator: baseline 1.664.768, MRF 1.157.024 | **Khớp**, theo quy ước đếm **cả** `weight_g` của weight-norm. Đếm gộp weight-norm (cách export) cho 1.662.976 và 1.154.560; chênh 1.792 và 2.464 chính là tổng `weight_g` | Đọc state_dict checkpoint 1489/1386 (04/10) |
| Bảng tốc độ (X,X,1): 1 luồng 41,40 / 30,58 / 16,23 / 14,00 ms; 12 luồng 20,06 / 19,53 / 20,84 / 17,30 ms; baseline 24,29 / 19,94 ms | **Khớp nguyên văn** với tool output lúc 2026-09-10T18:04Z (transcript dòng 24550). Đo trên harness proxy (đầu vào 513 kênh), **trong lúc `mbconv_441_run_100ep` đang train** (09:19–18:17Z), nên có tranh chấp tài nguyên | [evidence/mrf_schedule_benchmark_2026-09-10.md](evidence/mrf_schedule_benchmark_2026-09-10.md) |
| Loss overfit 4 schedule: 9,3273 / 8,9734 / 9,4520 / 9,0788 | **Khớp** `/tmp/mrf_sweep.log` và bảng transcript lúc 17:36Z | §2.1; `evidence/raw_t_gt1/mrf_sweep.log` |
| MRF epoch 480: WER 0,1110, UTMOSv2 3,348, RTF 0,0373, so với baseline 0,1206 / 3,136 / 0,0429 | Các con số **khớp** file kết quả (`eval_mrf_111_final_500`, checkpoint epoch 480). Nhưng lần eval này dùng **manifest LJ-500 của baseline**, mà theo split MRF tái dựng có **473/500 câu nằm trong tập train của MRF**. **WER và UTMOSv2 của MRF ở đây bị rò rỉ dữ liệu theo hướng có lợi cho MRF; không dùng làm so sánh chất lượng.** RTF không bị ảnh hưởng bởi rò rỉ, nhưng "đo sạch, máy rảnh" là lời ghi của tác giả, không có log trạng thái máy | `/home/capstone/scripts/eval_mrf_111_final_500.py` (TEST_SET = manifest baseline); split MRF ở journal-evidence-package §4.2 |
| "effective batch=32 qua accumulate_grad_batches" (§3) | **Không chính xác.** Checkpoint ghi `accumulate_grad_batches = null`; batch 16 × 2 GPU DDP mới cho batch danh định 32 | Hparams checkpoint (journal-evidence-package §4.6) |
| "cấu hình novelty cuối cùng được chọn" là MRF(1,1,1) | Đúng tại thời điểm viết docx; **sau đó** SEQ(1,1,1) được train và đưa vào bài. Không mâu thuẫn, nhưng docx không phản ánh lựa chọn hiện tại | Q03 |
| T = 256 / 2048 / 8192 và kênh 256 → 128 → 64 → 32 | Đúng với segment 8192 mẫu (32 frame × 8 × 8 × 4) và cấu trúc upsample đã kiểm | Checkpoint shape `ups.*`; hparams `segment_size` |

### 7.3. Hệ quả cho bài

- Lý do chọn t = 6 ban đầu (thiết lập của MobileNetV2) và lập luận chi phí ∝ t × T là **mạch lạc và kiểm được về cơ chế**. Đếm MAC: hai lớp 1×1 có MAC ≈ 2·C²·t·T.
- Các con số **tốc độ** dùng để chọn schedule đều đo trong điều kiện có tranh chấp tài nguyên. Chỉ nên viết định tính ("in exploratory CPU measurements, only (1,1,1) remained faster than the baseline at both 1 and 12 threads").
- **Không** đưa so sánh chất lượng MRF epoch 480 với baseline trong docx vào bài, vì bị rò rỉ train/test.

Đoạn Design exploration ở §5 vẫn đúng. Có thể thêm câu sau nếu muốn nêu riêng nhánh MRF:

> For the parallel (MRF) arrangement, whose per-stage cost is further multiplied by the number of branches, we evaluated stage-wise schedules (6, 6, 1), (4, 4, 1), (2, 2, 1) and (1, 1, 1); in exploratory, uncontrolled CPU measurements only (1, 1, 1) remained faster than the baseline generator at both 1 and 12 threads, while its single-utterance reconstruction loss was within 1.2% of the best schedule.
