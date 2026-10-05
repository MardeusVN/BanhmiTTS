# Bảng so sánh kiến trúc

Ký hiệu nguồn:

- `R:` = `banhmi_train/vits/utils/resblocks.py`
- `G:` = `banhmi_train/vits/modules/generator.py`
- `N:` = `banhmi_train/vits/utils/normalization.py`
- `C:` = `banhmi_train/vits/utils/commons.py`
- `T:` = `banhmi_train/vits/training.py`
- `SD` = key và shape trong `state_dict` của checkpoint ([evidence/checkpoint_decoder_state_dict.json](evidence/checkpoint_decoder_state_dict.json))
- `P:` = paper MobileNetV2, arXiv v4 ([evidence-index.json](evidence-index.json) → `paper`)

Mức bằng chứng:

- **A**: code hiện tại.
- **B**: bằng chứng của run lịch sử (checkpoint, log).
- **C**: source candidate lịch sử, khôi phục từ lịch sử sửa file.
- **D**: lời kể của tác giả hoặc trợ lý AI.
- **E**: thiếu hoặc chưa giải quyết.

## 1. `ResBlockInverted`: các phép tính theo thứ tự (`R:107–172`)

| # | Thao tác | Kênh vào → ra | Chi tiết | Nguồn | Mức |
|---:|---|---|---|---|---|
| 0 | Input `x` | `C` → — | C = 128 / 64 / 32 sau tầng upsample 1/2/3 | `G:94,126`; SD `pw_expand.weight_v` `[C,C,1]` | A, B |
| 1 | `pw_expand` = `weight_norm(Conv1d(C, C·t, 1))` | C → C·t | kernel 1, stride 1, có bias. **Với t = 1 lớp này vẫn được tạo** (C → C), không bị bỏ. | `R:135–136`; SD shape `[C,C,1]` ở mọi block | A, B |
| 2 | `act1` = `activation_cls(C·t)` | — | SnakeBeta khi resblock ∈ {"mb","mrf"}: `x + (1/β)·sin²(αx)`, α và β tách riêng theo kênh, bị clamp trong [1e-2, 1e2] | `R:137,157`; `G:22,56`; `N:40–84`; SD có `act1.alpha` và `act1.beta` `[1,C,1]` | A; B chỉ chứng minh có tham số α, β, **không** chứng minh công thức |
| 3 | (mask) | — | `xt * x_mask` nếu có mask; Generator gọi `block(x)` **không** truyền mask | `R:158–159`; `G:158,161` | A |
| 4 | `dw` = `weight_norm(Conv1d(C·t, C·t, k, dilation=d, groups=C·t, padding=(k·d−d)//2))` | C·t → C·t | Depthwise; stride 1 (mặc định); dilation = 1 (Generator không truyền); padding "same". k = 3 (SEQ) hoặc 3/5/7 (MRF); có bias | `R:138–140`; `C:23–24`; `G:97,129`; SD `dw.weight_v` `[C,1,k]` | A; SD xác nhận k, groups và kênh; **dilation/padding không thấy được trong SD** |
| 5 | `act2` = `activation_cls(C·t)` | — | SnakeBeta | `R:141,161`; SD `act2.alpha/beta` | A, B (như dòng 2) |
| 6 | `pw_project` = `weight_norm(Conv1d(C·t, C, 1))` | C·t → C | Kernel 1, có bias. **Khởi tạo zero** cho `weight_g` và `bias`, nên block ban đầu là identity | `R:142,152–153`; SD `pw_project.weight_v` `[C,C,1]` | A, C |
| 7 | Activation sau projection | — | **Không có** ("linear bottleneck") | `R:142,164–165`; SD không có tham số activation thứ ba | A; SD phù hợp nhưng không tự chứng minh |
| 8 | Cộng residual `x = xt + x` | C → C | **Luôn cộng**, không điều kiện: stride luôn = 1 và kênh vào = ra theo cách dựng | `R:165` | A |
| 9 | Chuẩn hóa | — | `weight_norm` trên cả 3 conv; **không có BatchNorm** | `R:136,138,142`; SD có `weight_g`/`weight_v`, 0 buffer `running_mean`/`running_var` | A, B |
| 10 | Khởi tạo | — | `init_weights` (normal 0, 0.01) áp lên 3 conv **sau** weight_norm (cùng cách với `ResBlock2`), sau đó zero-init projection | `R:143–153`; `C:18–20` | A |

Từ dòng 1 và 6: với t = 1 (mọi checkpoint cuối), độ rộng bên trong bằng độ rộng block, nên **không có bước mở rộng kênh**. Block khi đó là: pointwise C→C, activation, depthwise, activation, pointwise C→C tuyến tính, cộng residual.

## 2. Tích hợp vào decoder

| Thành phần | HiFi-GAN ResBlock2 (baseline) | Parallel-IR (MRF) | Sequential-IR (SEQ) | Piper (tham chiếu) | Nguồn |
|---|---|---|---|---|---|
| `conv_pre` | Conv1d 192→256, k7 | = | = | = | `G:55`; Piper `models.py` |
| Activation trước mỗi upsample | LeakyReLU 0,1 | **SnakeBeta** | **SnakeBeta** | `F.leaky_relu(x, 0.1)` | `G:56,61,155`; SD `pre_up_snakes.*` chỉ có ở MRF/SEQ |
| Upsample (ConvTranspose1d, weight_norm) | 256→128 (k16, s8); 128→64 (k16, s8); 64→32 (k8, s4) | = | = | = | `G:58–73`; SD `ups.*.weight_v` = `[256,128,16]`, `[128,64,16]`, `[64,32,8]` ở cả 4 checkpoint |
| Block mỗi tầng | 3× ResBlock2: k = 3/5/7, dilation (1,2)/(2,6)/(3,12), LeakyReLU 0,1 trước mỗi conv | 3× ResBlockInverted: k = 3/5/7, t = 1, dilation 1 | 2× ResBlockInverted: k = 3, t = 1, dilation 1 | 3× ResBlock2 (như baseline) | `G:74–141`; SD: baseline 18 conv ResBlock2; MRF 3 block/tầng (dw k = 3/5/7); SEQ 2 block/tầng (dw k = 3) |
| Cách ghép | Song song, cộng rồi ÷3 (MRF fusion) | Song song, cộng rồi ÷3 | **Nối tiếp**, không lấy trung bình | Song song ÷3 | `G:154–166` |
| Activation cuối (trước `conv_post`) | LeakyReLU 0,1 | SnakeBeta | SnakeBeta | `F.leaky_relu(x)` = **0,01** | `G:142,168`; `N:31`; Piper `models.py:364` |
| `conv_post` + tanh | Conv1d 32→1, k7, không bias | = | = | = | `G:143,168–169` |
| `resblock_dilation_sizes` trong hparams | Được dùng | Có trong hparams nhưng **nhánh IR không dùng** | Như MRF | Được dùng | `G:74–132` |
| Discriminator khi train | MPD + DurDisc | + **MRD** | + **MRD** | MPD | `T:203–208`; SD top-level: MRF/SEQ có `model_d_mrd`, baseline/Piper không có |
| MRD lúc inference | — | Không: MRD nằm ngoài `model_g`; graph ONNX Q05 chỉ export generator | Không | — | SD; Q05 |
| Tham số decoder (đã gộp weight-norm) | 1.662.976 | 1.154.560 | 1.107.968 | 1.662.976 | journal-evidence-package `counts_*_recomputed.json` |

**Tên "Sequential-IR" bao gồm những gì?**

- **So với baseline:** đổi loại block; đổi activation **trên toàn decoder** (LeakyReLU → SnakeBeta, kể cả trước upsample và trước `conv_post`); thêm MRD khi train. Code training của SEQ còn có nhánh bỏ update khi gradient không hữu hạn và bước kiểm SDP khi chọn checkpoint.
- **So với Parallel-IR:** khác cách ghép (nối tiếp hay song song), khác **số block mỗi tầng** (2 so với 3), khác **bộ kernel** (3,3 so với 3,5,7), và có/không lấy trung bình. Ngoài ra khác split train (canonical so với split MRF tái dựng, trùng 95,4%) và khác recipe ổn định số như trên.

→ So sánh giữa hai model **không phải** ablation chỉ thay topology.

## 3. Đối chiếu với MobileNetV2 (Sandler et al., arXiv:1801.04381v4)

| Khía cạnh | MobileNetV2: điều paper viết (locator) | HiFi-MobiNet: cài đặt thực tế | Đánh giá |
|---|---|---|---|
| Nguyên lý block | "Inverted residual with linear bottleneck": đầu vào nén → **mở rộng** lên chiều cao → lọc bằng depthwise → **chiếu về bằng convolution tuyến tính** (Abstract và §1, tr.1). Bảng 1 (tr.4): `1×1 conv2d, ReLU6` (k → tk) → `3×3 dwise s=s, ReLU6` → `linear 1×1 conv2d` (tk → k′). §5.1 (tr.6): F(x) = [A∘N∘B]x, với N = ReLU6∘dwise∘ReLU6 | Cùng thứ tự: pointwise → act → depthwise → act → pointwise tuyến tính, cộng shortcut (`R:155–165`) | **Kế thừa mẫu lớp** của Bảng 1 |
| Chiều tín hiệu | Ảnh 2D h×w, depthwise 3×3 (§3.1 tr.2; §4 tr.4) | Conv1d theo trục thời gian của waveform; depthwise qua `groups = C·t` (`R:139`) | Điều chỉnh của dự án (1D) |
| Activation | ReLU6 sau lớp mở rộng và sau depthwise (Bảng 1; §4 tr.4: "We use ReLU6 as the non-linearity") | SnakeBeta có tham số học được, ở **cùng vị trí** (`R:137,141`) | Khác paper (điều chỉnh của dự án) |
| Chuẩn hóa | Batch normalization khi train (§4 tr.4; §6.1 tr.6: "batch normalization after every layer") | weight_norm, không BatchNorm (`R:136–142`; SD) | Khác paper |
| Expansion | Hằng số, 5–10 cho kết quả gần nhau; dùng **6** ngoại trừ lớp đầu (§4 tr.4). Bảng 2 (tr.5): bottleneck đầu tiên có **t = 1**. §3.4 (tr.4): expansion < 1 là residual cổ điển; "expansion ratio greater than 1 is the most useful" | **t = 1 ở mọi tầng** của checkpoint cuối (hparams `mb_expansion=[1,1,1]`; SD). Không mở rộng kênh, nên đặc tính "inverted" (bên trong rộng hơn đầu vào) **không xuất hiện**. Lớp pointwise thứ nhất vẫn tồn tại (C→C) | Dùng một giá trị t mà paper có trong Bảng 2, nhưng **không** phải thiết lập t > 1 mà paper coi là hữu ích nhất. Báo cáo của tác giả cũng ghi block (1,1,1) "gần MobileNetV1 hơn" (`docs/mbconv_resblock_report.md:105–107`, mức D). **Cập nhật 05/10:** dự án đã thực sự bắt đầu với t = (6,6,6) và thử (4,4,1) trong các run thăm dò (đọc từ shape checkpoint), rồi giảm dần về (1,1,1). Xem [expansion-sweep.md](expansion-sweep.md) |
| Kernel depthwise | Luôn 3×3 (§4 tr.4; chú thích Bảng 2 tr.5) | SEQ: k = 3 (1D). MRF: k = 3/5/7 | SEQ phù hợp kích thước 3; MRF khác |
| Projection tuyến tính | "linear 1×1 conv2d" (Bảng 1); lý do ở §3.2 (tr.2–3); ablation §6.4 và Hình 6a (tr.8): linear bottleneck tốt hơn | Không có activation sau `pw_project` (`R:142,164`) | **Kế thừa** |
| Residual | Shortcut nối trực tiếp giữa các bottleneck (§3.3 tr.3–4; Hình 3b). Có Add ở block stride 1, không có Add ở block stride 2 (Hình 4d tr.5); lớp đầu của mỗi chuỗi có stride s (chú thích Bảng 2). Ablation §6.4 (tr.8) | Shortcut identity luôn có; block luôn stride 1, kênh vào = ra (`R:165`) | **Kế thừa** (dạng stride 1) |
| Khởi tạo | Paper không quy định zero-init projection | Zero-init `pw_project` (weight_g, bias) để block bắt đầu là identity (`R:145–153`) | Thiết kế của dự án |
| Cách xếp block | Mỗi dòng Bảng 2 là chuỗi n block giống nhau (n = 1–4), lồng trong backbone giảm độ phân giải (Bảng 2 tr.5) | SEQ: 2 block nối tiếp sau mỗi lớp upsample ConvTranspose. MRF: 3 nhánh song song kernel khác nhau, lấy trung bình (cơ chế MRF của HiFi-GAN, không phải MobileNetV2) | SEQ tương tự việc lặp block; MRF là cách ghép của HiFi-GAN. Bối cảnh (decoder vocoder GAN tăng độ phân giải) khác hoàn toàn |
| Cài đặt chính thức | "The official implementation is available as part of TensorFlow-Slim [4]" (§1 tr.1) | Không có comment, import hay cấu trúc nào trỏ tới TF-Slim; code là PyTorch viết mới (xem báo cáo §1) | Không có bằng chứng port từ code chính thức |
| Comment trong code: "expansion=6/kernel=3/blocks_per_stage=2 (true MobileNetV2 defaults)" (`G:45`) | Expansion 6 và kernel 3 khớp §4/Bảng 2. **Paper không có "blocks_per_stage = 2"**: số lần lặp n thay đổi 1–4 (Bảng 2) | — | Comment **chỉ đúng một phần** |

## 4. SnakeBeta và MRD: nguồn ý tưởng và nguồn gốc kỹ thuật (cập nhật 05/10/2026)

Chi tiết và locator: [snakebeta-mrd-attribution.md](snakebeta-mrd-attribution.md). Theo tác giả, cả hai là ý tưởng lấy từ BigVGAN (mức D).

| Thành phần | Nguồn gốc kỹ thuật | Có trong BigVGAN? | Khác biệt của dự án |
|---|---|---|---|
| Snake | arXiv:2006.08195 (Ziyin, Hartwig, Ueda, 2020) | Paper §3.2: Snake một tham số α theo kênh | — |
| SnakeBeta (α, β tách riêng) | Code chính thức NVIDIA/BigVGAN `activations.py` (commit `4dbc17b`, MIT) | **Chỉ có trong code**, không có trong paper | Không anti-aliasing (BigVGAN §3.3 luôn lọc); tham số hóa abs+clamp kiểu EdgeTTS thay cho tùy chọn log-scale; dùng trên toàn decoder IR |
| MRD | UnivNet §3.2, §4.3: 3 bộ STFT (1024,120,600), (2048,240,1200), (512,50,240) | Paper §3.1: dùng MRD **thay** MSD | Dự án **thêm** MRD cạnh MPD và `DiscriminatorS` (`vits/modules/discriminators.py:97–108,156–169`); code đến từ EdgeTTS; cùng 3 bộ STFT; chỉ dùng khi train |
