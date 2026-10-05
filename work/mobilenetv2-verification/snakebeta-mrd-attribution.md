# SnakeBeta và MRD: đối chiếu nguồn ý tưởng (BigVGAN) và nguồn gốc kỹ thuật

Theo câu trả lời của tác giả ngày 05/10/2026 (mức D): SnakeBeta activation và MRD cho discriminator là **ý tưởng lấy từ BigVGAN**. Phần dưới xác minh BigVGAN thực sự chứa gì, thành phần gốc đến từ đâu, và code của dự án khác các nguồn đó ở điểm nào.

**Nguồn đã đọc** (hash/ngày truy cập trong [evidence-index.json](evidence-index.json)):

| Nguồn | Phiên bản | Truy cập |
|---|---|---|
| Lee et al., "BigVGAN: A Universal Neural Vocoder with Large-Scale Training", ICLR 2023, arXiv:2206.04658 | **v2** (dấu PDF "16 Feb 2023") | 2026-10-04T17:42Z |
| Jang et al., "UnivNet: A Neural Vocoder with Multi-Resolution Spectrogram Discriminators for High-Fidelity Waveform Generation", arXiv:2106.07889 | **v1** (dấu PDF "15 Jun 2021") | 2026-10-04T17:42Z |
| Code chính thức NVIDIA/BigVGAN, `activations.py`, nhánh `main` | Commit gần nhất chạm file: `4dbc17bc01a59f2c2bca2c19d44c48f6d7eaec64` (2024-07-17); repo license **MIT** (GitHub API) | 2026-10-04T17:42Z |

PDF và file code upstream không được đưa vào gói; chỉ lưu hash.

## 1. SnakeBeta

| Mục | Nguồn ngoài (locator) | Cài đặt dự án (`banhmi_train/vits/utils/normalization.py:40–84`) | Đánh giá |
|---|---|---|---|
| Hàm Snake | BigVGAN §3.2 (tr.4): Snake f_α(x) = x + (1/α)·sin²(αx), α học được **theo kênh**, dẫn nguồn "Liu et al., 2020". Ghi chú upstream dẫn tới arXiv:2006.08195 | — | Snake gốc là của paper arXiv:2006.08195, không phải BigVGAN; BigVGAN là paper đưa Snake vào vocoder (§3.2, đóng góp 1 ở tr.2) |
| **SnakeBeta** (α, β tách riêng) | **Không có trong paper BigVGAN** (§3.2 chỉ mô tả Snake với một α). Có trong **code chính thức** `activations.py`: class `SnakeBeta`, "SnakeBeta ∶= x + 1/b · sin²(xa)", β "controls magnitude", tham số `alpha_logscale` | x + (1/β)·sin²(αx), với α, β theo kênh, khởi tạo bằng 1 | Phải ghi nguồn là **code chính thức BigVGAN**, không phải paper |
| Tham số hóa | Upstream: tùy chọn log-scale (`alpha_logscale`, dùng `exp`) | **Linear-space `abs()` + clamp trong [1e-2, 1e2]**. Docstring ghi rõ đây là cách của EdgeTTS (`TEMPORARY EXPERIMENT (2026-08-26)… swapped to EdgeTTS's linear-space abs()+clamp()`) | Khác upstream |
| Anti-aliasing | BigVGAN §3.3 (tr.4): Snake được dùng **có lọc** (upsample 2×, Snake, downsample 2× với bộ lọc low-pass, trong module AMP); Hình 1 | **Không có anti-aliasing.** SnakeBeta gọi trực tiếp. Docstring của bản port trong dự án (`banhmi_train/BigVGan/activations.py:5–9`) cũng ghi việc gọi trực tiếp "omits BigVGAN's anti-aliasing and is a different, weaker variant" | Khác BigVGAN; phải nêu rõ |
| Vị trí dùng | BigVGAN: trong mọi lớp residual dilated conv (AMP) và trước Conv1d cuối (Hình 1) | Trong `ResBlockInverted` (sau pointwise thứ nhất và sau depthwise), trước mỗi upsample, và trước `conv_post` | Vị trí theo kiến trúc của dự án |

**Cách viết đề xuất:**

> "Snake-Beta activations (the two-parameter Snake variant from the official BigVGAN implementation; Lee et al., 2023), applied without BigVGAN's anti-aliased resampling."

Nếu muốn trích nguồn gốc của Snake, thêm arXiv:2006.08195 (Ziyin, Hartwig, Ueda, 2020; arXiv ghi tác giả đầu "Ziyin, Liu" nên trích là "Ziyin et al.", dù BigVGAN trích "Liu et al., 2020").

## 2. MRD

| Mục | Nguồn ngoài (locator) | Cài đặt dự án | Đánh giá |
|---|---|---|---|
| Nguồn gốc | **UnivNet** đề xuất "multi-resolution spectrogram discriminator (MRSD)" (§3.2, tr.2; Hình 1b/2b): nhiều sub-discriminator nhận phổ biên độ tuyến tính ở nhiều bộ tham số STFT | — | MRD gốc là của UnivNet |
| Vai trò trong BigVGAN | BigVGAN §2 (tr.2): "UnivNet (Jang et al., 2020; 2021) uses the multi-resolution discriminator (MRD)". §3.1 (tr.3): MRD của Jang et al.; "replacing MSD with MRD improves audio quality"; mục Training objectives: giống HiFi-GAN nhưng **thay MSD bằng MRD** | BanhmiTTS **giữ** MPD kèm discriminator scale (`DiscriminatorS`) và **thêm** MRD (cộng loss) | Ý tưởng từ BigVGAN (theo tác giả), nhưng cách ghép khác: thêm vào chứ không thay thế |
| Bộ tham số STFT | UnivNet §4.3 (tr.3): (1024, 120, 600), (2048, 240, 1200), (512, 50, 240) | `vits/modules/discriminators.py:157`: ((512, 50, 240), (1024, 120, 600), (2048, 240, 1200)) | Cùng 3 bộ, khác thứ tự |
| Cấu trúc sub-discriminator | UnivNet Hình 2b (tr.3): Conv2d 32 kênh, kernel (3,9); 3 lớp stride (1,2); Conv2d (3,3); đầu ra Conv2d (1,(3,3)); LReLU | `vits/modules/discriminators.py:111–153`: Conv2d 1→32 (3,9); 3× (3,9) stride (1,2); (3,3); `conv_post` 32→1 (3,3); weight_norm; LeakyReLU 0,1 | Khớp cấu trúc chính. Slope LReLU: UnivNet ghi α = 0,2 cho generator (§4.3); slope của discriminator UnivNet chưa được kiểm (E) |
| Nguồn của code | — | Docstring `vits/modules/discriminators.py:8–10`: "MultiResolutionDiscriminator (UnivNet-style, **EdgeTTS addition** beyond vanilla Piper)". `EdgeTTS/src/python/piper_train/vits/models.py:763–844` có class cùng tên với cùng 3 bộ tham số | Code MRD mà MRF/SEQ dùng đến từ **EdgeTTS**, không phải bản port BigVGAN trong `banhmi_train/BigVGan/discriminators.py` (bản này phục vụ nhánh BigVGAN riêng) |
| Loss | UnivNet Eq. 3–4 và BigVGAN: LSGAN | `training.py`: LSGAN (`discriminator_loss`/`generator_loss`) + feature matching; hệ số MRD = 1,0 | Phù hợp họ LSGAN |
| Lúc inference | — | Không: `model_d_mrd` nằm ngoài `model_g` | Chỉ dùng khi train |

**Cách viết đề xuất:**

> "a multi-resolution spectrogram discriminator (MRD; Jang et al., 2021), as adopted in BigVGAN (Lee et al., 2023), added alongside the multi-period and scale discriminators; it is used only during training."

Thêm một câu "unlike BigVGAN, which replaces the scale discriminator with MRD" nếu muốn nêu rõ khác biệt.

## 3. Hệ quả

- Nên trích dẫn **cả hai**: BigVGAN (nguồn ý tưởng theo tác giả, nơi có SnakeBeta trong code và cấu hình MPD+MRD) và **UnivNet** (nguồn gốc của MRD). Snake gốc là arXiv:2006.08195.
- Không gọi decoder IR là "BigVGAN-style". Decoder **không có** module AMP hay anti-aliasing; nó chỉ mượn activation (biến thể khác) và MRD.
- SnakeBeta và MRD luôn đi kèm loại block IR (`INVERTED_RESBLOCKS`). Điều này củng cố kết luận rằng so sánh với baseline là so sánh **cả gói thiết kế**.
