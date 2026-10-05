# Xác minh liên hệ giữa MobileNetV2 và decoder Sequential-IR / Parallel-IR

Ngày: 04/10/2026; cập nhật 05/10/2026 lượt 1 (mục 6 và kết luận) và lượt 2 (mục 7: literature review, lý do t = 6 theo docx, khuyến nghị tên; bản 04/10 giữ ở mục 8; tài liệu mới: [author-responses.md](author-responses.md), [snakebeta-mrd-attribution.md](snakebeta-mrd-attribution.md), [expansion-sweep.md](expansion-sweep.md)). Phạm vi: chỉ đọc repository BanhmiTTS và artifact của dự án. Lượt này không sửa code, không train, export, quantize, benchmark hay synthesis. Riêng `state_dict` của checkpoint chỉ được đọc tên key và shape.

Đã dùng skill `evidence-audit` và `scientific-critical-thinking`, đã cài trong `.claude/skills/`.

**Mức bằng chứng:**

| Mức | Nghĩa |
|---|---|
| **A** | Cài đặt hiện tại đã xác minh (code ở HEAD `0a9bec2`; các file được trích dẫn không có thay đổi chưa commit) |
| **B** | Bằng chứng của run lịch sử đã xác minh (key/shape và hparams trong checkpoint, log) |
| **C** | Source candidate lịch sử (văn bản khôi phục từ lịch sử sửa file, hoặc bản sao trên WSL); **không** phải hash byte lúc runtime |
| **D** | Chỉ là lời kể của tác giả hoặc trợ lý AI (comment, báo cáo, transcript) |
| **E** | Thiếu hoặc chưa giải quyết |

Các đoạn code kèm số dòng: [code-excerpts.md](code-excerpts.md). Hash và locator: [evidence-index.json](evidence-index.json). Bảng chi tiết: [architecture-comparison.md](architecture-comparison.md).

---

## 1. Nguồn gốc block

**Class:** `ResBlockInverted`, tại `banhmi_train/vits/utils/resblocks.py:107–172`, cùng file với `ResBlock1`/`ResBlock2`.

| Câu hỏi | Kết quả | Mức |
|---|---|---|
| Có citation hay comment nhắc MobileNetV2 không? | Có, nhưng đều do tác giả/trợ lý tự viết: docstring `resblocks.py:108–123` ("Inverted-residual / MBConv-style block (MobileNetV2, Sandler et al. 2018 — also the shape of Conformer's convolution module)…"); comment `generator.py:42–49`; comment trong config `banhmi_mbconv.yaml`, `banhmi_mrf.yaml`; báo cáo `docs/mbconv_resblock_report.md:1–11` | D |
| README hay LICENSE nói gì? | `README.md` không nhắc MobileNet hay inverted residual. Repository **không có file LICENSE**. | A (vắng mặt) |
| Git history có giúp truy nguồn? | Không. `ResBlockInverted` xuất hiện lần đầu trong commit `66274eb` (28/09/2026), là commit gộp lớn, *sau* khi MRF đã train xong. Git không có lịch sử chi tiết hơn. | A |
| Có upstream (URL, commit, license)? | **Không tìm thấy.** Đã tìm `class ResBlockInverted`, `pw_expand`, `InvertedResidual`, `class MBConv` trong toàn bộ `FPT-Graduation-Project`: chỉ thấy bản của chính BanhmiTTS, các bản sao trong archive, và `test_function/compare_generators.py`. Không có comment kiểu "Ported from…". Để đối chiếu, các module được port trong cùng repo đều ghi rõ nguồn: `banhmi_train/BigVGan/generator.py:1` "Ported from the official NVIDIA/BigVGAN repo's models.py"; `banhmi_train/Vocos/convnext.py:1` "Ported from the official gemelo-ai/vocos repo's vocos/modules.py". | A (vắng mặt); **E** cho "chắc chắn không có upstream" |
| Lịch sử tạo block | Transcript phiên Claude Code `e735f766`:<br>(i) dòng 22444, **2026-09-09T18:04:12Z**: tác giả mô tả cấu trúc *"Pointwise → weightnorm → SnakeBeta → Depthwise → weightnorm → SnakeBeta → Pointwise → Weightnorm → Linear… có residual block"* và hỏi *"Bạn thấy nó giống cấu trúc nào không?"*;<br>(ii) dòng 22453, 18:05:09Z: **trợ lý AI** trả lời rằng cấu trúc khớp MobileNetV2 inverted residual/linear bottleneck (và Conformer conv module);<br>(iii) dòng 22456: tác giả yêu cầu "thử giúp tôi";<br>(iv) dòng 22469, 18:09:36Z: trợ lý **viết mới** class bằng lệnh Edit. Bản đầu dùng k = 7, t = 2 mặc định và **chưa có** zero-init; zero-init được thêm sau (báo cáo `mbconv_resblock_report.md:66–85`). Trích nguyên văn: [evidence/transcript_excerpt_2026-09-09.md](evidence/transcript_excerpt_2026-09-09.md). | C (văn bản code) + D (ý đồ thiết kế) |
| Kết luận nguồn gốc | Code của block được **viết mới trong dự án** (PyTorch, AI hỗ trợ), theo cấu trúc tác giả mô tả. **Không có bằng chứng** sửa từ code có sẵn. Việc gắn với MobileNetV2 được trợ lý đưa ra **sau** khi tác giả đã mô tả cấu trúc. Tác giả có lấy cảm hứng từ MobileNetV2 trước đó hay không: **chưa xác định** (E). Không suy ra nguồn gốc từ sự giống nhau về cấu trúc. Bằng chứng hiện có không loại trừ khả năng trợ lý tái tạo một mẫu code phổ biến. | — |

---

## 2. Cài đặt thực tế

Xem bảng đầy đủ ở [architecture-comparison.md §1](architecture-comparison.md#1-resblockinverted-các-phép-tính-theo-thứ-tự-r107172). Tóm tắt (mức A, kèm B ở phần shape):

```
x [B,C,T] ─► pw_expand: WN(Conv1d C→C·t, k=1, bias) ─► SnakeBeta(C·t)
          ─► dw: WN(Conv1d C·t→C·t, k, groups=C·t, stride 1, dilation 1, pad=(k−1)/2, bias) ─► SnakeBeta(C·t)
          ─► pw_project: WN(Conv1d C·t→C, k=1, bias; weight_g=0, bias=0 at init)   [no activation]
          ─► + x  (unconditional identity shortcut)
```

- **Expansion = 1** (giá trị của mọi checkpoint cuối): `pw_expand` **vẫn được tạo**, với shape `[C,C,1]` trong state_dict ở mọi block (mức B). Lớp này không bị bỏ.
- **Chuẩn hóa:** `weight_norm` trên cả 3 conv; không có BatchNorm, và state_dict không có buffer `running_*` (mức B).
- **Activation:** SnakeBeta được chọn qua `INVERTED_RESBLOCKS` (`generator.py:22,56`). Code lúc train dùng cờ `use_snake`; hparams trong checkpoint MRF/SEQ có `use_snake: True`.
- **Residual** không có điều kiện, vì stride luôn bằng 1 và kênh vào bằng kênh ra theo cách dựng.
- Block **không** giống y hệt cài đặt MobileNetV2 chuẩn. Khác về activation, chuẩn hóa, zero-init, chiều tín hiệu 1D, và expansion = 1.

---

## 3. Tích hợp vào decoder

Bảng đầy đủ: [architecture-comparison.md §2](architecture-comparison.md#2-tích-hợp-vào-decoder).

- **Phần được thay:** chỉ khối residual sau mỗi lớp upsample (`generator.py:74–141`).
  - Baseline: 3 ResBlock2 song song, lấy trung bình.
  - Parallel-IR: 3 ResBlockInverted song song (k = 3/5/7), lấy trung bình.
  - Sequential-IR: 2 ResBlockInverted nối tiếp (k = 3).
  - Expansion = 1 ở mọi tầng của cả hai model IR.
- **Phần giữ nguyên:** `conv_pre`, ba lớp ConvTranspose1d (stride 8/8/4, kernel 16/16/8, kênh 256→128→64→32), `conv_post`, tanh. Đã xác nhận bằng shape `ups.*` giống nhau ở 4 checkpoint.
- **Phần đổi theo** (gắn với loại block, không tùy chọn được):
  - SnakeBeta thay LeakyReLU **trên toàn decoder**, kể cả trước mỗi upsample và trước `conv_post`;
  - MRD khi train (`training.py:203–208`). MRD không thuộc `model_g`, nên **không** dùng lúc inference.
- **Sequential-IR không chỉ là thay đổi cách xếp block.**
  - So với Parallel-IR, còn khác số block mỗi tầng (2 so với 3), bộ kernel (3,3 so với 3,5,7), có hay không lấy trung bình, split train, và code ổn định số/chọn checkpoint.
  - So với baseline, còn khác activation toàn decoder, MRD và recipe.
  - → **Không** được gọi là topology-only ablation.

---

## 4. Code hiện tại và code lúc chạy

| Hạng mục | Bằng chứng | Mức |
|---|---|---|
| Config lưu cùng run | Hparams trong checkpoint: `resblock` ("mrf"/"mb"), `mb_expansion` [1,1,1], `use_snake` True, `use_mrd` True, tham số upsample. `seq111_final/hparams.yaml` cũng ghi các giá trị này. **Không lưu** `mb_kernel_size`, `mb_blocks_per_stage`, `mb_mrf_kernel_sizes`; các giá trị này phải suy ra từ shape. | B |
| Commit hoặc source hash ghi lúc chạy | **Không có**, cả cho train lẫn cho eval Harvard. WSL không có Git. | E |
| Source candidate lúc train | `SOURCE_HISTORY_RECOVERY.json` → `phase_source_candidates`: trước cả 6 lần khởi chạy MRF v0–v2 và SEQ v0–v2, bản `resblocks.py` cuối cùng trong lịch sử sửa (sửa lúc 2026-09-09T18:49Z) có hash văn bản LF `cb9875ea1cec5c20…`, **trùng** `resblocks.py` hiện tại. Bản `generator.py` cũ (`c1548539…`) chỉ khác bản hiện tại ở cách chọn activation (`use_snake` → `INVERTED_RESBLOCKS`) và comment; phần dựng block và forward giống nhau. | C |
| Source lúc eval Harvard (03/10) | Văn bản LF của 4 file trên WSL (`resblocks.py`, `generator.py`, `normalization.py`, `commons.py`) **trùng** bản Windows hiện tại. Không có bản ghi byte lúc runtime; không dùng timestamp để chứng minh. | C |
| Log liên kết với checkpoint | Log Harvard ghi đường dẫn checkpoint và `resblock=mrf`/`resblock=mb`. Hash checkpoint hiện tại khớp Q01. Log train có `Restored all states`. | B |
| Đối chiếu state_dict với block | [evidence/checkpoint_decoder_state_dict.json](evidence/checkpoint_decoder_state_dict.json) | B |

**State_dict xác nhận được:**

- Số block mỗi tầng: MRF 3, SEQ 2.
- C = 128/64/32 và t = 1 (`pw_expand` `[C,C,1]`).
- Depthwise (`dw.weight_v` `[C,1,k]`) với k = 3/5/7 (MRF) và 3 (SEQ).
- `pw_project` `[C,C,1]`.
- Weight-norm (cặp `weight_g`/`weight_v`), có bias, không có BatchNorm.
- Có tham số `act1`/`act2` (α, β `[1,C,1]`) cùng `pre_up_snakes`/`final_snake`; không có tham số activation thứ ba trong block.
- Shape upsample.
- Có `model_d_mrd` ở top-level của checkpoint MRF/SEQ.

**State_dict không xác nhận được:**

- Công thức activation: chỉ biết có tham số α, β.
- **Thứ tự forward**, việc cộng residual, việc không có activation sau projection.
- Dilation và padding của depthwise.
- Việc chia trung bình (MRF) hay ghép nối tiếp (SEQ).
- Byte source đã chạy.

---

## 5. Đối chiếu với paper MobileNetV2

**Nguồn đã đọc:** arXiv:1801.04381, bản **v4** (dấu PDF "21 Mar 2019"), truy cập 2026-10-04T14:39Z từ `https://arxiv.org/pdf/1801.04381`, SHA-256 PDF `1f4c30fa…1736`. File PDF không được đưa vào gói.

Bảng chi tiết có locator: [architecture-comparison.md §3](architecture-comparison.md#3-đối-chiếu-với-mobilenetv2-sandler-et-al-arxiv180104381v4).

**Tóm tắt:**

- **Kế thừa:** thứ tự lớp pointwise → depthwise → pointwise **tuyến tính**, cùng shortcut identity giữa hai đầu block (Bảng 1 tr.4; §3.2–3.3; Hình 3; §5.1 tr.6).
- **Điều chỉnh của dự án:**
  - Conv1d cho waveform;
  - SnakeBeta thay ReLU6 (§4);
  - weight_norm thay BatchNorm (§4, §6.1);
  - zero-init projection;
  - kernel 5/7 trong Parallel-IR (paper dùng 3×3, §4).
- **Expansion:** paper dùng t = 6 và cho rằng t > 1 hữu ích nhất (§3.4, §4); chỉ bottleneck đầu tiên có t = 1 (Bảng 2). HiFi-MobiNet dùng t = 1 ở **mọi** tầng, nên phần "mở rộng" của inverted residual không được dùng.
- **Cách xếp:** SEQ tương tự việc lặp n block của Bảng 2. Cách ghép song song lấy trung bình của Parallel-IR đến từ HiFi-GAN, **không** từ MobileNetV2.
- Comment "true MobileNetV2 defaults … blocks_per_stage=2" (`generator.py:45`) chỉ đúng phần expansion 6 và kernel 3.
- Lợi ích bộ nhớ: paper nói về inference tiết kiệm bộ nhớ ở §5.1, nhưng đó là cho thiết lập của paper. Dự án **chưa có** bằng chứng về băng thông hay bộ nhớ.

---

## 6. Kết luận về cách viết (cập nhật 05/10/2026 sau câu trả lời của tác giả)

Câu trả lời của tác giả nằm ở [author-responses.md](author-responses.md):

- Block **chỉ dựa trên MobileNetV2**.
- **SnakeBeta** và **MRD** lấy ý tưởng từ **BigVGAN**.
- Các cấu hình **t > 1** đưa vào bài, kèm giải thích chi tiết.

### Đánh giá câu "MobileNetV2-inspired one-dimensional inverted-residual blocks"

- **"one-dimensional":** đúng (mức A, B).
- **"MobileNetV2-inspired":** **đủ cơ sở để dùng.** Tác giả đã xác nhận ý đồ (mức D), và cấu trúc block khớp mẫu lớp ở Bảng 1 của MobileNetV2 (mức A, B, kèm locator trong paper). Transcript ghi tên MobileNetV2 lần đầu xuất hiện trong câu trả lời của trợ lý; điều này không mâu thuẫn với lời tác giả.
- **"inverted-residual":** giữ được, **kèm điều kiện**:
  - Ghi rõ dự án bắt đầu với t = 6 và kernel 3 như MobileNetV2, rồi chuyển sang **t = 1** cho mọi model báo cáo (xem [expansion-sweep.md](expansion-sweep.md)).
  - Nói rõ rằng ở t = 1 không có mở rộng kênh, nhưng lớp pointwise thứ nhất vẫn được giữ.
  - Ablation `noexpand` trong sweep: bỏ lớp này làm loss overfit tăng.
- **SnakeBeta và MRD** ([snakebeta-mrd-attribution.md](snakebeta-mrd-attribution.md)):
  - SnakeBeta có trong **code chính thức** của BigVGAN, **không** có trong paper (paper chỉ mô tả Snake một tham số, §3.2). Dự án dùng SnakeBeta **không có anti-aliasing** và tham số hóa khác.
  - MRD gốc là của **UnivNet** (§3.2, §4.3); BigVGAN dùng MRD để **thay** MSD (§3.1). Dự án **thêm** MRD bên cạnh MPD và discriminator scale.
  - Code MRD của dự án đến từ EdgeTTS.

### Phân biệt các loại nhận định

| Loại | Nội dung |
|---|---|
| Kế thừa từ MobileNetV2 | Thứ tự pointwise–depthwise–pointwise tuyến tính; shortcut identity; khái niệm expansion factor; điểm xuất phát t = 6, kernel 3 |
| Kế thừa ý tưởng từ BigVGAN (theo tác giả) | Activation Snake họ BigVGAN, cụ thể biến thể SnakeBeta của code chính thức; dùng MRD cạnh MPD |
| Nguồn gốc kỹ thuật cần trích | Snake: arXiv:2006.08195. MRD: UnivNet (Jang et al., 2021) |
| Thiết kế của dự án | Conv1d; weight_norm; zero-init projection; t = 1 sau khi khám phá t > 1; k = 3 (SEQ) hoặc 3/5/7 với lấy trung bình kiểu HiFi-GAN (MRF); SnakeBeta không anti-aliasing trên toàn decoder; MRD thêm vào chứ không thay MSD |
| Kết quả thực nghiệm đã có | Số tham số decoder; RTF và điểm Harvard-720 PyTorch, so sánh cấp hệ thống, có confounder (journal-evidence-package); sweep overfit và các run t > 1 chỉ là khám phá thiết kế |
| Chưa xác lập | Novelty so với literature vocoder; lợi ích do băng thông bộ nhớ; chất lượng tương đương; vai trò nhân quả riêng của block, của SnakeBeta hay của MRD |

### Đoạn Methods đề xuất (tiếng Anh, chỉ dùng thông tin đã xác minh)

> **Decoder residual blocks.** Inspired by MobileNetV2 (Sandler et al., 2018), the Parallel-IR and Sequential-IR decoders replace the HiFi-GAN ResBlock2 groups that follow each transposed-convolution upsampling layer with one-dimensional blocks that follow the MobileNetV2 bottleneck residual pattern (Sandler et al., 2018, Table 1): a 1×1 (pointwise) convolution, a depthwise convolution (one group per channel, stride 1, dilation 1, "same" padding), and a final 1×1 projection with no subsequent activation, wrapped by an identity shortcut. Unlike MobileNetV2, we use weight normalization instead of batch normalization and zero-initialize the projection so that each block starts as an identity mapping. Following BigVGAN (Lee et al., 2023), the activations are periodic: we use the two-parameter Snake-Beta variant from the official BigVGAN implementation (Snake: Ziyin et al., 2020), applied after the first pointwise and the depthwise convolutions and elsewhere in the decoder in place of LeakyReLU, but without BigVGAN's anti-aliased resampling. Starting from the MobileNetV2 setting of expansion factor 6, we reduced the expansion at the later, high-time-resolution stages for efficiency and finally used an expansion factor of 1 at every stage in all reported models (see Design exploration); the inner width therefore equals the block width (128, 64 and 32 channels after the three upsampling layers). Sequential-IR applies two such blocks with kernel size 3 in series at each stage, whereas Parallel-IR applies three blocks with kernel sizes 3, 5 and 7 in parallel and averages their outputs, following HiFi-GAN's multi-receptive-field fusion. The upsampling layers (strides 8, 8, 4; kernel sizes 16, 16, 8), the input and output convolutions and the tanh output are identical to the baseline decoder. For training, both variants add a multi-resolution spectrogram discriminator (MRD; Jang et al., 2021), as adopted in BigVGAN, alongside the multi-period and scale discriminators; the MRD is not used at inference. Comparisons with the baseline therefore evaluate this combined design rather than the block topology alone.

Đoạn "Design exploration" đi kèm, cùng các ghi chú phạm vi, nằm ở [expansion-sweep.md §5](expansion-sweep.md).

Trích dẫn Snake: arXiv:2006.08195, "Neural Networks Fail to Learn Periodic Functions and How to Fix It". Trang arXiv ghi tác giả "Ziyin, Liu; Hartwig, Tilman; Ueda, Masahito" (2020-06-15; truy cập 2026-10-04T17:50Z), nên viết **Ziyin et al., 2020**. Paper BigVGAN trích là "Liu et al., 2020", và comment trong code ghi "Liu, Hartwig, Ueda".

---

## Kết luận (cập nhật 05/10/2026)

**(1) Claim đủ bằng chứng để bổ sung**

- Block Conv1d theo thứ tự pointwise → SnakeBeta → depthwise (stride 1) → SnakeBeta → pointwise tuyến tính, cộng shortcut identity; dùng weight-norm, zero-init projection. Mức A, đúng cấu trúc với checkpoint (B).
- **Lấy cảm hứng từ MobileNetV2** (tác giả xác nhận) và theo mẫu lớp Bảng 1.
- Mọi model báo cáo dùng t = 1; kênh 128/64/32. SEQ có 2 block k = 3 nối tiếp; MRF có 3 nhánh k = 3/5/7 lấy trung bình. Phần upsample giống baseline.
- Các run khám phá đã thực sự dùng t = (6,6,6) và (4,4,1) (đọc từ shape checkpoint). Sweep overfit ghi lại trình tự t = 6 → (4,4,1) → (2,2,1) → (1,1,1), có số liệu và timestamp (mức H/B).
- SnakeBeta là biến thể trong code chính thức BigVGAN; MRD là của UnivNet và được BigVGAN dùng. Cả hai chỉ đi kèm loại block IR; MRD chỉ dùng khi train.

**(2) Claim cần giới hạn**

- "Inverted-residual": phải ghi t = 1 và lý do chuyển từ t = 6.
- "SnakeBeta from BigVGAN": ghi "official implementation", "without anti-aliasing".
- "MRD from BigVGAN": ghi nguồn gốc UnivNet, và rằng MRD được thêm vào chứ không thay MSD.
- Sweep t > 1: 1 câu, 1 seed, đầu vào proxy, không GAN; chỉ dùng để chọn cấu hình.
- RTF "t = 6 chậm ~3,7×": đo song song với train, khác ngày với baseline. Chỉ được mô tả định tính.
- "Sequential-IR khác Parallel-IR ở cách xếp": thực tế còn khác số block, bộ kernel, lấy trung bình, split và recipe.

**(3) Claim chưa thể xác minh**

- Novelty hoặc "first".
- Lợi ích do băng thông bộ nhớ (profiling 47/84 ms chỉ có trong báo cáo).
- Chất lượng tương đương.
- Hiệu ứng nhân quả riêng của block, của t, của SnakeBeta hay của MRD.
- Byte source lúc runtime.
- Chất lượng của các run t > 1 so với model cuối (khác split, khác số epoch).

**(4) Câu hỏi cho tác giả** (tối đa 3)

1. Bạn đã khảo sát literature về các vocoder hoặc TTS dùng depthwise-separable hay inverted-residual block chưa? Đây vẫn là điều kiện trước khi viết bất kỳ câu nào về novelty.
2. Có còn log profiling theo từng lớp (con số 47/84 ms ở t = 6) hoặc log RTF đo sạch của run t = 6 không? Nếu không, đoạn Design exploration sẽ chỉ nêu lý do về mặt MAC và không đưa con số.
3. Giữ tên "Parallel-IR/Sequential-IR" (kèm định nghĩa t = 1), hay đổi tên khác?

---


## 7. Cập nhật lượt 2 (05/10/2026): literature, lý do t = 6, tên gọi

### 7.1. Literature review ([literature-review.md](literature-review.md), [references.bib](references.bib))

- Đã có trước:
  - **Depthwise-separable trong generator HiFi-GAN:** Tang et al., 2022 (abstract); DeepGAN, 2024 (abstract).
  - MISRNet (2022) dùng DSC làm baseline và **cho MOS thấp hơn** (3,52 so với 4,09; Bảng 5, toàn văn).
  - **Inverted residual block 1D trong vocoder:** FBWave, 2020 (toàn văn).
  - Inverted bottleneck và depthwise trong vocoder: Vocos, WaveNeXt.
- → **Không** dùng "novel block", "first inverted-residual vocoder" hay "first depthwise-separable HiFi-GAN".
- Claim khác biệt hợp lệ là **về phạm vi**: khối MobileNetV2 thay ResBlock2 trong decoder của TTS end-to-end kiểu VITS; so sánh cách ghép song song và nối tiếp; khám phá t với lý do chi phí; đi kèm SnakeBeta và MRD.
- Đoạn Related Work tiếng Anh nằm ở `literature-review.md §4`.
- Trước khi nộp, nên đọc toàn văn DeepGAN và Tang et al.

### 7.2. Lý do t = 6 ([expansion-sweep.md §7](expansion-sweep.md))

- Theo docx của tác giả: xuất phát từ t = 6 (thiết lập của MobileNetV2, §4 paper); chi phí ∝ t × T; MRF nhân 3 nhánh; từ đó dạng (X,X,1), rồi (1,1,1) vì chỉ cấu hình này giữ được lợi thế tốc độ.
- Kiểm với nguồn gốc:
  - Số tham số trong docx khớp (quy ước đếm cả `weight_g`).
  - Bảng tốc độ khớp nguyên văn transcript, nhưng đo khi có train song song.
  - So sánh **chất lượng MRF epoch 480 với baseline trong docx bị rò rỉ train/test** (473/500 câu thuộc train MRF), nên không dùng.
  - Câu "accumulate_grad_batches" không đúng với checkpoint.

### 7.3. Tên gọi ([naming-recommendation.md](naming-recommendation.md))

Khuyến nghị **giữ "Parallel-IR / Sequential-IR"**, kèm định nghĩa t = 1 ở lần dùng đầu. Phương án thay thế nếu bị yêu cầu: "Parallel-MB / Sequential-MB". Không khuyến nghị tên dạng "DS".

### 7.4. Thay đổi trong kết luận cuối

- Mục **(3) "novelty chưa xác lập"** được thay bằng: *novelty ở mức block đã bị loại trừ bởi literature; claim chỉ còn ở mức phạm vi và thực nghiệm.* Việc đọc toàn văn DeepGAN và Tang et al. vẫn còn mở.
- Câu hỏi 1 (literature) và câu hỏi 3 (tên gọi) của lượt 1 đã được xử lý. Câu hỏi 2 (log profiling 47/84 ms và log RTF sạch của t = 6) **vẫn còn mở**.

---

## 8. Bản 04/10 (giữ để truy nguồn)

Mục 6 và phần kết luận của bản 04/10 trước khi có câu trả lời của tác giả được giữ nguyên dưới đây.

### (04/10) 6. Kết luận về cách viết

### Đánh giá câu "MobileNetV2-inspired one-dimensional inverted-residual blocks"

- **"one-dimensional":** đúng (mức A, B).
- **"MobileNetV2-inspired":**
  - Phù hợp ở mức **mẫu lớp**: block theo đúng mẫu của Bảng 1, có thể trích dẫn.
  - Nhưng "inspired" là một tuyên bố về **ý đồ thiết kế**. Transcript cho thấy liên hệ với MobileNetV2 được trợ lý xác định *sau* khi tác giả mô tả cấu trúc. Chưa có lời xác nhận của tác giả (mức D/E).
  - Cách viết an toàn hơn: *"follow the layer pattern of the MobileNetV2 bottleneck residual block"* hoặc *"adapted from"*.
- **"inverted-residual":** **cần thận trọng.**
  - Với t = 1 không có mở rộng kênh, trong khi paper định nghĩa inverted residual qua việc mở rộng rồi chiếu về, và cho rằng t > 1 là hữu ích nhất (§3.4).
  - Paper vẫn dùng t = 1 ở bottleneck đầu tiên, nên gọi block là "bottleneck residual block (t = 1)" là chính xác hơn.
  - Nếu giữ tên "IR", phải ghi rõ t = 1.

### Phân biệt các loại nhận định

| Loại | Nội dung |
|---|---|
| Kế thừa từ MobileNetV2 | Thứ tự pointwise–depthwise–pointwise tuyến tính; shortcut identity giữa hai đầu block; khái niệm expansion factor |
| Thiết kế của dự án | Conv1d; SnakeBeta; weight_norm; zero-init projection; t = 1; k = 3 (SEQ) hoặc 3/5/7 (MRF); 2 block nối tiếp (SEQ) hoặc 3 nhánh lấy trung bình kiểu HiFi-GAN (MRF); đặt block sau ConvTranspose trong decoder GAN; đi kèm MRD |
| Kết quả thực nghiệm đã có | Số tham số decoder (SEQ 1.107.968; MRF 1.154.560; baseline 1.662.976); RTF và điểm Harvard-720 PyTorch (xem journal-evidence-package). Đây là so sánh **cấp hệ thống**, có confounder |
| Chưa xác lập | Tính mới so với literature vocoder (chưa có literature review); lợi ích do băng thông bộ nhớ; chất lượng tương đương; vai trò nhân quả riêng của block |

### Đoạn Methods đề xuất (tiếng Anh, chỉ dùng thông tin đã xác minh)

> **Decoder residual blocks.** In the Parallel-IR and Sequential-IR decoders, the HiFi-GAN ResBlock2 groups that follow each transposed-convolution upsampling layer are replaced by one-dimensional blocks that follow the layer pattern of the MobileNetV2 bottleneck residual block (Sandler et al., 2018, Table 1): a 1×1 (pointwise) convolution, a depthwise convolution (one group per channel, stride 1, dilation 1, "same" padding), and a final 1×1 projection with no subsequent activation, wrapped by an identity shortcut. Unlike MobileNetV2, the blocks use Snake-Beta activations after the first pointwise and the depthwise convolutions, weight normalization instead of batch normalization, and zero initialization of the projection so that each block starts as an identity mapping. All reported models use an expansion factor of 1, so the inner width equals the block width (128, 64 and 32 channels after the three upsampling layers); the channel-expansion property of inverted residuals is therefore not exercised. Sequential-IR applies two such blocks with kernel size 3 in series at each stage, whereas Parallel-IR applies three blocks with kernel sizes 3, 5 and 7 in parallel and averages their outputs, following HiFi-GAN's multi-receptive-field fusion. The upsampling layers (strides 8, 8, 4; kernel sizes 16, 16, 8), the input and output convolutions and the tanh output are identical to the baseline decoder. Both variants also replace LeakyReLU with Snake-Beta throughout the decoder and are trained with an additional multi-resolution discriminator that is not used at inference; comparisons with the baseline therefore evaluate this combined design rather than the block topology alone.

---

### (04/10) Kết luận

**(1) Claim đủ bằng chứng để bổ sung**

- Block là Conv1d với thứ tự pointwise → SnakeBeta → depthwise → SnakeBeta → pointwise tuyến tính, cộng shortcut identity; dùng weight-norm, không BatchNorm; zero-init projection. Mức A, đúng cấu trúc với checkpoint (B).
- Mọi checkpoint cuối dùng t = 1 (lớp pointwise thứ nhất vẫn tồn tại); kênh 128/64/32. SEQ có 2 block k = 3 nối tiếp mỗi tầng; MRF có 3 nhánh k = 3/5/7 lấy trung bình. Phần upsample giống baseline và Piper. Mức B và A.
- Mẫu lớp tương ứng Bảng 1 của MobileNetV2 (pointwise–depthwise–linear pointwise, shortcut), có locator trong paper.
- MRD chỉ dùng khi train; SnakeBeta thay LeakyReLU trên toàn decoder IR.

**(2) Claim cần giới hạn**

- "MobileNetV2-inspired": nên viết "follows the layer pattern of / adapted from"; ý đồ cảm hứng cần tác giả xác nhận.
- "Inverted-residual": phải ghi t = 1, tức không mở rộng kênh.
- "Sequential-IR khác Parallel-IR ở cách xếp": thực tế còn khác số block, bộ kernel, việc lấy trung bình, split và recipe.
- Comment "true MobileNetV2 defaults (… blocks_per_stage=2)" trong code: chỉ đúng phần expansion 6 và kernel 3.

**(3) Claim chưa thể xác minh**

- Block "novel" hoặc "first" trong vocoder (chưa có literature review).
- Lợi ích về băng thông/bộ nhớ.
- Chất lượng tương đương.
- Hiệu ứng nhân quả riêng của block.
- Byte source chính xác đã chạy lúc train và lúc eval Harvard.
- Không có upstream nào cả, vượt ra ngoài phạm vi đã tìm.
- Tác giả thiết kế dựa trên MobileNetV2 từ trước.

**(4) Câu hỏi cho tác giả** (tối đa 3)

1. Trước ngày 09/09/2026, khi mô tả chuỗi Pointwise → Depthwise → Pointwise (Linear) + residual, bạn đã dựa vào MobileNetV2, hay vào một paper/repo cụ thể nào khác? Câu trả lời quyết định nên viết "inspired by" hay "follows the pattern of", và có cần trích dẫn thêm nguồn nào.
2. Vì mọi model báo cáo đều dùng t = 1, bạn muốn giữ tên "Inverted-Residual (IR)" kèm định nghĩa rõ ràng, hay đổi sang cách gọi như "depthwise-separable bottleneck residual"? Bạn có muốn đưa sweep t > 1 (`mbconv_resblock_report.md`) vào bài như phần khám phá thiết kế không?
3. Bạn đã khảo sát các vocoder hoặc TTS dùng depthwise-separable hay inverted-residual block chưa (ví dụ các biến thể HiFi-GAN nhẹ)? Nếu chưa, phần novelty phải chờ literature review trước khi viết.
