# MobileNetV2 ↔ Sequential-IR / Parallel-IR: gói xác minh (bản 3, 05/10/2026)

**Các bản:**

- **Bản 1** (04/10): nguồn gốc block, cài đặt, đối chiếu MobileNetV2.
- **Bản 2** (05/10, lượt 1): câu trả lời của tác giả; nguồn SnakeBeta/MRD (BigVGAN, UnivNet); sweep t > 1.
- **Bản 3** (05/10, lượt 2): literature review kèm BibTeX đã xác minh; lý do chọn t = 6 theo docx của tác giả, có đối chiếu; khuyến nghị tên gọi.

Mọi lượt chỉ đọc code, checkpoint (tên key và shape), artifact và nguồn công bố. Không sửa code, train, export, quantize, benchmark hay synthesis.

## Kết luận

1. **Nguồn gốc block:** `ResBlockInverted` (`banhmi_train/vits/utils/resblocks.py:107–172`) được viết mới trong dự án ngày 09/09/2026, có AI hỗ trợ. Tác giả xác nhận block lấy cảm hứng **chỉ từ MobileNetV2**. Không có upstream code.
2. **Cài đặt:** pointwise → SnakeBeta → depthwise → SnakeBeta → pointwise tuyến tính, cộng shortcut identity; weight-norm, zero-init. Mọi model báo cáo dùng **t = 1**.
3. **Khám phá t > 1** ([expansion-sweep.md](expansion-sweep.md)):
   - Bắt đầu ở t = 6, theo thiết lập chuẩn của MobileNetV2 (§4 paper).
   - Lập luận chi phí ∝ t × T, cộng thêm hệ số 3 nhánh với MRF, dẫn tới dạng (X,X,1), rồi (1,1,1).
   - Các run thăm dò thực sự dùng (6,6,6) và (4,4,1) (đọc từ shape checkpoint). Sweep có timestamp.
   - Số liệu tốc độ chỉ dùng định tính, vì đo khi có train song song.
   - **So sánh chất lượng MRF epoch 480 với baseline trong docx bị rò rỉ train/test** (473/500 câu), nên không dùng.
4. **SnakeBeta và MRD** ([snakebeta-mrd-attribution.md](snakebeta-mrd-attribution.md)):
   - SnakeBeta có trong code chính thức BigVGAN, không có trong paper; dự án dùng không có anti-aliasing.
   - MRD gốc là của UnivNet; BigVGAN dùng nó để thay MSD, còn dự án thêm MRD cạnh MPD và discriminator scale.
5. **Literature** ([literature-review.md](literature-review.md), [references.bib](references.bib)):
   - Depthwise-separable trong HiFi-GAN đã có: Tang 2022, DeepGAN 2024. MISRNet 2022 dùng DSC làm baseline và cho MOS thấp hơn.
   - Inverted residual block 1D trong vocoder đã có: FBWave 2020.
   - → Không được claim "novel/first". Claim khác biệt chỉ ở **mức phạm vi**: khối MobileNetV2 trong decoder của TTS kiểu VITS; so sánh song song và nối tiếp; khám phá t; SnakeBeta và MRD.
6. **Tên gọi** ([naming-recommendation.md](naming-recommendation.md)): khuyến nghị **giữ "Parallel-IR / Sequential-IR"**, kèm định nghĩa t = 1. Phương án thay thế nếu bị yêu cầu: "-MB".
7. **Văn bản đề xuất (tiếng Anh):**
   - Methods: báo cáo §6.
   - Design exploration: expansion-sweep §5 và §7.3.
   - Related Work: literature-review §4.

## Giới hạn

- Code được trích là bản hiện tại (A). Bản `resblocks.py` lịch sử có văn bản trùng bản hiện tại (C); không có hash byte lúc runtime.
- Kết quả sweep chủ yếu là output được transcript ghi lại (H).
- Literature review không phải systematic review. DeepGAN, Tang et al. và WaveNeXt chỉ đọc abstract.
- Chưa xác lập: lợi ích do băng thông bộ nhớ, chất lượng tương đương, hiệu ứng nhân quả riêng của block, t, SnakeBeta hay MRD.

## Tệp

| Tệp | Nội dung |
|---|---|
| [mobilenetv2-verification.md](mobilenetv2-verification.md) | Báo cáo đầy đủ: mục 1–6 và kết luận (bản 2); mục 7: cập nhật lượt 2; mục 8: bản 04/10 giữ để truy nguồn |
| [architecture-comparison.md](architecture-comparison.md) | Bảng thao tác của block, tích hợp decoder, đối chiếu MobileNetV2, nguồn SnakeBeta/MRD |
| [expansion-sweep.md](expansion-sweep.md) | Dòng thời gian, phương pháp, bảng sweep, run t > 1, Design exploration; **§7 lý do t = 6 theo docx kèm đối chiếu** |
| [literature-review.md](literature-review.md) | **Mới:** chiến lược tìm kiếm, bảng 15 công trình có mức xác minh, định vị, đoạn Related Work |
| [references.bib](references.bib) | **Mới:** 20 mục BibTeX (15 công trình của review cộng HiFi-GAN, VITS, BigVGAN, UnivNet, Snake), chỉ các trường đã xác minh |
| [naming-recommendation.md](naming-recommendation.md) | **Mới:** giữ hay đổi tên |
| [snakebeta-mrd-attribution.md](snakebeta-mrd-attribution.md) | Đối chiếu BigVGAN, UnivNet và code chính thức |
| [author-responses.md](author-responses.md) | Câu trả lời và tài liệu của tác giả (mức D) |
| [code-excerpts.md](code-excerpts.md) | Code kèm số dòng và SHA-256 |
| [evidence-index.json](evidence-index.json) | 29 nguồn nội bộ, nguồn ngoài, hồ sơ literature |
| [missing-information.md](missing-information.md) | 18 mục: đã đóng, một phần, còn mở |
| `evidence/` | Key/shape checkpoint; trích transcript ngày 09/09; trích output sweep; shape run t > 1; `raw_t_gt1/`; `literature/`; `author_docs/` (docx và text); benchmark MRF (X,X,1) |
| `scripts/` | Các script đọc state_dict và dựng excerpt/index |
