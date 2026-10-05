# Câu trả lời và tài liệu của tác giả (mức D: lời kể của tác giả)

| Ngày | Câu hỏi | Trả lời hoặc tài liệu của tác giả | Ảnh hưởng tới gói |
|---|---|---|---|
| 2026-10-05 (lượt 1) | Trước 09/09 có dựa vào MobileNetV2 hay nguồn khác không? | "chỉ dựa vào MobileNetV2, SnakeBeta activation và MRD cho discriminator lấy ý tưởng từ BigVGan." | "MobileNetV2-inspired" có xác nhận ý đồ; SnakeBeta và MRD được kiểm nguồn ([snakebeta-mrd-attribution.md](snakebeta-mrd-attribution.md)) |
| 2026-10-05 (lượt 1) | Đưa sweep t > 1 vào bài? | "Các t>1 đưa vào kèm giải thích chi tiết" | [expansion-sweep.md](expansion-sweep.md) |
| 2026-10-05 (lượt 2) | Literature review đã làm chưa? | "Hiện tại chưa … soạn thêm cho tôi phần này" | Đã soạn [literature-review.md](literature-review.md) + [references.bib](references.bib): 20 mục BibTeX đã xác minh (15 công trình trong bảng review). Kết luận: depthwise-separable trong HiFi-GAN và inverted residual 1D trong vocoder **đã có**, nên novelty phải giới hạn theo phạm vi |
| 2026-10-05 (lượt 2) | Lý do chọn t = 6 | Cung cấp tài liệu `MRF_1_1_1_vs_HiFiGAN_baseline (2).docx` (SHA-256 `99bb95ae…a568`) | Đã tóm tắt và đối chiếu ở [expansion-sweep.md §7](expansion-sweep.md). Phát hiện: so sánh chất lượng MRF epoch 480 với baseline trong docx bị rò rỉ train/test (473/500); bảng tốc độ đo trong lúc có train song song; câu "accumulate_grad_batches" không đúng với checkpoint |
| 2026-10-05 (lượt 2) | Giữ hay đổi tên IR? | Hỏi ý kiến | Khuyến nghị **giữ kèm định nghĩa t = 1** ([naming-recommendation.md](naming-recommendation.md)); quyết định cuối thuộc về tác giả |

Lưu ý phạm vi: lời và tài liệu của tác giả là bằng chứng về **ý đồ và lập luận thiết kế**. Các con số trong đó chỉ được dùng khi đã đối chiếu được với file gốc.
