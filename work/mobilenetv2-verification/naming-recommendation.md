# Giữ hay đổi tên "Parallel-IR / Sequential-IR"?

**Khuyến nghị: GIỮ tên**, kèm định nghĩa bắt buộc ngay lần dùng đầu tiên. Chỉ đổi tên nếu mentor hoặc reviewer yêu cầu mô tả theo đặc tính t = 1.

## Lý do giữ

1. **Tên đúng với nguồn gốc và lịch sử thiết kế đã kiểm.**
   - Block theo mẫu bottleneck residual của MobileNetV2 (Bảng 1). Tác giả xác nhận MobileNetV2 là nguồn cảm hứng duy nhất của block.
   - Dự án thực sự **bắt đầu ở t = 6**, rồi giảm về t = 1 (shape checkpoint các run thăm dò và sweep có timestamp, xem [expansion-sweep.md](expansion-sweep.md)).
   - Bài sẽ trình bày khám phá t > 1, nên "IR" là tên của **họ block được khảo sát**, không chỉ của cấu hình cuối.
2. **Bản thân MobileNetV2 dùng t = 1** ở bottleneck đầu tiên (Bảng 2, tr.5) mà vẫn gọi là bottleneck. Một block t = 1 vẫn nằm trong họ block mà paper định nghĩa ở Bảng 1, với tham số t.
3. **Thuật ngữ "inverted residual block" đã được dùng trong vocoder** (FBWave: "1D inverted residual blocks (IRBs)"). Tên không lạ với cộng đồng và dễ đặt cạnh tài liệu liên quan.
4. **Đổi tên lúc này tốn kém và dễ gây lệch.** Tên hiện có trong code (`resblock: "mrf"/"mb"`), cấu hình, checkpoint, các báo cáo Q01–Q05, gói journal-evidence và luận văn. Đổi tên tạo nguy cơ không nhất quán giữa bài và artifact công bố.
5. **Tránh tự đặt bài vào thế bị so trực tiếp sai trọng tâm.** Tên kiểu "DS-" (depthwise-separable) đặt bài cạnh DeepGAN, Tang et al. và baseline DSC của MISRNet (vốn cho MOS thấp hơn). Trong khi đó block của dự án có thêm lớp pointwise trước depthwise, projection tuyến tính, shortcut và zero-init, tức là theo MobileNetV2 chứ không phải DSC thuần.

## Điều kiện bắt buộc khi giữ tên

Viết định nghĩa ở lần dùng đầu (Methods), ví dụ:

> "We refer to these blocks as inverted-residual (IR) blocks after MobileNetV2; all reported models use expansion factor t = 1, i.e. the inner width equals the block width, so the channel expansion that gives inverted residuals their name is not exercised in the final configurations."

Đồng thời:

- Không gán lợi ích nào cho tính chất "inverted" (mở rộng kênh).
- Bảng kết quả ghi rõ "t = 1".
- Khi nhắc t = 6 hoặc (4,4,1), chỉ nói ở phần Design exploration.

## Khi nào nên đổi

| Tình huống | Tên thay thế gợi ý | Ưu / nhược |
|---|---|---|
| Mentor hoặc reviewer yêu cầu tên mô tả đúng cấu hình cuối | **Parallel-MB / Sequential-MB** (MobileNet-style bottleneck) | Vẫn giữ liên hệ MobileNetV2, đúng cả khi t = 1 (paper gọi là "bottleneck"); gần với tên trong code (`mb`). Nhược: phải đổi đồng loạt mọi tài liệu |
| Không đưa khám phá t > 1 vào bài | Parallel-MB / Sequential-MB | Như trên |
| Muốn nhấn mạnh tính gọn nhẹ | Parallel-DSR / Sequential-DSR (depthwise-separable residual) | **Không khuyến nghị**: dễ bị coi là trùng DeepGAN/Tang et al., và không phản ánh lớp pointwise thứ nhất |

## Quyết định

Đây là quyết định của tác giả. Khuyến nghị trên dựa trên bằng chứng hiện có trong gói này.
