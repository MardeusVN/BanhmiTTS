# Thông tin còn thiếu sau đợt bổ sung 05/10/2026

| # | Thiếu | Ảnh hưởng | Phân loại | Cách đóng (nếu có) |
|---:|---|---|---|---|
| 1 | Commit / source hash ghi lúc train và lúc eval Harvard | Danh tính byte của source đã chạy | Unrecoverable | Với run mới: ghi commit hoặc hash source vào hồ sơ run |
| 2 | CPU, OS, thread, phiên bản package của lần chạy Harvard | Điều kiện runtime của RTF | Missing | Chỉ có fingerprint phù hợp; với run mới, ghi metadata môi trường cùng kết quả |
| 3 | Hash trọng số Whisper/UTMOSv2 lúc chạy; revision UTMOSv2 lúc chạy | Danh tính scorer | Missing | Chỉ có đường dẫn UTMOSv2 ghi lúc chạy và hash hiện tại |
| 4 | Lịch sử chọn checkpoint qua từng epoch | Chứng minh "best" theo `val_loss_mel` suốt quá trình | Unrecoverable | Callback không bật verbose; TensorBoard có scalar `val_loss_mel` (gói Q03), có thể dùng để tái dựng đường cong |
| 5 | Manifest train/val/test lưu lúc train | Membership chính xác theo phiên | Unrecoverable | Đã có đối chiếu TensorBoard và tái dựng (gói cũ) |
| 6 | Thời điểm và người đổi cửa sổ STFT của MRD (chữ nhật → Hann) | Lịch sử code MRD | Missing | Checkpoint MRF/SEQ xác nhận Hann; chỉ cần nếu muốn kể lịch sử thay đổi. Tác giả hoặc đồng tác giả (commit `66274eb`) có thể biết |
| 7 | Bộ STFT của MRD ghi lúc chạy | Cấu hình MRD | Missing | Hparams không lưu; dựa vào code (giống nhau ở commit đầu và hiện tại) |
| 8 | Tách tham số trainable / non-trainable | Bảng tham số | Unsupported | Nếu cần: đếm lại có ranh giới rõ (ngoài phạm vi đợt này) |
| 9 | Lineage BanhmiTTS ← Piper (commit hay phiên bản upstream) | Phần "based on Piper" trong bài | Missing | Tác giả hoặc đồng tác giả cho biết Piper commit/tag đã fork, hoặc ghi là "derived from the open-source Piper training code" kèm giới hạn |
| 10 | Split / lịch sử train của Piper | Phân tích rò rỉ với Piper | Unrecoverable | Chỉ tác giả Piper có |
| 11 | Evaluator đã sửa, kết quả ONNX/INT8 cuối, log N150/Pi 5, nghe thử | Phần triển khai | Missing (future work) | Không chạy lại trong đợt này |
| 12 | Checkpoint dùng để resume (epoch 89/870, các `last.ckpt` cũ) | Danh tính trạng thái resume | Unrecoverable | Đã tìm ở Q03 |
