# Thông tin còn thiếu sau đợt bổ sung 05/10/2026

| # | Thiếu | Ảnh hưởng | Phân loại | Cách đóng (nếu có) |
|---:|---|---|---|---|
| 1 | Commit / source hash ghi lúc train và lúc eval Harvard | Danh tính byte của source đã chạy | Unrecoverable | Với run mới: ghi commit hoặc hash source vào hồ sơ run |
| 2 | Số thread của lần chạy Harvard | Điều kiện runtime của RTF | Missing | **Cập nhật 05/10:** CPU, kernel, Python, torch, Whisper, UTMOSv2 version, NumPy đã được khoanh vùng (Q01 22:08Z, cùng lần boot, không có lệnh cài ở giữa; `followup-2026-10-05.md §3`). Chỉ còn thiếu số thread; với run mới, ghi `torch.get_num_threads()` cùng kết quả |
| 3 | Hash trọng số Whisper/UTMOSv2 lúc chạy; revision git của UTMOSv2 lúc chạy | Danh tính scorer | Missing | Có đường dẫn UTMOSv2 ghi lúc chạy, version 1.3.1.dev0 (Q01) và hash/revision hiện tại |
| 4 | Lịch sử chọn checkpoint qua từng epoch | Chứng minh "best" theo `val_loss_mel` suốt quá trình | Unrecoverable | Callback không bật verbose; TensorBoard có scalar `val_loss_mel` (gói Q03), có thể dùng để tái dựng đường cong |
| 5 | Manifest train/val/test lưu lúc train | Membership chính xác theo phiên | Unrecoverable | Đã có đối chiếu TensorBoard và tái dựng (gói cũ) |
| 6 | Người đổi cửa sổ STFT của MRD (chữ nhật → Hann) | Lịch sử code MRD | Missing (chỉ còn người sửa) | **Cập nhật 05/10:** thời điểm đã khoanh vùng 22/07–28/07, trước khi train MRF/SEQ (`followup-2026-10-05.md §2`). Người sửa không được ghi; không ảnh hưởng tới kết luận về các model trong bài |
| 7 | Bộ STFT của MRD ghi lúc chạy | Cấu hình MRD | Missing | Hparams không lưu; dựa vào code (giống nhau ở commit đầu và hiện tại) |
| 8 | Tách tham số trainable / non-trainable | Bảng tham số | Unsupported | Nếu cần: đếm lại có ranh giới rõ (ngoài phạm vi đợt này) |
| 9 | Lineage BanhmiTTS ← Piper | Phần "based on Piper" trong bài | **Author account** (05/10): không fork; viết lại theo ý tưởng Piper và kết hợp một phần VITS2 | Một số file tự ghi "Ported from upstream Piper/VITS" / "Mirrors piper_train's say.py". Nên viết "re-implementation … some modules adapted from MIT-licensed Piper/VITS code" (`followup-2026-10-05.md §1`) |
| 10 | Split / lịch sử train của Piper | Phân tích rò rỉ với Piper | Unrecoverable | Chỉ tác giả Piper có |
| 11 | Evaluator đã sửa, kết quả ONNX/INT8 cuối, log N150/Pi 5, nghe thử | Phần triển khai | Missing (future work) | Không chạy lại trong đợt này |
| 12 | Checkpoint dùng để resume (epoch 89/870, các `last.ckpt` cũ) | Danh tính trạng thái resume | Unrecoverable | Đã tìm ở Q03 |
