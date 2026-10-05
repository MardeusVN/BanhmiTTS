# Gói bổ sung bằng chứng cho journal HiFi-MobiNet (05/10/2026)

Gói này **chỉ bổ sung phần còn thiếu** so với `journal-evidence-package` và `mobilenetv2-verification`.

Phạm vi đợt này: chỉ đọc. Không train, synthesize, export, quantize hay benchmark. Không tính lại thống kê Harvard. Không load checkpoint bằng chế độ unpickle không an toàn; checkpoint chỉ được băm byte và tìm chuỗi tên key trong byte pickle. Các gói cũ giữ nguyên.

## Kết luận chính

1. **Danh tính source lúc eval Harvard được củng cố**, nhưng vẫn không có hash lúc chạy:
   - Lần ghi cuối vào source WSL được ghi nhận lúc 18:39:28Z.
   - Không có lần ghi nào trong khoảng Harvard chạy (18:53–21:15Z) cho tới 22:10Z.
   - Snapshot Q01 lúc 22:07Z có 61/62 file trùng byte với bản hiện tại. File khác duy nhất là `export_onnx.py`, không dùng cho Harvard.
2. **Runtime metadata lúc chạy:**
   - Có: đường dẫn hai môi trường Python 3.10 (`env`, `piper_env`); đường dẫn trọng số UTMOSv2 ghi trong log; fingerprint số dòng trong cảnh báo, phù hợp với torch 2.13/2.14, Whisper và UTMOSv2 đang cài.
   - **Không có:** CPU, OS, số thread, phiên bản package, hash scorer lúc chạy.
3. **Confounder mới, ghi lúc chạy:**
   - SEQ có **22 bước generator bị bỏ** do gradient không hữu hạn (17 + 5).
   - Baseline có **140 cảnh báo SDP sinh duration NaN**: 70 trước mỗi lần resume, 0 sau khi resume từ epoch 870.
   - MRD của MRF/SEQ dùng **Hann window** (buffer có trong checkpoint), trong khi commit đầu của repo dùng cửa sổ mặc định (chữ nhật). Thời điểm đổi không được ghi lại.
4. **Số đếm tham số/FLOPs:** đã tìm được script và output gốc của các số 1.107.968 / 1.154.560 / 1.662.976 và 0,9846 / 1,2306 / 3,9016 GFLOPs, kèm quy ước đầy đủ. Tách trainable/non-trainable: unsupported.
5. **Lineage:** không có commit Piper nào được ghi làm gốc của BanhmiTTS (missing). Split của Piper: unrecoverable.
6. **Triển khai:** không có artifact mới sau 04/10; vẫn là future work.
7. **Lưu ý phương pháp:** các đợt 04–05/10 đã đọc checkpoint (kể cả Piper) bằng `torch.load(weights_only=False)`. Các trường epoch/step/hparams trong gói cũ đến từ cách đọc đó. Đợt này không lặp lại.

## Tệp

| Tệp | Nội dung |
|---|---|
| [gap-crosswalk.md](gap-crosswalk.md) | Từng yêu cầu: đã có / mới / thiếu / không khôi phục / chỉ có lời tác giả |
| [run-artifact-binding.md](run-artifact-binding.md) | Chuỗi run → checkpoint → eval → JSON và các điểm đứt |
| [runtime-metadata.md](runtime-metadata.md) | Metadata lúc chạy Harvard, tách riêng môi trường hiện tại |
| [training-confounders.md](training-confounders.md) | Bảng confounder và MRD với mức bằng chứng |
| [counts-and-data-provenance.md](counts-and-data-provenance.md) | Số đếm và quy ước; nguồn gốc dữ liệu và lineage |
| [missing-information.md](missing-information.md) | 12 mục còn thiếu |
| [evidence-index.json](evidence-index.json) | Mọi file của gói (đường dẫn, loại nguồn, SHA-256, nguồn gốc, giới hạn) và file của gói cũ được kiểm lại |
| `source-files/` | Log train (7), hparams (9), script launch/resume, metadata cài scorer hiện tại, 3 script đếm và output gốc, trích transcript ngày 03/10 |
| `derived/` | Kết quả khử trùng log, fingerprint runtime, hash byte artifact lớn, so sánh source với Q01, key MRD tìm tĩnh |
| `scripts/collect_supplement.py`, `scripts/build_index.py` | Script thu thập và dựng index (chỉ đọc) |

**Không đưa vào gói** (chỉ có hash và đường dẫn trong `derived/large_artifact_hashes_now.json`): 4 checkpoint, `small.pt`, trọng số UTMOSv2. Lý do: dung lượng lớn và là trọng số model.
