# Q01 — Đã lưu cố định bằng chứng và artifact

Hoàn tất **04/10/2026 (UTC+7)**. Phạm vi: bảo toàn file và lập hồ sơ truy nguồn cho các kết quả đang dùng để chuẩn bị paper. Không đồng nghĩa đã xác nhận tính hợp lệ của mọi thực nghiệm hoặc đóng Q03–Q09.

## 1. Nơi lưu và cách mở

Gói đầy đủ nằm trong **WSL Ubuntu-24.04**:

```text
/home/capstone/paper_evidence/q01_2026-10-03T220747Z
```

Mở từ thanh địa chỉ Windows Explorer:

```text
\\wsl.localhost\Ubuntu-24.04\home\capstone\paper_evidence\q01_2026-10-03T220747Z
```

Tên thư mục dùng timestamp **UTC**; `03/10 22:07 UTC` tương ứng `04/10 05:07 UTC+7`. Gói được tạo mới, không di chuyển, xóa hoặc chỉnh sửa file nguồn. Các file trong `raw/` giữ cấu trúc đường dẫn nguồn: ví dụ `/tmp/harvard_seq_results.json` được lưu thành `raw/tmp/harvard_seq_results.json`.

Đây là bản sao cố định trên cùng ổ đĩa WSL, tránh phụ thuộc vào việc dọn `/tmp`; chưa phải bản sao dự phòng trên một thiết bị độc lập.

## 2. Khối lượng và kết quả kiểm tra

| Nội dung | Kết quả |
|---|---|
| File nguồn đã sao chép | **9.360 file** |
| Dung lượng file nguồn đã sao chép | **6.846.969.300 byte**, khoảng **6,85 GB / 6,38 GiB** |
| Checkpoint chính | **4**: baseline 1489, MRF 1386, SEQ 1442 và Piper `lj-med_1000.ckpt` |
| ONNX đã giữ lại | **35 file**, gồm các bản dùng đánh giá, sweep và decoder-only lịch sử; không coi cả 35 là model cuối hợp lệ |
| Bảng kết quả JSON đã lập chỉ mục | **27**, gồm kết quả chính và lịch sử bổ sung |
| Bộ đánh giá chính có WAV, script và log được lưu | **16 bộ / 8.880 câu** |
| WAV tổng cộng | **8.931 file**: 8.880 WAV của các bộ chính và 51 WAV mẫu/lịch sử bổ sung |
| Kiểm SHA-256 khi sao chép | **9.360/9.360 khớp**, không có lỗi sao chép hoặc file thay đổi trong lúc đọc |
| Kiểm độc lập toàn gói bằng `sha256sum` | **9.371 mục khớp**: file nguồn và 11 file chỉ mục/biên nhận tạo thêm; không tính chính `SHA256SUMS` |
| Kiểm header/thời lượng WAV chính | **8.880/8.880 đạt**: mono, 22.050 Hz, thời lượng khớp JSON trong sai số không quá một sample |
| Đọc metadata checkpoint từ bản lưu | **4/4 thành công**, dùng `weights_only=True`, `mmap=True`, không dựng model |
| Bản chỉ mục trong workspace so với gói WSL | **8/8 file khớp hash** |

Biên nhận kiểm tra độc lập: [FINAL_VERIFICATION.json](FINAL_VERIFICATION.json). Kiểm thời lượng/hash chỉ xác nhận các file đang lưu phù hợp về cấu trúc; không chứng minh âm thanh đã bất biến kể từ lần chấm điểm gốc.

## 3. Các file cần mở để tra cứu

Các file dưới đây có bản sao trong thư mục tài liệu hiện tại; checkpoint, ONNX, WAV và raw log/script nằm trong gói WSL đầy đủ.

| File | Dùng để làm gì |
|---|---|
| [ARCHIVE_LOCATION.json](ARCHIVE_LOCATION.json) | Vị trí gói, trạng thái, thời điểm và hash của `SHA256SUMS`. |
| [ARCHIVE_SUMMARY.json](ARCHIVE_SUMMARY.json) | Tổng số file/dung lượng, phạm vi và các loại thao tác không chạy. |
| [FILE_MANIFEST.json](FILE_MANIFEST.json) | Đường dẫn nguồn → đường dẫn bản lưu, kích thước, mtime UTC và SHA-256 từng file. |
| [RESULT_SUMMARY.csv](RESULT_SUMMARY.csv) | Trung bình RTF/UTMOSv2/WER tính từ từng JSON có sẵn, số câu và checkpoint được script nhắc đến. |
| [RESULT_CATALOG.json](RESULT_CATALOG.json) | Nguồn từng bảng: raw JSON, script/log, manifest khớp thứ tự văn bản, ONNX/hash, checkpoint và điểm chưa rõ. |
| [CHECKPOINT_METADATA.json](CHECKPOINT_METADATA.json) | Epoch, global step, hparams, Lightning version lấy trực tiếp từ bốn checkpoint đã sao chép. |
| [ENVIRONMENT_AT_ARCHIVE.json](ENVIRONMENT_AT_ARCHIVE.json) | Phần cứng, package versions, Git HEAD/trạng thái và thread environment **tại lúc lưu**. |
| [PROVENANCE_GAPS.json](PROVENANCE_GAPS.json) | Những giới hạn truy nguồn đã biết, được chuyển tiếp sang các mục kiểm tra sau. |
| [SHA256SUMS](SHA256SUMS) | Danh sách checksum của gói WSL. |

Hash SHA-256 của chính `SHA256SUMS`:

```text
81eea429f09a980b7476d3169032b83de26892c4aaf528fa85221ffec0d4711a
```

## 4. Mười sáu bộ đánh giá chính đã được giữ đầy đủ

Tên JSON dưới đây nằm trong `raw/tmp/` của gói. Các WAV tương ứng nằm trong `raw/home/capstone/quantized_models/`. Hash đầy đủ, script/log và các giới hạn nằm trong `RESULT_CATALOG.json`.

| Bộ | File kết quả JSON | Số câu | Nguồn model theo bằng chứng hiện có |
|---|---|---:|---|
| Harvard — baseline | `harvard_baseline_results.json` | 720 | Runner/log chỉ định checkpoint 1489; checkpoint đã sao chép. |
| Harvard — MRF | `harvard_mrf_results.json` | 720 | Runner/log chỉ định checkpoint 1386; checkpoint đã sao chép. |
| Harvard — SEQ | `harvard_seq_results.json` | 720 | Runner/log chỉ định checkpoint 1442; checkpoint đã sao chép. |
| Harvard — Piper | `harvard_piper_results.json` | 720 | Script dùng `lj-med_1000.ckpt`; checkpoint đã sao chép. |
| LJSpeech — baseline PyTorch seeded | `eval_baseline_fp32_seeded_500_results.json` | 500 | Script chỉ định checkpoint 1489. |
| LJSpeech — MRF PyTorch seeded cũ | `eval_mrf_fp32_seeded_500_results.json` | 500 | Script chỉ định **836**, không phải 1386; file checkpoint 836 không còn ở đường dẫn script chỉ định. |
| LJSpeech — MRF PyTorch final1500 | `eval_mrf_final1500_500_results.json` | 500 | Script chỉ định checkpoint **1386**; tách riêng khỏi bộ seeded cũ. |
| LJSpeech — SEQ PyTorch | `eval_seq111_fp32_seeded_500_results.json` | 500 | Script chỉ định checkpoint 1442. |
| LJSpeech — Piper PyTorch | `eval_piper_original_500_full_results.json` | 500 | Script tổng hợp/chấm điểm và checkpoint Piper đã lưu. |
| LJSpeech — baseline ONNX FP32 | `eval_baseline_fp32_onnx_500_results.json` | 500 | Log ghi `ptq_sweep/baseline_fp32.onnx`; đã lưu file và hash. |
| LJSpeech — baseline ONNX PTQ | `eval_baseline_ptq_onnx_500_results.json` | 500 | Log ghi `ptq_sweep/baseline_flow_enc_p_dp.onnx`; đã lưu file và hash. |
| LJSpeech — MRF ONNX FP32 | `eval_mrf_fp32_onnx_500_results.json` | 500 | Log ghi `ptq_sweep/mrf_fp32.onnx`; không gán về checkpoint 1386. |
| LJSpeech — MRF ONNX PTQ lần đầu | `eval_mrf_ptq_onnx_500_results.json` | 500 | Log ghi `ptq_sweep/mrf_flow_enc_p_dp.onnx`; giữ riêng lần đầu. |
| LJSpeech — MRF ONNX PTQ rerun | `eval_mrf_ptq_onnx_500_rerun_results.json` | 500 | Cùng đường dẫn model trong log; giữ riêng kết quả và WAV rerun. |
| LJSpeech — SEQ ONNX FP32 | `eval_seq_final_fp32_onnx_results.json` | 500 | Log ghi `/tmp/seq_final_onnx/seq_final_fp32.onnx`; nhãn 1442 chưa chứng minh nguồn export. |
| LJSpeech — SEQ ONNX PTQ | `eval_seq_final_int8_onnx_results.json` | 500 | Log ghi `/tmp/seq_final_onnx/seq_final_int8.onnx`; còn thiếu lệnh quantize/calibration gốc. |

Các đường dẫn ONNX gốc trong `/tmp` không còn là bản duy nhất: đã có bản sao độc lập dưới `raw/tmp/seq_final_onnx/` của gói.

## 5. Hash bốn checkpoint chính

| Model | Checkpoint | SHA-256 |
|---|---|---|
| Baseline | `best-epoch=1489-val_loss_mel=19.7882.ckpt` | `921b0f6d7bfc82e40a056bcf095ae11efeec576c3f21280eb9cd15712b0ad7b2` |
| MRF | `best-epoch=1386-val_loss_mel=18.7681.ckpt` | `7ab302dcd80af326b567423751847855c958d1ab9d2a269ba3f7ca46e8fad466` |
| SEQ | `best-epoch=1442-val_loss_mel=19.0136.ckpt` | `c4670261a9c775da54691ccccd6d6f20e10aed4aec99638eaa3125877917f385` |
| Piper | `lj-med_1000.ckpt` — metadata epoch 999 | `dcf2449bdbdaad09256a08dfac211c59f6b36ce8d3f244fd844a9eb1d7384c7c` |

## 6. Những thông tin vẫn thiếu hoặc cần xử lý tiếp

| Việc còn thiếu | Đã làm trong Q01 | Mục tiếp tục |
|---|---|---|
| Checkpoint thực sự tạo MRF ONNX cũ | Lưu đúng ONNX đang tồn tại và hash, không đổi nhãn thành epoch 1386. | Q05 |
| Lệnh export/quantize SEQ, calibration manifest gốc | Lưu ONNX, log đánh giá, script liên quan và ghi rõ chưa thu hồi được lệnh/manifest đó. | Q05/Q06 |
| Checkpoint 836 của MRF seeded cũ | Lưu script, log, JSON và WAV; đánh dấu checkpoint không còn ở đường dẫn được nhắc đến. Có bản checkpoint 1386 riêng. | Q03/Q09 |
| Một số số trung bình trong báo cáo Q2 cũ không khớp file PyTorch mang tên tương ứng | Giữ nguyên báo cáo nguồn và tính lại trung bình theo từng JSON trong `RESULT_SUMMARY.csv`. Ví dụ baseline seeded có UTMOSv2 khoảng 3,1251, MRF seeded khoảng 3,5292; các giá trị ONNX lần lượt khoảng 3,1325 và 3,5365. Không tự gộp các lần chạy. | Q09 |
| Commit/package/thread settings đúng thời điểm thực nghiệm | Lưu source hiện tại và môi trường hiện tại, không gọi đó là snapshot lịch sử. Thư mục BanhmiTTS trong WSL không có Git; không tự gán commit của repo Windows cho run Linux. | Q03/Q04/Q07 |
| Split train/validation/test tại từng lần train/resume | Lưu manifest hiện có, config, hparams và log; không coi hash hiện tại là hash lúc huấn luyện. | Q03/Q04 |
| Calibration/selection từng giao test hoặc dùng evaluator có vấn đề | Giữ bằng chứng lịch sử; không sửa model hoặc chạy lại PTQ trong Q01. | Q06 |
| Danh tính/hash scorer weights tại lúc chấm điểm | Có script và package versions hiện tại; chưa chứng minh weights bất biến so với lần chấm gốc. | Q08 |

Không sao chép toàn bộ audio/cache huấn luyện hoặc các file TensorBoard event dung lượng lớn; đường dẫn và kích thước event đã được ghi trong `PLAN.json` của gói. Các file kết quả khám phá cũ ngoài 16 bộ chính được giữ bổ sung, nhưng không bảo đảm còn toàn bộ checkpoint/WAV/lệnh gốc của chúng.

## 7. Tái kiểm tra gói

Chạy trong WSL, chỉ đọc file:

```bash
cd /home/capstone/paper_evidence/q01_2026-10-03T220747Z
sha256sum --check --quiet SHA256SUMS
```

Không có output và exit code `0` nghĩa là các mục trong checksum đều khớp. Script [verify_q01.py](verify_q01.py) kiểm thêm coverage, header và thời lượng WAV, rồi ghi biên nhận vào workspace. Script [archive_q01.py](archive_q01.py) ghi lại quy trình lập gói; chạy lại `--archive` sẽ tạo **gói mới**, không ghi đè gói này.

**Trạng thái Q01: hoàn tất trong phạm vi lưu giữ bằng chứng đã xác định và khai báo các phần truy nguồn còn thiếu.** Không có training, inference, export, quantization, benchmark hoặc chấm lại âm thanh trong lượt này.
