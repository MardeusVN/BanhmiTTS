# Gap crosswalk

**Trạng thái:**

- **Already supplied**: đã có trong gói cũ; ghi đường dẫn và locator.
- **Newly supplied**: thêm trong gói này.
- **Missing**: không tìm thấy.
- **Unrecoverable**: có căn cứ cho thấy không thể khôi phục.
- **Author account only**: chỉ có lời tác giả.

**Viết tắt:** `JEP/` = gói `journal-evidence-package` (thư mục `BanhmiTTS/journal-evidence-package/`, cũng nằm trong `HiFi-MobiNet_Journal-Evidence_2026-10-05.zip`); `MV/` = `BanhmiTTS/work/mobilenetv2-verification/`.

Các file của gói cũ được kiểm **lại sự tồn tại và hash ngày 05/10**: xem `evidence-index.json` → `prior_package_files`. Đường dẫn trong báo cáo cũ không tự chứng minh file còn tồn tại.

## 2. Source–config–checkpoint–evaluation binding

| Yêu cầu | Trạng thái | Locator |
|---|---|---|
| Run ID | Already supplied + Newly supplied | `JEP/evidence/C_data_split/prior_round_q03/TENSORBOARD_VAL_HEADS.json` (9 event file); **mới:** `run-artifact-binding.md §1` |
| Checkpoint, epoch/step | Already supplied | `JEP/evidence/A_inventory/checkpoint_metadata_now.json` → `*.stored_in_checkpoint.epoch/global_step` (đọc 04/10 bằng unsafe load) |
| Hash byte checkpoint hiện tại | Newly supplied (băm lại, không unpickle) | `derived/large_artifact_hashes_now.json` |
| Config lưu cùng run | **Newly supplied** | `source-files/hparams/` (9 file `hparams.yaml`) |
| Lệnh / log eval lúc chạy | Already supplied + Newly supplied | Harvard: `JEP/evidence/B_harvard/raw/harvard_run_all.log` (dòng "ckpt=…"), `run_all.sh`. **Mới:** bản ghi lệnh khởi chạy (`source-files/transcript_excerpts_2026-10-03.md` L33639). LJ-500: `JEP/evidence/C_data_split/lj500_results_historical/*.py,*.log` |
| Commit / source hash lúc chạy | **Unrecoverable** | WSL không có git; log không ghi hash (`run-artifact-binding.md §2`) |
| Source candidate | Already supplied + Newly supplied | Train: Q03 §11 (`JEP/evidence/C_data_split/prior_round_q03/`). Eval Harvard (**mới**): sync 18:39:28Z, không có lần ghi nào tới 22:10Z, snapshot Q01 61/62 file trùng (`derived/wsl_source_vs_q01_snapshot.json`) |
| Tiêu chí chọn checkpoint | Already supplied | Callback state (`checkpoint_metadata_now.json`) |
| Lịch sử chọn checkpoint | **Unrecoverable** (một phần) | Log không có dòng "reached/saving" (`derived/training_log_events.json` → `note`); chỉ còn top-3 `best-*` và callback state |
| Chuỗi run → ckpt → eval → JSON | Newly supplied (tổng hợp) | `run-artifact-binding.md §2` |

## 3. Runtime và scorer

| Yêu cầu | Trạng thái | Locator |
|---|---|---|
| CPU, OS lúc chạy | **Newly supplied (follow-up, cùng lần boot)** | Q01 `lscpu`/kernel lúc 22:08Z; WSL boot 29/09, trước lần chạy (`followup-2026-10-05.md §3`) |
| Số thread lúc chạy | **Missing** | Script, lệnh khởi chạy và log đều không ghi |
| Python lúc chạy | Newly supplied | 3.10.x từ log; 3.10.20 ở Q01 22:08Z |
| PyTorch lúc chạy | **Newly supplied (bracketed)** | `env` 2.13.0+cu130 ghi lúc 18:10Z và 22:08Z; `piper_env` 2.14.1 ghi 30/09 và 22:08Z; không có lệnh cài ở giữa; fingerprint `weight_norm.py:144/145` |
| Whisper version / weights | Version: newly supplied (near-contemporaneous, Q01). Weights: Missing (lúc chạy) | Fingerprint `transcribe.py:130`; Q01; METADATA và hash `small.pt` hiện tại |
| UTMOSv2 revision / weights | Newly supplied (một phần) | **Đường dẫn weights ghi lúc chạy** (4 dòng); revision và hash: chỉ có hiện tại (`direct_url.json` commit `cc2700db…`, hash `c8149d98…`) |
| Seed, precision, SR, timing, warm-up | Already supplied | `JEP/evidence/B_harvard/raw/scripts_original/synth_*.py`, `score.py`; `JEP/JOURNAL_EVIDENCE_CONTEXT.md §3.2` |
| Lệnh / env / log | Already supplied + Newly supplied | Như mục 2 |

## 4. Confounder huấn luyện và MRD

| Yêu cầu | Trạng thái | Locator |
|---|---|---|
| Cài đặt MRD | Already supplied (code) + **Newly supplied** (bằng chứng checkpoint: Hann window; thay đổi so với commit đầu, thời điểm khoanh vùng 22–28/07, trước khi train MRF/SEQ) | `training-confounders.md`; `derived/mrd_hann_window_keys_static.json`; `derived/mrd_window_all_checkpoints_static.json`; `followup-2026-10-05.md §2` |
| Bộ STFT được cấu hình | **Missing** (ghi lúc chạy) / có code hiện tại + commit đầu | Hparams không lưu; `discriminators.py:157`; commit `9fe33bd` dòng 152 |
| Manifest lưu lúc train | **Unrecoverable / Missing** | Không có file manifest của từng phiên; đối chiếu qua TensorBoard (gói cũ) |
| Số bước bị bỏ | **Newly supplied** | SEQ: 22 bước khác nhau (`derived/training_log_events.json`); baseline/MRF: code chưa có cơ chế |
| Clip, clamp, thay đổi theo epoch | Already supplied + Newly supplied | Hparams từng phiên (**mới**, bản sao); diff clamp (gói cũ); **mới:** 140 cảnh báo SDP NaN của baseline, phân bố theo lần resume |
| Khác biệt khi chọn checkpoint | Already supplied (diff) + Newly supplied (log không có dòng loại epoch) | `training-confounders.md` |
| Khác biệt backbone/activation/discriminator/recipe | Already supplied | `JEP/JOURNAL_EVIDENCE_CONTEXT.md §4.6` |

## 5. Số đếm tham số/FLOPs

| Yêu cầu | Trạng thái | Locator |
|---|---|---|
| Script / output gốc | **Newly supplied** | `source-files/count_scripts/` (3 script) + output nguyên văn (5 bản ghi transcript) |
| Số nguyên chính xác, ranh giới, quy ước | Already supplied + Newly supplied | `JEP/evidence/D_architecture/counts_*`; `counts-and-data-provenance.md §1.2` |
| Tách trainable / non-trainable | **Unsupported** | Không có protocol riêng (`counts-and-data-provenance.md`) |
| Danh tính artifact | Một phần | FLOPs lịch sử dựng từ config, không nạp checkpoint; đếm tham số 03–04/10 nạp checkpoint bằng unsafe load |

## 6. Data overlap và lineage

| Yêu cầu | Trạng thái | Locator |
|---|---|---|
| Kiểm trùng Harvard–LJSpeech | Already supplied + Newly supplied (output gốc lúc dựng) | `JEP/evidence/C_data_split/data_split_checks_recomputed.json`; `source-files/transcript_excerpts_2026-10-03.md` L33635 |
| Harvard dùng để tuning/chọn | Already supplied (bằng chứng mốc thời gian); ngoài transcript: UNKNOWN | `JEP/JOURNAL_EVIDENCE_CONTEXT.md §4.4` |
| Split/lịch sử của Piper | **Unrecoverable** từ nguồn hiện có | Hparams checkpoint; model card |
| Baseline kế thừa Piper từ commit nào | **Author account only** (05/10): không fork; viết lại theo ý tưởng Piper và kết hợp một phần VITS2 | `followup-2026-10-05.md §1`; comment tự khai trong code |
| Upstream / license khối IR | Already supplied | `MV/mobilenetv2-verification.md §1` |
| Nguồn cảm hứng MobileNetV2 / BigVGAN | **Author account only** | `MV/author-responses.md` |

## 7. Triển khai (chỉ inventory)

| Yêu cầu | Trạng thái | Locator |
|---|---|---|
| Export / parity ONNX | Already supplied (Q05) | `JEP/evidence/E_onnx_ptq/prior_round_q05/` |
| Graph và scope lượng tử | Already supplied | `JEP/evidence/E_onnx_ptq/onnx_inventory_inspected_now.json` |
| Calibration / selection | Already supplied (lịch sử, có lỗi); ứng viên v0.2 ở Q04 | `JEP/evidence/E_onnx_ptq/historical_calibration60_recomputed.json` |
| Evaluator đã sửa và kết quả | **Missing** (chưa chạy) | — |
| Log thiết bị N150/Pi 5 | **Missing** | Đã kiểm 05/10: không có artifact mới sau 2026-10-04 08:00 ngoài các gói Q01/Q05 |
| Hồ sơ nghe thử | **Missing** | — |
