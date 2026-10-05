# Runtime và scorer metadata của lần chạy Harvard-720 (2026-10-03, 18:53–21:15Z)

**Nguyên tắc:** cột "Ghi lúc chạy" chỉ chứa thông tin do chính lần chạy để lại (log, lệnh khởi chạy, script đã chạy). Môi trường **hiện tại** nằm ở cột riêng và không thay thế cho phiên bản lịch sử. Không suy phiên bản từ mtime hay ngày cài.

**Nguồn:**

- Log `harvard_run_all.log`, SHA-256 `76a3e4101d21b3feb2c186153a9b0c03de5b3be40ef77b43e79834f159aac729` (ghi trong [derived/harvard_runtime_fingerprints.json](derived/harvard_runtime_fingerprints.json)); bản sao byte nằm trong gói cũ `journal-evidence-package/evidence/B_harvard/raw/`.
- Script đã chạy: `journal-evidence-package/evidence/B_harvard/raw/scripts_original/`.
- Lệnh khởi chạy: [source-files/transcript_excerpts_2026-10-03.md](source-files/transcript_excerpts_2026-10-03.md), dòng L33639/L33645.

| Mục | Ghi lúc chạy | Bằng chứng gián tiếp (fingerprint, gần thời điểm) | Môi trường hiện tại (04–05/10, tách riêng) | Trạng thái |
|---|---|---|---|---|
| Lệnh / launcher | `nohup /home/capstone/scripts/harvard/run_all.sh > /tmp/harvard_run_all.log` lúc **2026-10-03T18:53:53Z** (transcript L33639); `run_all.sh` gọi `/home/capstone/env/bin/python` (BanhmiTTS synth + mọi lần chấm) và `/home/capstone/piper_env/bin/python` (Piper synth) | — | Script còn nguyên, hash trong gói cũ | **Đã có** (gói cũ) + **mới**: bản ghi lệnh khởi chạy |
| CPU model | Không ghi | — | Intel Core i7-14700 (lscpu, 04/10) | **Missing** cho lúc chạy |
| OS | Không ghi | — | Ubuntu 24.04.4 LTS (WSL) | **Missing** cho lúc chạy |
| Python | Log có đường dẫn `…/lib/python3.10/site-packages/…` của cả `env` và `piper_env`, nên lúc chạy là **Python 3.10.x** | — | 3.10.20 cả hai env | Minor version: **Missing** |
| PyTorch | Không ghi phiên bản | Cảnh báo lúc chạy trỏ tới `torch/nn/utils/weight_norm.py:144` (env) và `:145` (piper_env). File hiện tại có `WeightNorm.apply(module, name, dim)` đúng ở dòng 144 (torch 2.13.0) và 145 (torch 2.14.1) | env 2.13.0+cu130; piper_env 2.14.1+cu130 | **Phù hợp** với hai bản torch khác nhau như hiện tại; **không chứng minh** phiên bản |
| Thread | Script không đặt thread; log không ghi | — | `torch.get_num_threads()` = 12 (cả hai env) | **Missing** cho lúc chạy |
| Precision | FP32 trên CPU: script không dùng autocast hay half | — | — | **Đã có** (script) |
| Sample rate | 22.050 Hz: script và header của 2.880 WAV | — | — | **Đã có** (gói cũ `wav_inventory.csv`) |
| Seed | `torch.manual_seed(1234)` trước **mỗi** câu khi synth; UTMOSv2 và Whisper **không seed** | — | — | **Đã có** (script) |
| Timing | Bao quanh lời gọi `infer` / `model(...)`; mẫu số là thời lượng của chính output; không warm-up; 1 lần đo | — | — | **Đã có** (script) |
| Whisper package | Đường dẫn `…/env/…/site-packages/whisper/transcribe.py:130` trong 2.880 cảnh báo "Performing inference on CPU" | Dòng 130 của file hiện tại đúng là `warnings.warn("Performing inference on CPU…")` | `openai-whisper 20250625` (METADATA hiện tại, bản sao trong `source-files/scorer_install_metadata_current/`) | Phiên bản lúc chạy: **Missing**; fingerprint **phù hợp** |
| Whisper weights | Script gọi `whisper.load_model("small")`; log **không** ghi đường dẫn hay hash | Code `whisper/__init__.py:54–92` (bản hiện tại) so SHA-256 của file với giá trị nằm trong URL khi load, nếu lệch thì tải lại. Log Harvard **không** có thông báo "checksum does not match" | `~/.cache/whisper/small.pt`, SHA-256 `9ecf7799…e794` (byte hiện tại) | Weights lúc chạy: **Missing**; chỉ có suy luận gián tiếp |
| UTMOSv2 weights | Log ghi **4 lần** `Loaded checkpoint from /home/dev/.cache/utmosv2/models/fusion_stage3/fold0_s42_best_model.pth` | — | Byte hiện tại: SHA-256 `c8149d98…5e57` (`derived/large_artifact_hashes_now.json`) | Đường dẫn: **đã ghi lúc chạy (mới)**; hash lúc chạy: **Missing** |
| UTMOSv2 code | Cảnh báo trỏ tới `utmosv2/_core/model/_common.py:290` | Dòng 290 của file hiện tại là `with autocast():` | Cài từ git `sarulab-speech/UTMOSv2` commit `cc2700db57bb83ee13dc31ebe1b868c254e15d09` (`direct_url.json` hiện tại); bản 1.3.1.dev0 | Revision lúc chạy: **Missing**; fingerprint **phù hợp** |
| NumPy | Cảnh báo "(Deprecated NumPy 1.25.)" cho thấy NumPy ≥ 1.25 lúc chạy | — | 1.26.4 | Chỉ có cận dưới |
| Source BanhmiTTS lúc chạy | Không có hash ghi lúc chạy | Lần ghi cuối vào source WSL trước khi chạy: sync lúc 18:39:28Z (transcript L33343). **Không** có lần ghi nào được ghi nhận từ đó tới 22:10Z (đã đọc từng lệnh). Snapshot Q01 lúc **22:07Z**: 61/62 file `banhmi_train/**/*.py` trùng byte với bản hiện tại (`derived/wsl_source_vs_q01_snapshot.json`); file khác duy nhất là `export_onnx.py` (Q05 sửa ngày 04/10, không dùng cho Harvard) | — | **Historical source candidate, được củng cố.** Không phải hash lúc chạy |

**Giới hạn của "fingerprint":** số dòng trong cảnh báo khớp với file hiện tại chỉ cho thấy file lúc chạy có cùng bố cục ở dòng đó. Nhiều phiên bản package có thể có cùng số dòng. Vì vậy đây là bằng chứng **phù hợp**, không phải định danh phiên bản.

**Lưu ý về các vòng trước:** các thông số môi trường trong `journal-evidence-package/evidence/A_inventory/environment_now.json` là quan sát **hiện tại** (04/10), không phải lúc chạy.
