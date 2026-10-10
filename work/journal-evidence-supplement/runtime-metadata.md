# Runtime và scorer metadata của lần chạy Harvard-720 (2026-10-03, 18:53–21:15Z)

**Nguyên tắc:** cột "Ghi lúc chạy" chỉ chứa thông tin do chính lần chạy để lại (log, lệnh khởi chạy, script đã chạy). Môi trường **hiện tại** nằm ở cột riêng và không thay thế cho phiên bản lịch sử. Không suy phiên bản từ mtime hay ngày cài.

**Nguồn:**

- Log `harvard_run_all.log`, SHA-256 `76a3e4101d21b3feb2c186153a9b0c03de5b3be40ef77b43e79834f159aac729` (ghi trong [derived/harvard_runtime_fingerprints.json](derived/harvard_runtime_fingerprints.json)); bản sao byte nằm trong gói cũ `journal-evidence-package/evidence/B_harvard/raw/`.
- Script đã chạy: `journal-evidence-package/evidence/B_harvard/raw/scripts_original/`.
- Lệnh khởi chạy: [source-files/transcript_excerpts_2026-10-03.md](source-files/transcript_excerpts_2026-10-03.md), dòng L33639/L33645.

| Mục | Ghi lúc chạy | Bằng chứng gián tiếp (fingerprint, gần thời điểm) | Môi trường hiện tại (04–05/10, tách riêng) | Trạng thái |
|---|---|---|---|---|
| Lệnh / launcher | `nohup /home/capstone/scripts/harvard/run_all.sh > /tmp/harvard_run_all.log` lúc **2026-10-03T18:53:53Z** (transcript L33639); `run_all.sh` gọi `/home/capstone/env/bin/python` (BanhmiTTS synth + mọi lần chấm) và `/home/capstone/piper_env/bin/python` (Piper synth) | — | Script còn nguyên, hash trong gói cũ | **Đã có** (gói cũ) + **mới**: bản ghi lệnh khởi chạy |
| CPU model | Không ghi | **Follow-up 05/10:** `lscpu` trong bản ghi Q01 lúc 22:08Z (i7-14700, 24 CPU logic) **cùng lần boot WSL** với lần chạy (boot 29/09 15:32Z); bản ghi 01/10 cũng ra như vậy | Intel Core i7-14700 (lscpu, 04/10) | **Supported (cùng lần boot)**; không phải bản ghi lúc chạy |
| OS | Không ghi | **Follow-up:** kernel `6.18.33.1-microsoft-standard-WSL2`, glibc 2.39 (Q01 22:08Z, cùng lần boot, nên kernel giống lúc chạy) | Ubuntu 24.04.4 LTS (WSL) | Kernel: **supported**; point release của distro: chỉ có ở môi trường hiện tại |
| Python | Log có đường dẫn `…/lib/python3.10/site-packages/…` của cả `env` và `piper_env`, nên lúc chạy là **Python 3.10.x** | **Follow-up:** 3.10.20 ở Q01 22:08Z; không có lệnh cài nào từ 30/09 | 3.10.20 cả hai env | **Near-contemporaneous** |
| PyTorch | Không ghi phiên bản | Cảnh báo lúc chạy trỏ tới `torch/nn/utils/weight_norm.py:144` (env) và `:145` (piper_env), khớp torch 2.13.0 / 2.14.1. **Follow-up:** `env` in "torch 2.13.0+cu130" lúc 18:10:36Z (trước khi chạy) và Q01 22:08Z cũng ghi 2.13.0+cu130; `piper_env` 2.14.1+cu130 ghi 30/09, Q01 ghi 2.14.1; không có lệnh cài nào ở giữa | env 2.13.0+cu130; piper_env 2.14.1+cu130 | **Bracketed** (trước + sau, không có lệnh cài ở giữa); không phải bản ghi bên trong lần chạy |
| Thread | Script không đặt thread; log không ghi; lệnh khởi chạy không đặt biến OMP/MKL | Q01 ghi biến thread của tiến trình archive, không phải của lần chạy | `torch.get_num_threads()` = 12 (cả hai env) | **Missing** (chỉ biết là mặc định của PyTorch) |
| Precision | FP32 trên CPU: script không dùng autocast hay half | — | — | **Đã có** (script) |
| Sample rate | 22.050 Hz: script và header của 2.880 WAV | — | — | **Đã có** (gói cũ `wav_inventory.csv`) |
| Seed | `torch.manual_seed(1234)` trước **mỗi** câu khi synth; UTMOSv2 và Whisper **không seed** | — | — | **Đã có** (script) |
| Timing | Bao quanh lời gọi `infer` / `model(...)`; mẫu số là thời lượng của chính output; không warm-up; 1 lần đo | — | — | **Đã có** (script) |
| Whisper package | Đường dẫn `…/env/…/site-packages/whisper/transcribe.py:130` trong 2.880 cảnh báo "Performing inference on CPU" | Dòng 130 của file hiện tại đúng là `warnings.warn("Performing inference on CPU…")` | `openai-whisper 20250625` (METADATA hiện tại, bản sao trong `source-files/scorer_install_metadata_current/`) | **Follow-up:** Q01 22:08Z ghi 20250625; không có lệnh cài từ 30/09. **Near-contemporaneous**; fingerprint **phù hợp** |
| Whisper weights | Script gọi `whisper.load_model("small")`; log **không** ghi đường dẫn hay hash | Code `whisper/__init__.py:54–92` (bản hiện tại) so SHA-256 của file với giá trị nằm trong URL khi load, nếu lệch thì tải lại. Log Harvard **không** có thông báo "checksum does not match" | `~/.cache/whisper/small.pt`, SHA-256 `9ecf7799…e794` (byte hiện tại) | Weights lúc chạy: **Missing**; chỉ có suy luận gián tiếp |
| UTMOSv2 weights | Log ghi **4 lần** `Loaded checkpoint from /home/dev/.cache/utmosv2/models/fusion_stage3/fold0_s42_best_model.pth` | — | Byte hiện tại: SHA-256 `c8149d98…5e57` (`derived/large_artifact_hashes_now.json`) | Đường dẫn: **đã ghi lúc chạy (mới)**; hash lúc chạy: **Missing** |
| UTMOSv2 code | Cảnh báo trỏ tới `utmosv2/_core/model/_common.py:290` | Dòng 290 của file hiện tại là `with autocast():` | Cài từ git `sarulab-speech/UTMOSv2` commit `cc2700db57bb83ee13dc31ebe1b868c254e15d09` (`direct_url.json` hiện tại); bản 1.3.1.dev0 | Revision lúc chạy: **Missing**; fingerprint **phù hợp** |
| NumPy | Cảnh báo "(Deprecated NumPy 1.25.)" cho thấy NumPy ≥ 1.25 lúc chạy | **Follow-up:** Q01 22:08Z: `env` 1.26.4, `piper_env` 1.23.5 (cảnh báo "Deprecated NumPy 1.25" khớp với `env`; NumPy 1.23.5 cũ hơn bản đưa ra cảnh báo đó) | 1.26.4 | **Near-contemporaneous** |
| Source BanhmiTTS lúc chạy | Không có hash ghi lúc chạy | Lần ghi cuối vào source WSL trước khi chạy: sync lúc 18:39:28Z (transcript L33343). **Không** có lần ghi nào được ghi nhận từ đó tới 22:10Z (đã đọc từng lệnh). Snapshot Q01 lúc **22:07Z**: 61/62 file `banhmi_train/**/*.py` trùng byte với bản hiện tại (`derived/wsl_source_vs_q01_snapshot.json`); file khác duy nhất là `export_onnx.py` (Q05 sửa ngày 04/10, không dùng cho Harvard) | — | **Historical source candidate, được củng cố.** Không phải hash lúc chạy |

**Giới hạn của "fingerprint":** số dòng trong cảnh báo khớp với file hiện tại chỉ cho thấy file lúc chạy có cùng bố cục ở dòng đó. Nhiều phiên bản package có thể có cùng số dòng. Vì vậy đây là bằng chứng **phù hợp**, không phải định danh phiên bản.

**Follow-up 05/10:** bản ghi môi trường của Q01 (`source-files/q01_ENVIRONMENT_AT_ARCHIVE_2026-10-03T220816Z.json`) và cách khoanh vùng (lần boot WSL, quét lệnh cài) được trình bày ở [followup-2026-10-05.md §3](followup-2026-10-05.md). Mức "near-contemporaneous/bracketed" chỉ dựa trên các lệnh đi qua phiên Claude Code có ghi transcript.

**Lưu ý về các vòng trước:** các thông số môi trường trong `journal-evidence-package/evidence/A_inventory/environment_now.json` là quan sát **hiện tại** (04/10), không phải lúc chạy.
