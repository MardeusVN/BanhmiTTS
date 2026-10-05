# Chuỗi liên kết source → config → checkpoint → evaluation → kết quả

**Ký hiệu:**

- **[CON]**: ghi lúc chạy (log, hparams.yaml, TensorBoard event, callback state trong checkpoint, lệnh khởi chạy).
- **[NOW]**: kiểm lại hiện nay (hash byte, so khớp file).
- **[HSC]**: source candidate lịch sử.
- **[MIS]**: thiếu.

Đường dẫn bắt đầu bằng `JEP/` thuộc gói cũ `journal-evidence-package`; `MV/` thuộc gói `mobilenetv2-verification`; còn lại là gói này.

**Lưu ý phương pháp:** epoch, global_step, callback và hparams của checkpoint trong `JEP/evidence/A_inventory/checkpoint_metadata_now.json` được đọc ngày 04/10 bằng `torch.load(weights_only=False)`, tức chế độ unpickle **không an toàn**, kể cả với checkpoint Piper tải từ ngoài. Đợt này **không** load lại checkpoint. Chỉ băm byte (`derived/large_artifact_hashes_now.json`) và tìm chuỗi tên key trong byte pickle mà không thực thi (`derived/mrd_hann_window_keys_static.json`).

## 1. Bảng tổng hợp

| Mục | HiFi-GAN ResBlock2 (baseline) | Parallel-IR (MRF) | Sequential-IR (SEQ) | Piper (đã công bố) |
|---|---|---|---|---|
| Run ID | `/home/capstone/baseline_v2_noclip`, phiên `lightning_logs/version_0..2` [CON] | `/home/capstone/mrf_111_run_500ep`, `version_0..2` [CON] | `/home/capstone/seq111_final`, `version_0..2` [CON] | Không có run nội bộ. Callback state ghi `training/lj-med/lightning_logs/version_1/checkpoints/epoch=999-step=1114000.ckpt` (đường dẫn trên máy tác giả Piper) [CON] |
| Checkpoint | `best-epoch=1489-val_loss_mel=19.7882.ckpt`; SHA-256 hiện tại `921b0f6d…` [NOW] | `best-epoch=1386-…18.7681.ckpt`; `7ab302dc…` [NOW] | `best-epoch=1442-…19.0136.ckpt`; `c4670261…` [NOW] | `lj-med_1000.ckpt`; `dcf2449b…` [NOW], khớp LFS oid công bố (`JEP/evidence/C_data_split/piper_download_manifest.json`) |
| Epoch / step trong checkpoint | 1489 / 1.168.160 | 1386 / 1.087.408 | 1442 / 1.131.312 | 999 / 1.114.000 |
| Config lưu cùng run | `source-files/hparams/…baseline…version_{0,1,2}__hparams.yaml` [CON] (**mới** trong gói này) | `…mrf_111_run_500ep…version_{0,1,2}` [CON] | `…seq111_final…version_{0,1,2}` [CON] | Chỉ có hparams trong checkpoint (`JEP/…/checkpoint_metadata_now.json`) [CON] |
| Lệnh train / resume | `source-files/launch_scripts/` (launch + resume có clip) [CON]; log `source-files/training_logs/…train.log` [CON] | Lệnh trong transcript (`MV/evidence/…`, Q03); log 3 phiên [CON] | Lệnh trong transcript; log 3 phiên [CON] | [MIS] |
| Git commit / source hash lúc train | [MIS] (WSL không có git) | [MIS] | [MIS] | [MIS] |
| Source candidate lúc train | Q03 §11 / `SOURCE_HISTORY_RECOVERY.json` [HSC] | `resblocks.py` trùng văn bản hiện tại; `generator.py` chỉ khác cách chọn activation [HSC] (`MV/mobilenetv2-verification.md §4`) | Như MRF [HSC] | Clone `piper` local tại HEAD `73c04d8` (chỉ dùng để chạy inference; **không** chứng minh là source đã train) |
| Tiêu chí chọn checkpoint | `ModelCheckpoint(monitor=val_loss_mel, mode=min, save_top_k=3, every_n_epochs=1)`; best score 19,7882 [CON trong callback state] | 18,7681 [CON] | 19,0136 [CON]; code SEQ còn có cổng kiểm SDP trước khi log `val_loss_mel` [HSC] | `monitor=None`, tức checkpoint theo mốc epoch [CON] |
| Lịch sử chọn | **Không** có dòng log "reached … saving" (callback không bật verbose). Chỉ còn tên 3 file `best-*` hiện có và callback state (`derived/training_log_events.json` → `note`) | Như trái | Như trái; log **không** có dòng "unhealthy/not eligible" nào | — |
| Eval Harvard | `run_all.sh` → `synth_banhmi.py baseline <ckpt>`; log ghi `ckpt=…1489…`, `resblock=2` [CON] | log ghi `ckpt=…1386…`, `resblock=mrf` [CON] | log ghi `ckpt=…1442…`, `resblock=mb` [CON] | `synth_piper.py` (đường dẫn checkpoint hardcode) chạy bằng `piper_env` [CON]; log không in đường dẫn checkpoint |
| Kết quả Harvard | `JEP/evidence/B_harvard/raw/harvard_baseline_results.json` | `…mrf…` | `…seq…` | `…piper…` |
| Eval LJ-500 PyTorch | `eval_baseline_fp32_seeded_500.py/.log` | `eval_mrf_final1500_500.py/.log` (checkpoint 1386, manifest MRF) | `eval_seq111_fp32_seeded_500.py/.log` | `piper_infer_batch.py` + `score_piper_original.py` |
| (kèm kết quả) | `JEP/evidence/C_data_split/lj500_results_historical/` | như trái | như trái | như trái |
| Source lúc eval Harvard | [HSC], được củng cố: xem `runtime-metadata.md`, hàng "Source BanhmiTTS lúc chạy" | như trái | như trái | `piper/src/python` (clone local) [HSC] |

## 2. Chuỗi liên kết và điểm đứt

```
run dir + hparams.yaml [CON] ──► checkpoint (filename + callback state [CON]; bytes hash [NOW])
        │                              │
  train log [CON]                      ▼
                         eval script (bản sao byte) + log ghi đường dẫn ckpt [CON]
                                       │
                                       ▼
                         result JSON (bản sao byte; mtime sau lần chạy)
```

| Mắt xích | Đã chứng minh | Còn đứt |
|---|---|---|
| Run → checkpoint | Checkpoint nằm trong thư mục `checkpoints/` của run; callback state ghi `best_model_path` và score; TensorBoard có log validation của 9 phiên (`JEP/…/TENSORBOARD_VAL_HEADS.json`) | Không có hash checkpoint ghi lúc chạy |
| Checkpoint → eval | Log Harvard in đường dẫn checkpoint (3 model BanhmiTTS). ctime của checkpoint đều trước 03/10 (`derived/large_artifact_hashes_now.json`) | Hash lúc chạy [MIS]; Piper: đường dẫn chỉ có trong script |
| Eval → result | Result JSON khớp manifest 720/720; thời lượng WAV khớp (gói cũ) | Result JSON không nhúng hash model, scorer hay source |
| Source → mọi bước | Source candidate (Q03 §11); snapshot Q01 trùng bản hiện tại | Không có commit hay source hash ghi lúc train/eval |

**Kết luận:** đủ để nói *"the reported Harvard-720 results were produced from the checkpoint files named in the run log, whose present bytes are hashed"*. **Không** đủ để nói rằng source hay forward lúc chạy đã được chứng minh danh tính theo byte.
