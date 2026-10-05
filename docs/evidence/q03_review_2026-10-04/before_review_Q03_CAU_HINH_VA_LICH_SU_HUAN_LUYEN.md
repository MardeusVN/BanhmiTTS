# Q03 — Cấu hình và lịch sử huấn luyện dùng cho paper

Cập nhật: **04/10/2026**. **Đã hoàn tất hồ sơ đối chiếu trong phạm vi bằng chứng hiện có**: bốn checkpoint được chọn, code đã lưu, optimizer/callback, chín bộ hparams theo phiên, log train/resume và manifest. Các phần lịch sử chưa xác minh được liệt kê riêng; không coi toàn bộ phép so sánh đã được kiểm soát.

Nguồn chính là [gói Q01](evidence/q01_2026-10-04/BAO_CAO_Q01.md), bổ sung việc đọc metadata/hash của ba `last.ckpt` hiện có. Không train, dựng model, chạy inference, export hoặc chấm điểm. Không thực thi các script tái dựng split bằng model/RNG.

**Bổ sung cùng ngày (xem [§10](#10-bổ-sung-04102026-đóng-các-mục-còn-thiếu)):** split thực tế của baseline, MRF, SEQ ở **cả chín phiên** đã được xác định bằng log TensorBoard ghi trong lúc train; split MRF được tái dựng một lần và chỉ chấp nhận vì khớp đúng thứ tự với hai mốc độc lập. Mục 6–8 được cập nhật tương ứng; các phần không khôi phục được vẫn giữ là giới hạn.

## 1. Cách đọc mức bằng chứng

| Ký hiệu | Ý nghĩa |
|---|---|
| **K** | Đọc trực tiếp từ checkpoint đã xác định hash: hparams, tensor keys/shapes, optimizer, scheduler, callback. |
| **L** | Có log train/resume hoặc hparams của phiên tương ứng. |
| **C** | Mã nguồn/config trong snapshot Q01 giải thích cơ chế. Source hiện tại không tự chứng minh code đã bất biến trong toàn bộ lịch sử train. |
| **M** | Phép kiểm trên manifest đang lưu: số ID, giao tập, thứ tự, hash. Không tự chứng minh manifest đã dùng ở một run cũ. |
| **T** | Ghi **trong lúc train** vào file TensorBoard event của đúng phiên đó (có wall-time), không phải tái dựng về sau. |
| **F** | Mốc thời gian do kernel ghi (birth/ctime trên ext4), không đặt lại được bằng `touch`/`cp -p`. |
| **H** | Transcript có dấu thời gian của các phiên làm việc Claude Code: lệnh khởi chạy/resume và mọi lần sửa/sync code đi qua công cụ. Không bao phủ chỉnh sửa thủ công ngoài các phiên này. |
| **Chưa xác minh** | Chưa có đủ bằng chứng để khẳng định lịch sử thực thi. Không thay bằng giả định thuận lợi cho kết luận. |

Chi tiết máy đọc được: [Q03_EVIDENCE.json](evidence/q03_2026-10-04/Q03_EVIDENCE.json). Trường `sources` chứa đường dẫn nguồn, đường dẫn trong gói Q01, SHA-256, kích thước và mtime; `logs`/`source_excerpts` chứa đoạn trích kèm số dòng. Các số dòng log dùng `splitlines()`, có thể khác cách editor hiển thị carriage return.

## 2. Checkpoint và quy tắc chọn

Các epoch dưới đây là **giá trị metadata, đếm từ 0**. Tên Piper `lj-med_1000` tương ứng metadata epoch 999; không gọi đó là epoch 1000 theo cùng cách đánh số với các checkpoint còn lại.

| Nội dung | Baseline BanhmiTTS | MRF(1,1,1) | SEQ(1,1,1) | Piper gốc |
|---|---|---|---|---|
| Checkpoint đang đối chiếu | `best-epoch=1489-val_loss_mel=19.7882.ckpt` | `best-epoch=1386-val_loss_mel=18.7681.ckpt` | `best-epoch=1442-val_loss_mel=19.0136.ckpt` | `lj-med_1000.ckpt` |
| Epoch trong checkpoint **K** | 1489 | 1386 | 1442 | 999 |
| `global_step` trong checkpoint **K** | 1.168.160 | 1.087.408 | 1.131.312 | 1.114.000 |
| Callback monitor **K** | `val_loss_mel`, `mode=min` | `val_loss_mel`, `mode=min` | `val_loss_mel`, `mode=min` | `monitor=None`, không có best score theo validation |
| Best score lưu trong callback **K** | 19,7881698608 | 18,7680931091 | 19,0136032104 | Không ghi |
| Cuối run hiện còn `last.ckpt` **K/L** | Epoch 1499, callback vẫn chọn 1489 | Epoch 1499, callback vẫn chọn 1386 | Epoch 1499, callback vẫn chọn 1442 | Chưa có hồ sơ `last.ckpt`/log gốc riêng |
| Cách mô tả hợp lệ | Checkpoint được callback cuối run giữ là tốt nhất theo validation mel loss | Tương tự | Tương tự | Checkpoint Piper công bố ở mốc 1.000 epoch; không gọi là best-validation checkpoint |

Ba `last.ckpt` BanhmiTTS cùng lưu `global_step=1.176.000`. Đây là bộ đếm của framework, không phải thời gian train, số mẫu duy nhất hoặc bảo đảm từng lần đếm đều cập nhật trọng số thành công. Log SEQ có các bước bị bỏ qua do gradient không hữu hạn.

Code đã lưu cấu hình kiểm tra checkpoint mỗi epoch, giữ `save_top_k=3`, `save_last=True` và thư mục checkpoint cố định. Callback trong các checkpoint đã chọn và `last.ckpt` cuối đều phù hợp với quy tắc này. Có thể mô tả quy tắc chọn theo validation mel loss; không mở rộng thành “tốt nhất trong mọi thử nghiệm đã từng chạy” hoặc “tốt nhất theo UTMOS/WER”.

`val_loss_mel` trong code đã lưu là mel L1 có nhân `c_mel=45`. Không đồng nhất số loss này với điểm chất lượng tiếng nói hoặc một phép đo trực tiếp độ tự nhiên. Code hiện tại còn có kiểm tra sức khỏe SDP khi log validation; sự hiện diện của nhánh này trong snapshot không chứng minh nó đã tồn tại ở mọi giai đoạn trước đây.

Bằng chứng bổ sung cuối run: [FINAL_RUN_CALLBACKS.json](evidence/q03_2026-10-04/FINAL_RUN_CALLBACKS.json). File này ghi hash/thời điểm quan sát của `last.ckpt` **hiện tại**; không khôi phục được nội dung `last.ckpt` tại các lần resume cũ.

## 3. Kiến trúc: phần dùng chung và phần khác

| Thành phần | Baseline BanhmiTTS | MRF(1,1,1) | SEQ(1,1,1) | Piper gốc | Bằng chứng |
|---|---|---|---|---|---|
| Text encoder | Embedding 256 × 192; Transformer 6 lớp, 2 heads, FFN 768 | Cùng cấu trúc tham số | Cùng cấu trúc tham số | State-key/shape khớp text encoder baseline | **K/C** |
| Posterior encoder | Linear spectrogram 513 bins; hidden/inter 192; WN 16 lớp, kernel 5 | Cùng cấu trúc tham số | Cùng cấu trúc tham số | State-key/shape khớp posterior baseline | **K/C** |
| Acoustic flow | 4 coupling blocks có Transformer trong conditioner | Cùng cấu trúc tham số | Cùng cấu trúc tham số | Coupling flow không có các tensor attention bổ sung | **K/C** |
| Duration predictor | Flow-based SDP | Cùng cấu trúc tham số | Cùng cấu trúc tham số | State-key/shape khớp SDP baseline | **K/C** |
| MAS | Có hparams noise ban đầu 0,01, decay 2e-6 | Cùng hparams | Cùng hparams | Code Piper không có nhánh noise bổ sung đó | **K/C** |
| Duration discriminator | Có | Có | Có | Không có trong state dict | **K/C** |
| Decoder `resblock` | `"2"` | `"mrf"` | `"mb"` | `"2"` | **K** |
| Tổ chức residual ở mỗi tầng | Ba ResBlock2 song song, trung bình đầu ra | Ba inverted-residual block song song, trung bình đầu ra | Hai inverted-residual block nối tiếp | Cùng họ ResBlock2/fusion với baseline | **K/C** |
| Kernel residual/depthwise | Dense kernel 3/5/7 | Depthwise kernel 3/5/7 | Hai depthwise kernel đều 3 | Dense kernel 3/5/7 | **K/C** |
| Dilation residual | (1,2), (2,6), (3,12) theo ba kernel | Depthwise dilation 1 trong code đã lưu | Depthwise dilation 1 trong code đã lưu | (1,2), (2,6), (3,12) | **K/C** |
| Expansion theo tầng | Không áp dụng | (1,1,1) | (1,1,1) | Không áp dụng | **K/C** |
| Activation decoder | LeakyReLU | SnakeBeta | SnakeBeta | LeakyReLU | **K/C** |
| Activation ngay trước `conv_post` | LeakyReLU slope 0,1 | SnakeBeta | SnakeBeta | `F.leaky_relu(x)` dùng mặc định 0,01 | **C**; slope không được mã hóa thành tensor trainable |
| Discriminator waveform | Một scale + năm period discriminators | Như baseline, thêm MRD | Như baseline, thêm MRD | Một scale + năm period discriminators | **K/C** |
| F0 predictor / Vocos / speaker embedding trong cấu hình được chọn | Không có nhánh tương ứng trong checkpoint/code path đã đối chiếu | Không dùng | Không dùng | Không có trong checkpoint này | **K/C** |

**Bằng chứng dùng chung backbone:** state-key/shape của `enc_p`, `enc_q`, `flow`, `dp` khớp giữa ba checkpoint BanhmiTTS. Số state entries tương ứng là **111 / 100 / 184 / 284**. Piper có cùng schema `enc_p`, `enc_q`, `dp`; flow Piper có **112** entries. Equality về schema không phải equality về trọng số, forward semantics hoặc recipe train.

**Bằng chứng decoder thật:** checkpoint MRF có 9 depthwise-convolution weight tensors, gồm ba kernel 3/5/7 ở mỗi tầng; SEQ có 6 tensors, hai kernel 3 ở mỗi tầng. Các pointwise expansion shapes xác nhận tỷ lệ 1, không phải chỉ suy từ tên `(1,1,1)`. Hparams vẫn chứa các trường dense-resblock kế thừa; không dùng những trường đó để mô tả kernel/dilation đang thực thi của MRF/SEQ.

Ba decoder BanhmiTTS và Piper medium dùng chung thông số upsampling tổng thể: input latent 192 channels; initial channel 256; ba tầng stride **8/8/4**, kernel **16/16/8**, channel **128/64/32**; đầu ra waveform một kênh. Baseline/Piper có khác biệt activation cuối nên không gọi hai decoder là hoàn toàn giống nhau.

## 4. Cấu hình huấn luyện lưu trong checkpoint

| Thông số | Baseline BanhmiTTS | MRF | SEQ | Piper gốc |
|---|---|---|---|---|
| PyTorch Lightning ghi trong checkpoint | 1.7.7 | 1.7.7 | 1.7.7 | 1.9.5 |
| Training precision | `bf16`; log xác nhận bfloat16 AMP | `bf16`; log xác nhận AMP | `bf16`; log xác nhận AMP | `32` |
| Accelerator / devices / strategy | GPU / 2 / DDP | GPU / 2 / DDP | GPU / 2 / DDP | GPU / 1 / strategy không ghi cụ thể |
| Batch size cấu hình | 16 mỗi process | 16 mỗi process | 16 mỗi process | 22 |
| Batch danh định gộp hai GPU | 32 nếu không tích lũy gradient | 32 với cùng điều kiện | 32 với cùng điều kiện | 22 trên một device |
| `accumulate_grad_batches` trong hparams | `null` | `null` | `null` | `null` |
| Seed cấu hình | 1234 | 1234 | 1234 | 1234 |
| `num_workers` | 8 | 1 | 1 | 1 |
| `gradient_clip_val` ở checkpoint được chọn | **1,0** | `null` | `null` | `null` |
| Giới hạn epoch cuối của run | 1500 | 1500, nâng từ 500 rồi 1000 | 1500 | 1000 |
| `max_phoneme_ids` | `null` | `null` | `null` | **400** |
| Hparams về chia dữ liệu | Val 100, test 500 | Val 100, test 500 | Val 100, test 500 | `validation_split=0.05`, `num_test_examples=0` |
| Sample rate / STFT | 22.050 Hz; FFT/window 1024, hop 256 | Như baseline | Như baseline | Như baseline |
| Segment training | 8192 samples = 32 latent frames | Như baseline | Như baseline | Như baseline |

`null` được báo đúng theo checkpoint; không tự đổi thành một con số đã được CLI chỉ định. Batch 32 là cách quy đổi danh định từ batch 16 × hai process, không bảo đảm mọi batch đều chứa 32 ví dụ khác nhau vì padding/sampling và ranh giới batch. Precision huấn luyện không phải nhãn precision suy luận FP32/PTQ.

Các optimizer/scheduler được xác nhận trực tiếp từ checkpoint, kết hợp code **K/C**:

| Thông số | Cả bốn checkpoint |
|---|---|
| Optimizer | Hai AdamW: generator và các discriminator tương ứng |
| Learning rate khởi đầu | 2e-4 |
| Betas / epsilon | (0,8; 0,99) / 1e-9 |
| Weight decay lưu trong optimizer | 0,01 |
| Scheduler | ExponentialLR, gamma 0,999875 |
| Mel reconstruction coefficient / KL coefficient | 45 / 1 |

Optimizer BanhmiTTS lưu `fused=True`; Piper lưu `fused=None`. Không dùng khác biệt này để kết luận tác động chất lượng khi chưa có thực nghiệm kiểm soát.

**Loss không hoàn toàn giống nhau:** cả bốn có waveform adversarial, feature matching, mel reconstruction, KL và SDP duration likelihood theo code tương ứng. Ba BanhmiTTS thêm duration adversarial loss. MRF/SEQ còn thêm adversarial và feature-matching loss từ MRD; hệ số MRD ở đường HiFi-GAN-family hiện tại là **1,0**, không phải trường `vocos_mrd_loss_coeff=0.1` kế thừa trong hparams. `use_vocos=False` nên trường đó không quyết định nhánh MRF/SEQ này.

## 5. Lịch train/resume đã xác minh

Ngày dưới đây lấy từ **mtime của hparams trong snapshot**, không phải bằng chứng độc lập về thời điểm bắt đầu/kết thúc run. Giữ UTC để đối chiếu với manifest. Quy tắc khôi phục có bằng chứng từ log và hparams; hash checkpoint trung gian tại thời điểm resume còn thiếu.

| Model / phiên | Mtime hparams UTC | Nguồn khởi động/khôi phục | Clip | Giới hạn epoch |
|---|---|---|---|---:|
| Baseline `version_0` | 26/08/2026 | Hparams `resume_from_checkpoint=null` | `null` | 1500 |
| Baseline `version_1` | 27/08/2026 | Log/hparams chỉ định `best-epoch=89-val_loss_mel=22.4389.ckpt` | 1,0 | 1500 |
| Baseline `version_2` | 31/08/2026 | Log/hparams chỉ định `best-epoch=870-val_loss_mel=20.1505.ckpt` | 1,0 | 1500 |
| MRF `version_0` | 10/09/2026 | Hparams không chỉ định resume | `null` | 500 |
| MRF `version_1` | 12/09/2026 | `last.ckpt`; log xác nhận khôi phục trạng thái | `null` | 1000 |
| MRF `version_2` | 16/09/2026 | `last.ckpt`; log xác nhận khôi phục trạng thái | `null` | 1500 |
| SEQ `version_0` | 23/09/2026 | Hparams không chỉ định resume; log đọc canonical split | `null` | 1500 |
| SEQ `version_1` | 28/09/2026 | `last.ckpt`; log khôi phục và đọc canonical split | `null` | 1500 |
| SEQ `version_2` | 29/09/2026 | `last.ckpt`; log khôi phục và đọc canonical split | `null` | 1500 |
| Piper | Chưa có hparams/log phiên gốc độc lập | Checkpoint có `resume_from_checkpoint=null`; callback path chứa `version_1` | `null` | 1000 |

Log baseline/MRF/SEQ đều có thông báo đạt `max_epochs=1500`; ba `last.ckpt` hiện tại đều là epoch 1499. Vì `last.ckpt` là tên file có thể bị ghi đè, không suy được hash của nội dung mà từng lần resume đã đọc chỉ từ đường dẫn hiện tại.

Tên thư mục **`baseline_v2_noclip` không mô tả đúng toàn bộ run**: clip đã bật từ phiên resume dùng checkpoint 89 và vẫn là 1,0 ở checkpoint cuối được chọn. Không viết “cả ba model đều train không gradient clipping”.

Log SEQ có **34 dòng** và **10 dòng** thông báo bỏ qua optimizer step do gradient không hữu hạn ở hai file đầu; các dòng có thể lặp theo hai rank DDP. Chúng xác nhận cơ chế bỏ qua update đã được thực thi, không phải số lượng batch độc lập nếu chưa khử trùng. Không có thông báo tương ứng trong các log baseline/MRF được đọc không chứng minh các run đó chưa từng gặp lỗi số học. Q03 không đọc lại toàn bộ TensorBoard event hàng chục GB và không khẳng định đã khôi phục mọi thử nghiệm thất bại trước run cuối.

## 6. Manifest: phân biệt bản đang có với bản dùng khi train

| Tài liệu hiện có | Số lượng / kết quả kiểm tra | Phạm vi chứng minh |
|---|---|---|
| `dataset.jsonl` | 13.100 dòng, 13.100 `audio_norm_path` khác nhau | Danh mục dữ liệu trong snapshot; không tự chứng minh byte nội dung bất biến ở mọi run. |
| `canonical_split.json` | Train 12.500 / val 100 / test 500; không giao, không thiếu hoặc thừa path so với dataset hiện có | Một split hiện tại nhất quán. |
| Test manifest baseline | 500 path khác nhau; membership khớp toàn bộ canonical test, **thứ tự khác canonical test** | Cùng tập ID hiện tại, không phải cùng thứ tự với file canonical. |
| Test manifest MRF | 500 path khác nhau; giao test baseline **21/500** | Hai manifest test cũ khác nhau. |
| MRF test đối chiếu canonical hiện tại | 478 thuộc train, 1 thuộc val, 21 thuộc test | Membership trong **canonical hiện tại**. Theo chiều ngược lại (§10.2): 473/500 câu canonical test nằm trong **train thực tế của MRF**, 6 câu trong val MRF. |

Trong các phép kiểm trên, ID là toàn bộ `audio_norm_path` được lưu trong manifest. Không tạo lại split bằng seed trong lượt này.

| Model | Bằng chứng về split của run | Trạng thái lịch sử |
|---|---|---|
| Baseline | Có test manifest và script `extract_canonical_split.py` dựng model theo hparams checkpoint rồi lấy chỉ số từ loader. **Bổ sung T:** log TensorBoard của cả ba phiên ghi cùng một chuỗi năm câu validation đầu, trùng đúng vị trí `val[0..4]` của `canonical_split.json`. | **Đã xác định (T + M), xem §10.1.** Canonical là split thực tế của baseline ở cả ba phiên; split không đổi khi resume. |
| MRF | Có test manifest và `build_mrf_testset.py` tái dựng bằng hparams checkpoint **836**. **Bổ sung T:** ba phiên ghi cùng một chuỗi năm câu validation đầu, khác canonical. | **Đã xác định (T + M), xem §10.2.** Bản tái dựng khớp đúng thứ tự với log TensorBoard và với test manifest 15/09; split không đổi qua ba phiên. Manifest đầy đủ: [MRF_SPLIT_RECONSTRUCTED_VALIDATED.json](evidence/q03_bosung_2026-10-04/MRF_SPLIT_RECONSTRUCTED_VALIDATED.json). |
| SEQ | Cả ba log của `seq111_final` và hai resume đều ghi đọc `canonical_split.json`. Mtime bản canonical hiện có là 19/09 UTC, trước mtime hparams phiên đầu. **Bổ sung F/T:** birth = ctime = mtime = 19/09 21:55 UTC; TensorBoard ba phiên ghi đúng `val[0..4]` canonical. | **Đã xác định (L + F + T), xem §10.3.** File chưa từng bị sửa hoặc tạo lại sau 19/09, nên mọi phiên SEQ đã đọc đúng nội dung có hash hiện tại. |
| Piper | Hparams có validation ratio 0,05, test count 0 và cap phoneme IDs 400. | Chưa có manifest train/validation gốc hoặc log chia dữ liệu; không xác định chính xác overlap của checkpoint Piper với test LJSpeech từ các trường này. **Không khôi phục được**; xử lý bằng bộ đánh giá ngoài LJSpeech (§10.5). |

Hash các manifest hiện có:

| File | SHA-256 |
|---|---|
| `dataset.jsonl` | `f4a72ae0ed238dfdb3ca995b6678dfe33fe3b59297331d6551a4d6960102295b` |
| `canonical_split.json` | `e678cf436075a10bb68c9a1b435f33c4a40ff1f095b7b78ac12f546c5f12ae9d` |
| `eval_true_testset_500_baseline.json` | `72916b93d84a9ea7acc020da5af966a1fb6233b2af3594a95e62feff8838756e` |
| `eval_true_testset_500_mrf.json` | `01986a8e8b85aa2bcb7ff89f9cc9db33f0cafc13a7496c568ccad1c9da20b3c3` |

Baseline/MRF/SEQ đều ghi seed 1234 nhưng điều đó không đủ để khẳng định cùng split. Code hiện tại ưu tiên canonical manifest hoặc dùng generator riêng cho split; không gán cơ chế hiện tại cho mọi run cũ. Các comment khẳng định “REAL split” hay “guaranteed” trong script tái dựng là lời mô tả của script, không thay bằng chứng lịch sử.

## 7. Biến được giữ chung và giới hạn so sánh

| Nhóm yếu tố | Đã xác minh | Hệ quả cho cách viết paper |
|---|---|---|
| Backbone của ba BanhmiTTS | Cùng hparams chính và schema `enc_p/enc_q/flow/dp` | Có thể viết “shared backbone architecture”; không viết “identical weights”. |
| Thiết kế decoder | Baseline dense ResBlock2; MRF ba nhánh inverted; SEQ hai block nối tiếp | Có thể mô tả khác biệt cấu trúc chính xác từ code và checkpoint. |
| Activation/discriminator/loss | Baseline khác MRF/SEQ ở SnakeBeta và MRD | Baseline–MRF/SEQ chưa phải ablation chỉ thay residual topology. |
| Lịch clipping và ổn định số | Baseline có clip ở các phase sau; SEQ có log bỏ qua update không hữu hạn | Không gọi toàn bộ training recipe giống nhau. |
| Dữ liệu huấn luyện/validation lịch sử | **Đã xác định (§10):** baseline = SEQ = canonical; MRF dùng split khác, cố định qua ba phiên; train MRF trùng 11.930/12.500 câu (95,4%) với canonical. Byte dữ liệu/cache không đổi từ 28/07. | Baseline–SEQ cùng dữ liệu train. MRF–SEQ **không** cùng split: viết rõ là khác partition ngẫu nhiên cùng kích thước; so sánh chất lượng chéo phải dùng bộ không model nào đã thấy. |
| Piper đối chứng | Khác flow, duration discriminator, precision, batch size, epoch budget, cap độ dài và checkpoint selection | Dùng làm đối chứng cấp hệ thống/checkpoint công bố, không coi là một nhánh ablation nội bộ. |
| Nguồn code tại thời điểm run | WSL BanhmiTTS không có Git; có snapshot byte hiện tại và Git HEAD của repo Windows trong Q01. **Bổ sung H:** dòng thời gian mọi lần sửa/sync code qua các phiên làm việc (§10.4). | Không tự gán commit Windows cho run Linux hoặc khẳng định source bất biến toàn lịch sử. Có thể nói: giữa các lần resume của cùng một model, không có thay đổi code được ghi nhận nào ảnh hưởng tham số hay split. |
| Độ lặp lại qua các lần train | Chưa có bộ nhiều seed độc lập được xác minh cho từng cấu hình | Không dùng p-value trên nhiều câu để thay đánh giá độ biến thiên qua các lần train. |

## 8. Phần còn thiếu và việc tiếp tục

| Còn thiếu | Cần bằng chứng nào | Trạng thái sau bổ sung §10 |
|---|---|---|
| Train/val/test IDs thực sự dùng ở từng phase baseline/MRF, và hash split khi SEQ train/resume | Manifest hoặc snapshot/log có ID/hash được ghi tại thời điểm chạy; không chỉ chạy lại loader hiện tại. | **Đã đóng.** Log TensorBoard ghi trong lúc train neo cả chín phiên; MRF có manifest đầy đủ đã xác thực; hash canonical khi SEQ chạy = hash hiện tại (F). §10.1–10.3. |
| Split/history gốc của Piper | Manifest/log của tác giả hoặc hồ sơ đủ tương đương. Nếu không có, giữ giới hạn công khai. | **Không khôi phục được; đã trung hòa cho đánh giá.** Bộ Harvard-720 không trùng câu nào với 13.100 câu LJSpeech (§10.5). Giữ trong limitations. |
| Code/commit và thay đổi recipe tại từng giai đoạn | Snapshot/source hash hoặc lịch sử thay đổi gắn với run. | **Đóng một phần (H + L).** Có danh sách mọi lần sửa/sync code qua các phiên làm việc; giữa các phiên resume không có thay đổi ảnh hưởng tham số hoặc RNG lúc dựng model (§10.4). Không có source hash cho từng phiên; chỉnh sửa thủ công ngoài transcript không loại trừ được. |
| Hash checkpoint trung gian dùng khi resume | Bản file còn giữ đúng thời điểm hoặc hash đã ghi trong log. | **Không khôi phục được.** `best-epoch=89`, `best-epoch=870` đã bị xóa (tìm toàn hệ thống không thấy); các `last.ckpt` lúc resume đã bị ghi đè. Thay bằng bằng chứng liên tục (§10.4). |
| Nguồn MRF ONNX, hồ sơ export/calibration SEQ | Liên kết checkpoint → export → PTQ có bằng chứng. | Q05/Q06; Q03 không đóng các mục này. |

**Không mặc định yêu cầu train lại.** Hồ sơ này xác định rõ phần đã kiểm soát và phần chưa kiểm soát để Q02 chọn mức kết luận phù hợp, Q04 khóa đánh giá và Q10 quyết định có cần ablation bổ sung hay không. Q02 vẫn chưa chốt.

## 9. File bằng chứng và tái kiểm tra

- [Q03_EVIDENCE.json](evidence/q03_2026-10-04/Q03_EVIDENCE.json): hparams, callback, optimizer/scheduler, state schema, chín phiên train, trích log/code và kiểm manifest.
- [FINAL_RUN_CALLBACKS.json](evidence/q03_2026-10-04/FINAL_RUN_CALLBACKS.json): metadata/hash của ba `last.ckpt` quan sát thêm trong Q03.
- [audit_q03.py](evidence/q03_2026-10-04/audit_q03.py): quy trình đối chiếu từ gói Q01, không chạy model.
- [inspect_last_checkpoints.py](evidence/q03_2026-10-04/inspect_last_checkpoints.py): đọc checkpoint cuối run hiện có, không sửa archive Q01.
- [Báo cáo Q01](evidence/q01_2026-10-04/BAO_CAO_Q01.md): vị trí raw source/checkpoint và checksum gốc.
- [Gói bổ sung q03_bosung_2026-10-04](evidence/q03_bosung_2026-10-04/SHA256SUMS): bằng chứng cho §10, có checksum.

Q03 được hoàn tất ở mức **bảng cấu hình và hồ sơ lịch sử có nguồn, kèm công khai các biến chưa xác minh**. Không chuyển các mục thiếu bằng chứng thành tuyên bố đã xác nhận.

## 10. Bổ sung 04/10/2026: đóng các mục còn thiếu

Phần này dùng ba nguồn mà lượt Q03 đầu chưa đọc: file TensorBoard event của chín phiên (**T**), mốc thời gian kernel của manifest/cache (**F**) và transcript các phiên làm việc (**H**). Chỉ có **một** lần dựng model (không train, không inference) để tái dựng split MRF. Kết quả tái dựng chỉ được chấp nhận vì khớp với hai mốc ghi từ trước; nếu không khớp sẽ bị loại.

### 10.1. Baseline: split thực tế là canonical, không đổi qua ba phiên

`VitsModel._log_audio_samples` tổng hợp `Subset(val_dataset, range(5))` mỗi lần validation và dùng **văn bản câu** làm tag (`tag = utt.text`, kế thừa Piper). Tag sequence trong event file vì vậy là bản ghi đương thời của `val[0..4]` theo đúng thứ tự.

| Phiên | Số lần log validation | Thời gian log (UTC) | Chuỗi năm câu val đầu |
|---|---:|---|---|
| `version_0` | 695 | 26/08 17:44 → 27/08 01:31 | Một chuỗi duy nhất = canonical `val[0..4]` |
| `version_1` | 5.469 | 27/08 03:59 → 29/08 15:36 | Cùng chuỗi |
| `version_2` | 4.405 | 31/08 21:08 → 02/09 21:31 | Cùng chuỗi |

Mỗi câu ánh xạ tới đúng một ID trong `dataset.jsonl`. Split cũ được sinh bởi **một hoán vị** (`random_split` không generator). Năm vị trí đầu của val trùng đúng thứ tự thì hai hoán vị trùng nhau; xác suất trùng ngẫu nhiên giữa hai hoán vị độc lập khoảng (1/13.100)⁵. Kết luận: `canonical_split.json` tái hiện đúng split baseline đã train ở cả ba phiên.

### 10.2. MRF: split khác canonical, cố định qua ba phiên, đã có manifest xác thực

Ba phiên MRF (`version_0` 10/09 18:42 → 12/09 14:55, `version_1` 12/09 21:03 → 14/09 16:42, `version_2` 16/09 03:22 → 17/09 23:06 UTC) mỗi phiên 3.502 lần log, **cùng một chuỗi** năm câu val đầu. Cả năm câu đều thuộc **train** của canonical.

Tái dựng theo thủ tục code trước 19/09 (`manual_seed(1234)` → dựng `VitsModel` theo hparams checkpoint 1386 → `random_split` theo RNG chung) cho kết quả:

| Kiểm tra | Kết quả |
|---|---|
| `val[0..4]` khớp tag TensorBoard, đúng thứ tự | **Đúng** |
| `test` khớp `eval_true_testset_500_mrf.json` (tạo 15/09 22:34 UTC bằng code lúc đó), đúng thứ tự | **Đúng** |
| Kích thước 12.500 / 100 / 500, rời nhau, phủ đủ 13.100 | **Đúng** |
| Train MRF ∩ train canonical | 11.930 / 12.500 (95,4%) |
| Canonical test nằm trong train / val / test của MRF | 473 / 6 / 21 |
| SHA-256 của split (JSON sắp xếp khóa) | `f002d251b9a1be866d876da12bbac987651c7d12c39e0773d83369d7e38d4d69` |

Hệ quả: MRF **không thể** chấm trên LJSpeech-500 canonical (473 câu đã train). Mọi so sánh chất lượng MRF với baseline/SEQ trên hai bộ 500 câu khác nhau trước đây không phải phép so sánh cùng câu.

### 10.3. SEQ: nội dung split khi train bằng đúng hash hiện tại

| File | Birth (UTC) | Ctime (UTC) | Mtime (UTC) |
|---|---|---|---|
| `canonical_split.json` | 19/09 21:55:06 | 19/09 21:55:06 | 19/09 21:55:06 |
| `dataset.jsonl` | 28/07 13:43:07 | 28/07 13:43:07 | 28/07 13:42:46 |
| 26.200 file cache `.pt`/`.spec.pt` | — | 28/07 13:43 → 13:44 | — |

Birth và ctime do kernel đặt, không chỉnh lại được bằng `touch`/`cp -p`; xóa rồi tạo lại sẽ đổi birth. Vì cả ba mốc đều trước phiên SEQ đầu (23/09 16:56 UTC), mọi phiên SEQ đã đọc đúng nội dung có hash hiện tại. Log ghi đường dẫn tương đối dưới `/home/capstone/BanhmiTTS`; bản `canonical_split.json` duy nhất khác trên máy là bản sao trong archive Q01. TensorBoard ba phiên SEQ ghi đúng canonical `val[0..4]`.

Cache âm thanh/spectrogram và `dataset.jsonl` không đổi từ 28/07, trước run baseline đầu tiên: **byte dữ liệu train giống nhau cho mọi run BanhmiTTS**.

### 10.4. Code giữa các phiên và các checkpoint resume

Dòng thời gian từ transcript (**H**), chỉ lấy lệnh khởi chạy và lần sửa/sync code: [TRANSCRIPT_TIMELINE_TRAINING_WINDOWS.txt](evidence/q03_bosung_2026-10-04/TRANSCRIPT_TIMELINE_TRAINING_WINDOWS.txt).

| Khoảng | Thay đổi code được ghi nhận | Ảnh hưởng tham số / RNG lúc dựng model |
|---|---|---|
| Baseline v0 → v1 (26/08 17:44 → 27/08 03:59) | Không có | — |
| Baseline v1 → v2 (→ 31/08 21:08) | `flows.py`: hằng `_EXP_CLAMP_MAX` 30 → 10; `synthesizer.py`: thêm `logw.clamp(max=10)` trong `infer()` | Không tạo tham số, không rút số ngẫu nhiên. Có thể đổi động học số học trong `dp` sau epoch 870. |
| MRF v0 → v1 → v2 (10/09 18:42 → 16/09 03:22) | Chỉ sync `export_onnx.py` (14/09), không dùng khi train | Không |
| SEQ v0 → v1 → v2 (23/09 16:56 → 29/09 15:33) | Không có | — |
| Thay split sang generator cố định/canonical | 19/09 21:53 UTC | Sau toàn bộ phiên baseline/MRF, trước SEQ |

Đã tìm thêm các lệnh sửa trực tiếp trên WSL (`sed -i`, `tee`, ghi đè `.py`) trong các khoảng trên: không có. Chỉnh sửa thủ công ngoài các phiên làm việc không loại trừ được.

Checkpoint dùng để resume (`best-epoch=89`, `best-epoch=870` của baseline; `last.ckpt` tại thời điểm resume của MRF/SEQ) đã bị xóa hoặc ghi đè; **hash không khôi phục được**. Bằng chứng thay thế cho tính liên tục: log `Restored all states` (nạp state dict đầy đủ, nên kiến trúc không đổi), chuỗi validation không đổi qua phiên (§10.1–10.3) và danh sách thay đổi code ở bảng trên.

### 10.5. Piper và hệ quả cho đánh giá

Split của Piper vẫn không khôi phục được. Để đánh giá không phụ thuộc split, đã chấm cả bốn model trên **Harvard-720**. Kiểm tra trùng với toàn bộ 13.100 câu LJSpeech cho 0 câu trùng nguyên văn và 0 câu chung bất kỳ cụm 6 từ nào. Như vậy không model nào (baseline, MRF, SEQ, Piper) từng thấy bộ này khi train. Kết quả Harvard thuộc phạm vi Q04/Q09, không ghi lại ở đây.

### 10.6. Cách viết trong paper sau bổ sung

- Baseline và SEQ train trên **cùng** partition 12.500/100/500; MRF trên một partition ngẫu nhiên khác cùng kích thước (trùng 95,4% câu train). Dữ liệu và tiền xử lý giống hệt nhau ở mức byte.
- So sánh chất lượng giữa MRF và hai model còn lại chỉ dùng bộ câu không model nào đã thấy.
- Vẫn giữ: không có source hash từng phiên; baseline đổi clamp trong `dp` từ epoch 870 và bật gradient clipping; checkpoint resume không còn để kiểm hash.
