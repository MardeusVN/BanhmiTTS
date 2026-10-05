# Original outputs of parameter/FLOP counting (transcript-recorded tool_result records)

## L23613 · 2026-09-10T08:44:25.064Z · first appearance of 1,107,968 (harness speed benchmark, expansion=1) · record sha256 `02a20b96d31a220b919d1b6ff91b54b8bf1ef24c7979f981f1a94aa0b988d714`

```text
expansion=1:    8.5 ms/call  params=1,107,968
expansion=2:   22.3 ms/call  params=1,198,016
expansion=4:   37.8 ms/call  params=1,378,112
expansion=6:   63.2 ms/call  params=1,558,208
baseline (resblock=2):   24.7 ms/call  params=1,662,976
```

## L28740 · 2026-09-19T16:40:07.850Z · dec-only export/bench script output: MRF dec params 1,154,560 · record sha256 `578499c054b7f192df7c352f43b6a2b23dc0eb255046018f2580324c3103d3fd`

```text
  WeightNorm.apply(module, name, dim)
/tmp/export_and_bench_dec_only.py:36: DeprecationWarning: You are using the legacy TorchScript-based ONNX export. Starting in PyTorch 2.9, the new torch.export-based ONNX exporter has become the default. Learn more about the new export logic: https://docs.pytorch.org/docs/stable/onnx_export.html. For exporting control flow: https://pytorch.org/tutorials/beginner/onnx/export_control_flow_model_to_onnx_tutorial.html
  torch.onnx.export(
=== Baseline dec (resblock=2, dense conv) (params=1,662,976) ===
  PyTorch (1 thread):        15.99 ms
  ONNX Runtime (1 thread):   14.65 ms
  ONNX Runtime (2 threads):  8.66 ms

=== MRF dec (resblock=mrf, depthwise-separable) (params=1,154,560) ===
  PyTorch (1 thread):        9.72 ms
  ONNX Runtime (1 thread):   11.64 ms
  ONNX Runtime (2 threads):  8.70 ms

=== So sanh truc tiep ===
  pytorch_1thread_ms          : baseline=  15.99ms  MRF=   9.72ms  -> MRF nhanh hon (39.2%)
  onnxruntime_1thread_ms      : baseline=  14.65ms  MRF=  11.64ms  -> MRF nhanh hon (20.5%)
  onnxruntime_2thread_ms      : baseline=   8.66ms  MRF=   8.70ms  -> baseline nhanh hon (0.5%)
```

## L28903 · 2026-09-19T21:15:09.303Z · /tmp/count_flops.py output: baseline 3.9016, MRF 1.2306 GFLOPs/s · record sha256 `521bb6792bb1979cdc0a14e9fc09619ce5c52bc978c357e6d35244a0236242a8`

```text
  WeightNorm.apply(module, name, dim)
=== Baseline (resblock=2) (params=1,662,976) ===
  T=86 latent frames (~1.00s audio)
  MACs: 1.9508 GMACs
  FLOPs: 3.9016 GFLOPs / second of audio

=== MRF (resblock=mrf, expansion=1,1,1) (params=1,154,560) ===
  T=86 latent frames (~1.00s audio)
  MACs: 0.6153 GMACs
  FLOPs: 1.2306 GFLOPs / second of audio

=== So sanh ===
  Params: baseline=1,662,976  MRF=1,154,560  (MRF nhe hon 30.6%)
  GFLOPs/s: baseline=3.9016  MRF=1.2306  (MRF it hon 68.5%)
```

## L32267 · 2026-09-30T17:50:49.257Z · /tmp/count_flops_seq.py output: adds SEQ 0.9846 GFLOPs/s · record sha256 `d9d139a24a04bf6fa9aee64ca9384fba15ca770bff764d0f5e42a56338b1c182`

```text
  WeightNorm.apply(module, name, dim)
=== Baseline (resblock=2) (params=1,662,976) ===
  T=86 latent frames (~1.00s audio)
  MACs: 1.9508 GMACs
  FLOPs: 3.9016 GFLOPs / second of audio

=== MRF (resblock=mrf, expansion=1,1,1) (params=1,154,560) ===
  T=86 latent frames (~1.00s audio)
  MACs: 0.6153 GMACs
  FLOPs: 1.2306 GFLOPs / second of audio

=== So sanh ===
  Params: baseline=1,662,976  MRF=1,154,560  (MRF nhe hon 30.6%)
  GFLOPs/s: baseline=3.9016  MRF=1.2306  (MRF it hon 68.5%)

=== SEQ (resblock=mb, expansion=1,1,1) (params=1,107,968) ===
  T=86 latent frames (~1.00s audio)
  MACs: 0.4923 GMACs
  FLOPs: 0.9846 GFLOPs / second of audio

=== So sanh 3 model ===
  Params: baseline=1,662,976  MRF=1,154,560  SEQ=1,107,968
  SEQ nhe hon baseline: 33.4%
  SEQ nhe hon MRF:      4.0%
  GFLOPs/s: baseline=3.9016  MRF=1.2306  SEQ=0.9846
  SEQ it FLOPs hon baseline: 74.8%
  SEQ it FLOPs hon MRF:      20.0%
  Baseline size (FP32, 4B/param): 6.34 MB
  MRF size (FP32, 4B/param): 4.40 MB
  SEQ size (FP32, 4B/param): 4.23 MB
```

## L33836 · 2026-10-03T20:33:22.353Z · /home/capstone/scripts/harvard/count_params.py output: per-module counts incl. 16,412,464 / 17,052,464 · record sha256 `c7fea1de83cb8c98fa1c99d889c7c14c9a87f98ffc969f98449c27a49035cf54`

```text
=== piper (806.7 MiB ckpt) ===
  model_d                  46,730,118
  model_g.dec               1,662,976
  model_g.dp                1,317,168
  model_g.emb_g                     0
  model_g.enc_p             6,341,760
  model_g.enc_q             7,225,920
  model_g.flow              7,090,560
  generator total          23,638,384
  inference (no enc_q)     16,412,464  -> FP32 62.61 MiB
  decoder only              1,662,976  -> FP32 6.34 MiB
  discriminators           46,730,118  {'model_d': 46730118}

=== baseline (826.9 MiB ckpt) ===
  model_d                  46,730,118
  model_d_dur                 555,841
  model_g.dec               1,662,976
  model_g.dp                1,317,168
  model_g.emb_g                     0
  model_g.enc_p             6,341,760
  model_g.enc_q             7,225,920
  model_g.flow              8,285,568
  generator total          24,833,392
  inference (no enc_q)     17,607,472  -> FP32 67.17 MiB
  decoder only              1,662,976  -> FP32 6.34 MiB
  discriminators           47,285,959  {'model_d': 46730118, 'model_d_dur': 555841}

=== mrf (824.4 MiB ckpt) ===
  model_d                  46,730,118
  model_d_dur                 555,841
  model_d_mrd                 282,459
  model_g.dec               1,154,560
  model_g.dp                1,317,168
  model_g.emb_g                     0
  model_g.enc_p             6,341,760
  model_g.enc_q             7,225,920
  model_g.flow              8,285,568
  generator total          24,324,976
  inference (no enc_q)     17,099,056  -> FP32 65.23 MiB
  decoder only              1,154,560  -> FP32 4.40 MiB
  discriminators           47,568,418  {'model_d': 46730118, 'model_d_mrd': 282459, 'model_d_dur': 555841}

=== seq (823.8 MiB ckpt) ===
  model_d                  46,730,118
  model_d_dur                 555,841
  model_d_mrd                 282,459
  model_g.dec               1,107,968
  model_g.dp                1,317,168
  model_g.emb_g                     0
  model_g.enc_p             6,341,760
  model_g.enc_q             7,225,920
  model_g.flow              8,285,568
  generator total          24,278,384
  inference (no enc_q)     17,052,464  -> FP32 65.05 MiB
  decoder only              1,107,968  -> FP32 4.23 MiB
  discriminators           47,568,418  {'model_d': 46730118, 'model_d_mrd': 282459, 'model_d_dur': 555841}
```
