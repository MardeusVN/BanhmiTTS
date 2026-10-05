# MRF (X,X,1) generator micro-benchmark — verbatim tool output (transcript-recorded, level H)

Session e735f766, JSONL line 24550, timestamp 2026-09-10T18:04:26.560Z, record sha256 `3783efaefd17a17f4b0c496cefa31d9decf44021053332daf87e0b85ee5e702b`.
Source of the speed table in the author's document 'MRF_1_1_1_vs_HiFiGAN_baseline (2).docx' §4.2.
Condition: harness generators (513-channel proxy input), CPU, measured while the mbconv_441_run_100ep training was running (2026-09-10 ~09:19Z-18:17Z) -> resource contention; not a controlled benchmark.

## Command
```bash
wsl -e bash -lc "cp '/mnt/c/Users/duyng/AppData/Local/Temp/claude/c--Users-duyng-OneDrive-Documents-Repository-FPT-Graduation-Project/e735f766-5eed-4505-86cd-77ec3a53ef24/scratchpad/bench_mrf_mt.py' /tmp/bench_mrf_mt.py && /home/capstone/env/bin/python /tmp/bench_mrf_mt.py" 2>&1 | grep -v -i 'pkg_resources\|weight_norm\|FutureWarning\|UserWarning'
```

## Output
```text
WeightNorm.apply(module, name, dim)

=== threads=1 ===
hifigan                          params= 2,240,000    24.29 ms/call
hifigan_inverted_mrf_111         params= 1,732,256    14.00 ms/call
hifigan_inverted_mrf_221         params= 1,862,624    16.23 ms/call
hifigan_inverted_mrf_441         params= 2,123,360    30.58 ms/call
hifigan_inverted_mrf_661         params= 2,384,096    41.40 ms/call

=== threads=12 ===
hifigan                          params= 2,240,000    19.94 ms/call
hifigan_inverted_mrf_111         params= 1,732,256    17.30 ms/call
hifigan_inverted_mrf_221         params= 1,862,624    20.84 ms/call
hifigan_inverted_mrf_441         params= 2,123,360    19.53 ms/call
hifigan_inverted_mrf_661         params= 2,384,096    20.06 ms/call
```
