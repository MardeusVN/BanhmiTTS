#!/bin/bash
# Strictly sequential: one model at a time, synth then score, never overlapping.
set -e
S=/home/capstone/scripts/harvard
PY=/home/capstone/env/bin/python
PIPER_PY=/home/capstone/piper_env/bin/python
cd /home/capstone/BanhmiTTS

$PY $S/synth_banhmi.py baseline "/home/capstone/baseline_v2_noclip/checkpoints/best-epoch=1489-val_loss_mel=19.7882.ckpt"
$PY $S/score.py baseline
$PY $S/synth_banhmi.py mrf "/home/capstone/mrf_111_run_500ep/checkpoints/best-epoch=1386-val_loss_mel=18.7681.ckpt"
$PY $S/score.py mrf
$PY $S/synth_banhmi.py seq "/home/capstone/seq111_final/checkpoints/best-epoch=1442-val_loss_mel=19.0136.ckpt"
$PY $S/score.py seq
$PIPER_PY $S/synth_piper.py
$PY $S/score.py piper
echo ALL_DONE
