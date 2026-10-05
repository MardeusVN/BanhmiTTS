#!/bin/bash
cd /home/capstone/BanhmiTTS
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
export PYTHONPATH=/home/capstone/BanhmiTTS

cat > /home/capstone/env/lib/python3.10/site-packages/sitecustomize.py <<'EOF'
import pathlib
import torch
torch.serialization.add_safe_globals([pathlib.PosixPath])

import pytorch_lightning.core.optimizer as _pl_optimizer
_pl_optimizer._validate_scheduler_api = lambda *a, **k: None
EOF

RUN_DIR=/home/capstone/baseline_v2_noclip
CKPT="$RUN_DIR/checkpoints/best-epoch=89-val_loss_mel=22.4389.ckpt"

setsid /home/capstone/env/bin/python -m banhmi_train.train \
    --dataset-dir training_output/ljspeech/medium \
    --config configs/default.yaml \
    --batch-size 16 \
    --num-workers 8 \
    --accelerator gpu \
    --devices 2 \
    --strategy ddp \
    --precision bf16 \
    --max_epochs 1500 \
    --checkpoint-epochs 1 \
    --gradient_clip_val 1.0 \
    --resume_from_checkpoint "$CKPT" \
    --default_root_dir "$RUN_DIR" \
    < /dev/null >> "$RUN_DIR/train.log" 2>&1 &
BGPID=$!
echo "bg_pid: $BGPID" > /home/capstone/scripts/resume_baseline_v2_withclip_diag.txt
disown -a
sleep 10
{
  ps -p "$BGPID" -o pid,stat,cmd 2>&1
  echo "---ckpt used---"
  ls -la "$CKPT"
  echo "---log tail---"
  tail -30 "$RUN_DIR/train.log"
} >> /home/capstone/scripts/resume_baseline_v2_withclip_diag.txt 2>&1
