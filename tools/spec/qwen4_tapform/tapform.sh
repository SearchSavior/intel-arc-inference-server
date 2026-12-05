#!/usr/bin/env bash
# DFlash 2 tap forms: the forced fp32 pass with every row recorded (card 0), then the offline acceptance (CPU)
set -u
T=$HOME/b70/trees/qwen4-quality; A=$HOME/b70/oracle-out/qwen4/a4-35b; R=$HOME/b70/oracle-out/qwen4/tapform; PY=$HOME/auto-round/.venv/bin/python
TE=$(ls -d ~/b70/quant/qwen4-35b-a3b-tuned-current/export/*-w4g64)
DR=$(ls -d ~/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/*)
export HF_HUB_OFFLINE=1 B70_DATA=$HOME/b70 PYTHONUNBUFFERED=1
cd $T || exit 2
while pgrep -f hc8-forced.sh > /dev/null || pgrep -f hc8-gate.sh > /dev/null; do sleep 30; done
tools/gpu_lock.sh card 0 -- $PY -P tools/oracle/qwen4exp_ref.py forced $TE --device xpu --dtype fp32 --ple int8:$TE/ple-int8 \
  --max-prompt 131072 --dir $R/forced --out $R/f32 > $R/forced.log 2>&1 || { echo "forced FAILED"; tail -5 $R/forced.log; exit 1; }
echo "$(date +%T) forced done"
OMP_NUM_THREADS=22 flock /tmp/b70-cpu-model.lock $PY -P ~/b70/scratch/tapform.py $T $TE $DR $R/f32 $A/forced code-cli prose-essay t6_usage-step t6_usage-openai
echo TAPFORM DONE
