#!/usr/bin/env bash
# One command: Qwen/Qwen4-35B-A3B (bf16, 113.6 GB, 33 shards) -> our int4 g64 symmetric GPTQ export, on the GPU machine
# (BITS=8: the int8 g64 one, W8A16).
#
#   tools/quantize/quantize_qwen4.sh dry-run [--calib]   every input checked, nothing quantised, no card (seconds;
#                                                        --calib also packs the calibration rows, ~1 min of CPU)
#   tools/quantize/quantize_qwen4.sh start rtn|tuned     start (or resume) a run, detached
#   tools/quantize/quantize_qwen4.sh status rtn|tuned    stages done, blocks, RAM, disk, the result
#   tools/quantize/quantize_qwen4.sh stop rtn|tuned      stop the run (TERM to its process group); start resumes
#   tools/quantize/quantize_qwen4.sh run rtn|tuned [--only S | --from S]   the stages in the foreground (what start runs)
#
# The two runs (each its own OUT, QUANT_ROOT/Qwen4-35B-A3B-W4A16-g64[-RTN]-<date>, and `current` link):
#   rtn    round to nearest, int4 g64, no calibration data (autoround_run.py --plain-rtn): the first export the engine
#          and the judge read, minutes of card time
# BITS=8 (default 4): W8A16 - every linear quantised above int8 g64 symmetric (the MTP head's routed experts too), the
#          same layers bf16, the config's bits 8; its own OUT (QUANT_ROOT/Qwen4-35B-A3B-W8A16-g64[-RTN]-<date>) and
#          `current` link (qwen4-35b-a3b-w8-<run>-current). The engine has no 8-bit kernels yet: it cannot load this.
#          Export 60.7 GB: 39.9 GB of weights (the int4 RTN export's tensors with qweight / qzeros doubled) + 20.8 GB
#          of ple-int8/; 102 GB until `drop`. rtn at BITS=8 expected near the int4 RTN's 19 min of one card and 78 GiB
#          peak RSS (the same blocks read and written, twice the packed bytes)
#   tuned  AutoRound sign-SGD, ITERS (200) on NSAMPLES (128) x SEQLEN (2048) rows of nvidia/OpenCodeInstruct through the
#          model's own chat encoder (the model is for agentic coding), batch BATCH (8): ~0.8 G routed weights a block,
#          40 blocks, one card for its whole length. The tokenizer is the checkpoint's tokenizer-compat/ (the rendered
#          turns and their ids equal the checkpoint's own tiktoken encoder's; autoround_run.py --tokenizer-subfolder)
#
# Stages (a finished stage leaves $OUT/.done-<stage>; a rerun skips it):
#   quant  tools/quantize/qwen4exp/autoround_run.py: W4A16, group 64, symmetric, format auto_round:auto_gptq, low CPU
#          memory (the fused-MoE original is read one block at a time from the 8 TB disk), low GPU memory, on card CARD
#          under its lock and a RAM_CAP_GB memory cap. Quantised: the routed experts (exported per expert), the shared
#          experts, QSA q/k/v/o, GDN qkv / z / out; the MTP head's routed experts RTN int4 g64 at export. Kept bf16: the
#          routers, hyper-connections, shared_expert_gate, GDN in_proj_a / b, the QSA indexer, the PLE layer, norms,
#          the embedding, lm_head (the engine builds its int8 head at load), the vision tower, the MTP head's attention
#          and shared expert. Per-block resume (AR_RESUME_DIR=$OUT/resume). The PLE table (41 GB bf16) is streamed once
#          into a raw file in PLE_DIR (NVMe) and read by mmap. Stall watch: the tuning process runs in its own session
#          ($OUT/quant.pid); when the run's log has not been written for STALL_MIN (40) minutes while it lives (a block
#          takes 15-19 min; 2026-12-04 a copy-engine timeout on the card left it spinning at 100 % CPU, no I/O, for
#          7.5 h), the run writes "QWEN4 QUANT: STALLED at <block> ..." with the kernel's xe reset / timeout / wedged
#          lines, TERMs then KILLs its process group (the card lock goes with it) and runs the stage again, which
#          resumes from the saved blocks - at most RESTARTS (3) times, then "QWEN4 QUANT: FAIL ..."
#   scales every int4 group scale f16 (qwen4exp/scales_f16.py; RTN writes the dense rows' scales bf16)
#   bf16   every tensor not quantised is bitwise the source's (qwen4exp/bf16_same.py)
#   files  the snapshot's tokenizer, processor and remote-code files beside the weights (tiktoken.model,
#          tokenization_qwen4.py, encoding_qwen4.py, tokenizer_config.json, tokenizer-compat/, ...: the original's
#          over AutoRound's copies; config.json, generation_config.json and an existing README.md stay); AutoRound's
#          top-level tokenizer.json and chat_template.jinja (tokenizer-compat's) stay beside them
#   ple    the n-gram (PLE) table (layer 2, 128 bf16 shards, 41.0 GB) to the int8 form the engine reads, written
#          into the export as ple-int8/ the way the Flash-Next export ships it (qwen4exp/ple_int8.py, its default bf16
#          scales: per row s = max|w| / 127, q = rne(w / s); no calibration; 20.5 GB + 0.3 GB of scales). The engine
#          reads only this table (f32 scales are refused under --n-gram-location ssd; the bf16 shards are skipped)
#   drop   the 41 GB of bf16 n-gram shards leave the export once ple-int8/ is written (qwen4exp/drop_ngram_bf16.py):
#          byte copies of the source's that the engine never reads; whole-shard files move to ../ngram-bf16-dropped/
#   check  tools/quantize/check_gptq_export.py --source (every linear of the source packed or declared bf16, the
#          vision tower not counted, lm_head kept); provenance appended to the export's README.md; the last line is
#          "QWEN4 QUANT: OK <export>" or "QWEN4 QUANT: FAIL ..." (also in $OUT/RESULT)
#
# Disks: the source on the 8 TB disk (HF_HUB, where `hf download --cache-dir ~/b70/hdd/hf-hub` puts it); the export on
# QUANT_ROOT ($B70_DATA/hdd/quant: ~41 GB export with its 20.8 GB ple-int8/ (79 GB until `drop`) + resume/ ~17 GB for tuned); PLE_DIR on the NVMe
# (41 GB while `quant` runs; move it to $B70_DATA/trash afterwards). Guards (`start`): the dry run passes,
# MemAvailable >= RAM_MIN_GB (64), QUANT_ROOT >= DISK_MIN_GB (150) free, PLE_DIR's disk >= 45 GB free (or holds the
# file); AutoRound runs in a systemd scope capped at RAM_CAP_GB (100) with no swap, so an overrun kills the run
# (resumable) instead of the machine. The card is taken through B70_CARD_RUN (default: tools/gpu_lock.sh card).
# A running run is registered in $B70_DATA/quant/.runs (one link per run kind to its OUT): status / stop / start find it
# whatever QUANT_ROOT says, and start refuses while any autoround_run.py process for MODEL is alive.
#
# Software: the venv VENVPY (~/auto-round/.venv: torch 2.14+xpu, transformers with the Qwen4 classes) with the latest
# AutoRound of our fork (tools/quantize/ar_latest.sh: branch AR_REF of AR_REPO, the hash recorded in $OUT/ar_commit and
# the export's README, built beside the venv by ar_pin.sh). Nothing is installed into the venv.
#
# Overridables (environment): MODEL (Qwen/Qwen4-35B-A3B or a snapshot dir), HF_HUB ($B70_DATA/hdd/hf-hub),
# QUANT_ROOT, OUT, PLE_DIR ($B70_DATA/scratch/qwen4-35b-a3b-ple), CARD (1), BITS (4), ITERS, NSAMPLES, SEQLEN, BATCH,
# GRAD_ACCUM (1), RAM_CAP_GB, RAM_MIN_GB, DISK_MIN_GB, VENVPY, AR_REPO, AR_REF, AR_COMMIT,
# LOGDIR ($B70_DATA/logs/qwen4-quant), B70_CARD_RUN, STALL_MIN, RESTARTS; QUANT_STAGE_CMD (tests only: a command run
# in place of the card-locked AutoRound call, to check the stall watch without a card).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"         # tools/
Q="$HERE/quantize/qwen4exp"
SELF="$HERE/quantize/quantize_qwen4.sh"
: "${B70_DATA:?set B70_DATA, the data root}"
MODEL="${MODEL:-Qwen/Qwen4-35B-A3B}"
HF_HUB="${HF_HUB:-$B70_DATA/hdd/hf-hub}"
QUANT_ROOT="${QUANT_ROOT:-$B70_DATA/hdd/quant}"
LOGDIR="${LOGDIR:-$B70_DATA/logs/qwen4-quant}"
PLE_DIR="${PLE_DIR:-$B70_DATA/scratch/qwen4-35b-a3b-ple}"
CARD="${CARD:-1}"
ITERS="${ITERS:-200}"
NSAMPLES="${NSAMPLES:-128}"
SEQLEN="${SEQLEN:-2048}"
BATCH="${BATCH:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
RAM_CAP_GB="${RAM_CAP_GB:-100}"
RAM_MIN_GB="${RAM_MIN_GB:-64}"
DISK_MIN_GB="${DISK_MIN_GB:-150}"
VENVPY="${VENVPY:-$HOME/auto-round/.venv/bin/python}"
DATASET="nvidia/OpenCodeInstruct:apply_chat_template"
BITS="${BITS:-4}"
STALL_MIN="${STALL_MIN:-40}"
RESTARTS="${RESTARTS:-3}"
RUNS="$B70_DATA/quant/.runs"
B70_CARD_RUN="${B70_CARD_RUN:-$HERE/gpu_lock.sh card}"
. "$HERE/quantize/ar_latest.sh"     # AR_COMMIT = the latest AutoRound (branch AR_REF of AR_REPO), see there
STAGES=(quant scales bf16 files ple drop check)

die() { echo "quantize_qwen4: $*" >&2; exit 2; }

kind() {       # kind rtn|tuned: sets KIND, RUN_NAME, CURRENT
  case "$BITS" in 4|8) ;; *) die "BITS=$BITS: 4 (W4A16) or 8 (W8A16)" ;; esac
  case "${1:-}" in
    rtn) RUN_NAME="Qwen4-35B-A3B-W${BITS}A16-g64-RTN" ;;
    tuned) RUN_NAME="Qwen4-35B-A3B-W${BITS}A16-g64" ;;
    *) die "say which run: rtn or tuned" ;;
  esac
  KIND=$1
  CURRENT="$QUANT_ROOT/qwen4-35b-a3b-$( [ "$BITS" = 8 ] && echo w8- || true)$KIND-current"
}

snapshot() {   # MODEL -> its snapshot directory (refs/main of its HF_HUB entry, or MODEL itself)
  if [ -f "$MODEL/config.json" ]; then echo "$MODEL"; return; fi
  local e="$HF_HUB/models--${MODEL//\//--}"
  [ -f "$e/refs/main" ] || die "$MODEL is not in $HF_HUB ($e has no refs/main)"
  echo "$e/snapshots/$(cat "$e/refs/main")"
}

env_py() {     # the latest AutoRound beside VENVPY (sets PKG)
  ar_resolve || exit 2
  [ -x "$VENVPY" ] || die "VENVPY=$VENVPY is not an executable python"
  local here_save="$PWD"
  . "$HERE/quantize/ar_pin.sh"      # cd /tmp (ar_pin's rule: no auto-round checkout as cwd)
  cd "$here_save"
  export PYTHONPATH="$PKG" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCHINDUCTOR_COMPILE_THREADS=4
}

mem_avail_gb() { awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo; }
disk_free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }

export_dir() { dirname "$(find "$OUT/export" -name config.json -printf '%d %p\n' 2>/dev/null | sort -n | head -1 | cut -d' ' -f2)"; }

stage_quant() {
  mkdir -p "$OUT/work" "$OUT/resume"
  # torch 2.15 + Triton 3.9 (XPU) fail compiling the backward of a block's per-expert tuning ("PassManager::run
  # failed" in make_ttgir, layer 0, the grouped form needing 108 GiB on the card): tuned eagerly.
  local extra=(--tokenizer-subfolder tokenizer-compat --no-torch-compile)
  [ "$KIND" = rtn ] && extra+=(--plain-rtn)
  # the card's lock, then a memory-capped scope (both exec the command: one process, the lock held by it)
  local cmd=($B70_CARD_RUN "$CARD" -- systemd-run --user --scope -q -p "MemoryMax=${RAM_CAP_GB}G" -p MemorySwapMax=0
    "$VENVPY" "$Q/autoround_run.py" --model "$SNAP" --out "$OUT/export" --iters "$ITERS" --nsamples "$NSAMPLES"
    --seqlen "$SEQLEN" --batch-size "$BATCH" --grad-accum "$GRAD_ACCUM" --ple-dir "$PLE_DIR" --dataset "$DATASET"
    --bits "$BITS" "${extra[@]}")
  [ -z "${QUANT_STAGE_CMD:-}" ] || cmd=($QUANT_STAGE_CMD)
  local log pid since age blk what try=0
  log=$(readlink -f "/proc/$$/fd/1" || true)
  [ -f "$log" ] || { echo "no stall watch: the run's output is not a file"; log=""; }
  while :; do
    since=$(date '+%F %T')
    AR_WORK_SPACE="$OUT/work" AR_RESUME_DIR="$OUT/resume" setsid "${cmd[@]}" &
    pid=$!; echo "$pid" > "$OUT/quant.pid"
    trap 'kill -TERM -- "-$pid" 2>/dev/null; exit 143' TERM INT    # stop / a kill of the run takes the tuning with it
    if [ -z "$log" ] || ! quant_stalled "$pid" "$log"; then
      local rc=0
      wait "$pid" || rc=$?
      trap - TERM INT
      return $rc
    fi
    age=$(( ($(date +%s) - $(stat -c %Y "$log")) / 60 ))
    blk=$(tr '\r' '\n' < "$log" | grep -oE '^Quantizing [^:]+:.*\| *[0-9]+/[0-9]+' | tail -1 |
          sed -E 's/^Quantizing ([^:]+):.*\| *([0-9]+\/[0-9]+)$/\1 (\2 done)/' || true)
    try=$((try + 1))
    if [ "$try" -le "$RESTARTS" ]; then what="restarting from the saved blocks (restart $try of $RESTARTS)"
    else what="not restarting: RESTARTS=$RESTARTS used"; fi
    echo "QWEN4 QUANT: STALLED at ${blk:-?} ($age min without a log line); $what"
    { journalctl -k -q --no-pager --since "$since" 2>/dev/null |
        grep -iE '\bxe\b.*(reset|timedout|wedged|CAT error)' | tail -8 | sed 's/^/  kernel: /'; } || true
    if ! quant_kill "$pid"; then
      echo "QWEN4 QUANT: FAIL - the stalled tuning process group $pid is still alive 10 min after KILL (its card lock" \
           "is held; a hung card?)"
      return 1
    fi
    trap - TERM INT
    wait "$pid" || true
    echo "  the tuning process group $pid is gone (its card lock with it) $(date -u +%FT%TZ)"
    [ "$try" -le "$RESTARTS" ] || {
      echo "QWEN4 QUANT: FAIL - the tuning stalled $try times; resume with: $SELF start $KIND"; return 1; }
  done
}

quant_stalled() {   # quant_stalled <pid> <log>: 0 when <pid> lives and <log> went STALL_MIN minutes unwritten, 1 once it exits
  while kill -0 "$1" 2>/dev/null; do
    [ $(( $(date +%s) - $(stat -c %Y "$2") )) -lt $((STALL_MIN * 60)) ] || return 0
    sleep 10
  done
  return 1
}

quant_kill() {      # quant_kill <pid>: TERM to its process group, KILL after 30 s; 1 if the group outlives KILL by 10 min
  local i
  kill -TERM -- "-$1" 2>/dev/null || return 0
  for i in $(seq 30); do kill -0 -- "-$1" 2>/dev/null || return 0; sleep 1; done
  echo "  still alive 30 s after TERM: KILL"
  kill -KILL -- "-$1" 2>/dev/null || return 0
  for i in $(seq 600); do kill -0 -- "-$1" 2>/dev/null || return 0; sleep 1; done
  return 1
}

stage_scales() { "$VENVPY" "$Q/scales_f16.py" "$(export_dir)"; }

stage_bf16() { "$VENVPY" "$Q/bf16_same.py" "$(export_dir)" "$SNAP"; }

stage_files() {
  local ex f; ex=$(export_dir)
  (cd "$SNAP" && find -L . -type f ! -name '*.safetensors' ! -name model.safetensors.index.json) | while read -r f; do
    f=${f#./}
    case "$f" in config.json|generation_config.json) continue ;; README.md) [ -e "$ex/$f" ] && continue ;; esac
    mkdir -p "$ex/$(dirname "$f")"; cp -L "$SNAP/$f" "$ex/$f"; echo "  copied $f"
  done
}

stage_ple() { local ex; ex=$(export_dir); "$VENVPY" "$Q/ple_int8.py" "$ex" "$ex/ple-int8"; }

stage_drop() { "$VENVPY" "$Q/drop_ngram_bf16.py" "$(export_dir)"; }

stage_check() {
  local ex; ex=$(export_dir)
  if ! "$VENVPY" "$HERE/quantize/check_gptq_export.py" "$ex" --bits "$BITS" --group 64 --lm-head keep --source "$SNAP" \
       --skip-prefix model.visual.; then
    echo "QWEN4 QUANT: FAIL - check_gptq_export.py refused $ex (the lines above say what)" | tee "$OUT/RESULT"
    return 1
  fi
  cat >> "$ex/README.md" <<EOF

## Quantisation provenance

- tool: auto-round at \`$AR_COMMIT\` (our fork, branch \`$AR_REF\`: intel/auto-round main \`$AR_BASE\` + the cached-OpenCodeInstruct commit; version string $("$VENVPY" -c 'import auto_round; print(auto_round.__version__)')), transformers $("$VENVPY" -c 'import transformers; print(transformers.__version__)')
- recipe: \`BITS=$BITS tools/quantize/quantize_qwen4.sh $KIND\` - W${BITS}A16, group 64, symmetric, format auto_round:auto_gptq,
  $( [ "$KIND" = rtn ] && echo "round to nearest (no calibration)" || echo "tuned: $ITERS iterations on $NSAMPLES x $SEQLEN rows of \`$DATASET\`, batch $BATCH");
  kept bf16: routers, hyper-connections, shared_expert_gate, GDN in_proj_a / in_proj_b, the QSA indexer, the PLE
  layer, norms, the embedding, \`lm_head\`, vision, the MTP head's attention and shared expert; the MTP head's routed
  experts RTN int$BITS g64; qwen4exp_recipe.json has the call
- source: \`$MODEL\` at \`$(basename "$SNAP")\`; made $(date -u +%Y-%m-%dT%H:%MZ)
- \`ple-int8/\`: the n-gram (PLE) table as int8 rows with bf16 scales (\`tools/quantize/qwen4exp/ple_int8.py\`), the form the engine reads; the bf16 table is not shipped (the source's own, \`$MODEL\`)
- checked by \`tools/quantize/check_gptq_export.py --bits $BITS --lm-head keep --source\`
EOF
  echo "QWEN4 QUANT: OK $ex" | tee "$OUT/RESULT"
}

run_stages() {
  local only="" from="" hit=0
  while [ $# -gt 0 ]; do
    case "$1" in
      --only) only=$2; shift 2 ;; --from) from=$2; shift 2 ;;
      *) die "run: unknown argument $1" ;;
    esac
  done
  [ -n "$OUT" ] || die "OUT is not set and $CURRENT does not exist - use start"
  SNAP=$(snapshot)
  env_py
  ar_run_guard "$OUT" || exit 2
  { [ -f "$OUT/run.pid" ] && kill -0 "$(cat "$OUT/run.pid")" 2>/dev/null; } || echo $$ > "$OUT/run.pid"
  mkdir -p "$RUNS"; ln -sfn "$OUT" "$RUNS/${CURRENT##*/}"
  echo "quantize_qwen4: $(date -u +%FT%TZ) $KIND BITS=$BITS MODEL=$MODEL ($SNAP) OUT=$OUT CARD=$CARD ITERS=$ITERS NSAMPLES=$NSAMPLES" \
       "SEQLEN=$SEQLEN BATCH=$BATCH GRAD_ACCUM=$GRAD_ACCUM auto-round $AR_COMMIT (base ${AR_BASE:0:8}, $AR_REF)"
  for s in "${STAGES[@]}"; do
    [ "$s" = "$from" ] && hit=1
    if [ -n "$only" ] && [ "$s" != "$only" ]; then continue; fi
    if [ -z "$only" ] && [ -n "$from" ] && [ $hit = 0 ]; then continue; fi
    if [ -z "$only$from" ] && [ -f "$OUT/.done-$s" ]; then echo "== $s: done $(cat "$OUT/.done-$s")"; continue; fi
    echo "== $s $(date -u +%FT%TZ)"
    "stage_$s"
    date -u +%FT%TZ > "$OUT/.done-$s"
  done
}

dry_run() {    # every input, no card, no quantisation; returns 1 if any check fails
  local snap ok=1 d m
  snap=$(snapshot); echo "snapshot: $snap"
  ar_resolve || exit 2
  echo "auto-round: $AR_COMMIT ($AR_REF, upstream base ${AR_BASE:0:8}); package $(
    [ -f "$HOME/.cache/auto-round-${AR_COMMIT:0:8}-plain-pkg/.ar_done" ] && echo built || echo 'built at the first run (seconds)')"
  [ -x "$VENVPY" ] || die "VENVPY=$VENVPY is not an executable python"
  echo "venv: $("$VENVPY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)')"
  m=$(mem_avail_gb); echo "RAM: MemAvailable $m GB (start needs $RAM_MIN_GB, the run is capped at $RAM_CAP_GB)"
  d=$(disk_free_gb "$(dirname "$QUANT_ROOT")"); echo "disk: $QUANT_ROOT's disk $d GB free (needs $DISK_MIN_GB)"
  [ "$d" -ge "$DISK_MIN_GB" ] || ok=0
  d=$(disk_free_gb "$(dirname "$PLE_DIR")"); echo "disk: $PLE_DIR's disk $d GB free (needs 45 for the PLE file)"
  [ "$d" -ge 45 ] || ok=0
  (cd /tmp && HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
     "$VENVPY" "$Q/dry_run_qwen4.py" "$snap" --nsamples "$NSAMPLES" --seqlen "$SEQLEN" "$@") || ok=0
  [ $ok = 1 ] && echo "QWEN4 DRY RUN: OK" || { echo "QWEN4 DRY RUN: FAIL (see the lines above)"; return 1; }
}

alive() { [ -f "$1/run.pid" ] && kill -0 "$(cat "$1/run.pid")" 2>/dev/null; }

resolve_out() {   # OUT, else the registered run of this kind while it runs (whatever QUANT_ROOT), else QUANT_ROOT's `current`
  [ -z "${OUT:-}" ] || return 0
  local reg; reg=$(readlink -f "$RUNS/${CURRENT##*/}" || true)
  if [ -n "$reg" ] && alive "$reg"; then
    OUT=$reg
    [ "$(dirname "$reg")" = "$(readlink -f "$QUANT_ROOT")" ] || echo "the running $KIND run is $OUT (not under QUANT_ROOT=$QUANT_ROOT)"
    return 0
  fi
  OUT=$( [ -L "$CURRENT" ] && readlink -f "$CURRENT" || true)
}

case "${1:-}" in
  dry-run)
    shift; dry_run "$@" ;;
  start)
    kind "${2:-}"
    resolve_out
    if [ -n "$OUT" ] && alive "$OUT"; then
      die "already running (pid $(cat "$OUT/run.pid"), $OUT) - see: $SELF status $KIND"
    fi
    p=$(pgrep -f -- "autoround_run\.py --model $(snapshot)( |\$)" | head -1 || true)
    if [ -n "$p" ]; then
      o=$(dirname "$(ps -o args= -p "$p" | sed -E 's/.* --out ([^ ]+).*/\1/')")
      die "a tuning process for $MODEL is alive (pid $p, run $o) - no second run beside it; see:" \
          "QUANT_ROOT=$(dirname "$o") $SELF status $KIND"
    fi
    mkdir -p "$QUANT_ROOT" "$LOGDIR"
    [ -z "$OUT" ] || [ ! -f "$OUT/.done-check" ] ||
      die "the run in $OUT is finished ($(cat "$OUT/RESULT")); for a new one: OUT=<new dir> $SELF start $KIND"
    dry_run || die "the dry run failed"
    [ -z "$OUT" ] || ar_run_guard "$OUT" || exit 2
    m=$(mem_avail_gb); [ "$m" -ge "$RAM_MIN_GB" ] || die "MemAvailable ${m} GB < RAM_MIN_GB $RAM_MIN_GB - something else is using the RAM"
    d=$(disk_free_gb "$QUANT_ROOT"); [ "$d" -ge "$DISK_MIN_GB" ] || die "$QUANT_ROOT has ${d} GB free < DISK_MIN_GB $DISK_MIN_GB"
    mkdir -p "$PLE_DIR"
    if ! ls "$PLE_DIR"/*.bf16.json >/dev/null 2>&1; then
      d=$(disk_free_gb "$PLE_DIR"); [ "$d" -ge 45 ] || die "$PLE_DIR has ${d} GB free < 45 (the 41 GB PLE file)"
    fi
    if [ -z "$OUT" ]; then
      OUT="$QUANT_ROOT/$RUN_NAME-$(date +%F)"
      mkdir -p "$OUT"; ln -sfn "$OUT" "$CURRENT"
      echo "new run: $OUT"
    else
      echo "resuming: $OUT"
    fi
    log="$LOGDIR/$KIND-$(date +%Y%m%d-%H%M%S).log"
    ln -sfn "$log" "$OUT/run.log"
    OUT="$OUT" setsid nohup "$SELF" run "$KIND" > "$log" 2>&1 < /dev/null &
    echo $! > "$OUT/run.pid"
    echo "started (pid $!), log $log"
    echo "progress: $SELF status $KIND" ;;
  status)
    kind "${2:-}"
    resolve_out
    [ -n "$OUT" ] || die "no $KIND run yet ($CURRENT does not exist)"
    echo "run: $OUT"
    for s in "${STAGES[@]}"; do printf '  %-6s %s\n' "$s" "$(cat "$OUT/.done-$s" 2>/dev/null || echo -)"; done
    if [ -f "$OUT/RESULT" ]; then cat "$OUT/RESULT"; exit 0; fi
    if [ -f "$OUT/run.pid" ] && kill -0 "$(cat "$OUT/run.pid")" 2>/dev/null; then
      pid=$(cat "$OUT/run.pid")
      sids=$(ps -o sid= -p "$pid,$(cat "$OUT/quant.pid" 2>/dev/null || echo "$pid")" | tr -s ' \n' ',' | sed 's/^,//; s/,$//')
      rss=$(ps -o rss= -s "$sids" 2>/dev/null | awk '{s += $1} END {printf "%.1f", s / 1048576}')
      echo "RUNNING (pid $pid), RSS of the run ${rss} GiB, MemAvailable $(mem_avail_gb) GB, $(disk_free_gb "$OUT") GB free"
    else
      echo "NOT RUNNING and not finished - resume with: $SELF start $KIND"
    fi
    if [ -e "$OUT/run.log" ]; then
      echo "-- blocks (AutoRound's bar: block, done/40 [elapsed<remaining, s per block]; on a resume it counts this process):"
      tr '\r' '\n' < "$OUT/run.log" | grep -E "^Quantizing model\.language_model\.layers\.[0-9]+:" | tail -1
      echo "-- last log lines:"
      tr '\r' '\n' < "$OUT/run.log" | grep -v -E "^(Quantizing|packing|Writing|Map|Filter)" | grep -v '^\s*$' | tail -5
    fi ;;
  stop)
    kind "${2:-}"
    resolve_out
    [ -n "$OUT" ] && alive "$OUT" || die "no $KIND run is running"
    kill -TERM -- "-$(cat "$OUT/run.pid")"
    echo "stopped the run in $OUT (pid $(cat "$OUT/run.pid") and its children); resume with: $SELF start $KIND" ;;
  run)
    kind "${2:-}"; shift 2
    resolve_out
    run_stages "$@" ;;
  *) sed -n '2,8p' "$0"; exit 2 ;;
esac
