#!/usr/bin/env bash
# Regenerates the three golden dumps, one after another (61 GiB peak each), from
# the repo root on the machine that holds the checkpoint. dump.py takes one
# --prompt/--out pair, so this is three container invocations and the model
# reloads (~2 min) per prompt; ~17 min serial on an idle machine. No numerics are
# touched here.
#
#   cd <the engine tree>
#   OUT_DIR=... setsid nohup tools/oracle/golden.sh > golden.log 2>&1 </dev/null &
#
# (detached, so the run outlives the terminal session). Prompt ids come from
# $IDS_DIR, which defaults to the COMMITTED tests/golden/prompts - see
# "Running it" in tools/oracle/README.md.
#
# **One golden set per checkpoint, in its own directory.** The gate's whole
# assertion is that the engine reproduces the oracle's ids on the SAME weights,
# so a golden set belongs to exactly one checkpoint and overwriting one with
# another's output silently changes what the gate means. OUT_DIR and the
# snapshot are therefore both parameters, and neither has a default that
# clobbers the other checkpoint's set:
#
#   the published bf16-lm_head checkpoint (default, HF cache) -> $B70_DATA/oracle-out/qwen38/golden:
#     tools/oracle/golden.sh
#   the self-quantised int4-lm_head one:
#     OUT_DIR=$B70_DATA/oracle-out/qwen38/golden-rtn \
#     ORACLE_SNAP=$HOME/models/qwen38-27b-w4g64-rtn/Qwen3.8-27B-w4g64 \
#     ORACLE_THREADS=28 tools/oracle/golden.sh
#
# **PROMPTS names which sets to build** (default: the three short ones). The
# long prompt is one invocation of the same loop:
#
#   OUT_DIR=$B70_DATA/oracle-out/qwen38/golden PROMPTS=long \
#   ORACLE_THREADS=22 setsid nohup tools/oracle/golden.sh \
#     > $B70_DATA/logs/oracle-long/golden.log 2>&1 </dev/null &
#
# `--max-prompt` below is the ceiling `PrefillScratch::kC` sets, not dump.py's
# default 64: that default would abort at id 65 of a 2820-id prompt. It is
# 4096 rather than 2048 because the ORACLE has no chunk width -- it runs the
# whole prompt in one forward -- so the only thing the number bounds is a
# typo'd ids file.
#
# Env: OUT_DIR, IDS_DIR, PROMPTS, plus everything run_in_container.sh reads
# (ORACLE_SNAP / ORACLE_MODEL, ORACLE_THREADS, ORACLE_IMAGE).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT_DIR="${OUT_DIR:-${B70_DATA:?set B70_DATA, the data root}/oracle-out/qwen38/golden}"
# The prompt ids are the SAME file for every checkpoint - the tokenizer is
# identical, so the committed tests/golden/prompts/*.ids are valid for both and
# re-tokenizing would be a chance to change them by accident.
IDS_DIR="${IDS_DIR:-tests/golden/prompts}"
mkdir -p "$OUT_DIR"
echo "=== golden set -> $OUT_DIR   ids <- $IDS_DIR   prompts: ${PROMPTS:-prose code cjk}   snap: ${ORACLE_SNAP:-HF cache/${ORACLE_MODEL:-default}}"
for p in ${PROMPTS:-prose code cjk}; do
  echo "=== $p  start $(date -Is)"
  /usr/bin/time -v tools/oracle/run_in_container.sh \
    'python3 tools/oracle/dump.py "$SNAP" --prompt /ws/'"$IDS_DIR/$p"'.ids \
       --out '"$OUT_DIR/$p"'.golden.safetensors --gen 32 --max-prompt 4096' \
    > "$OUT_DIR/$p".log 2>&1
  echo "=== $p  done  $(date -Is)  rc=$?"
  tail -3 "$OUT_DIR/$p".log
done
echo "=== ALL DONE $(date -Is)"
