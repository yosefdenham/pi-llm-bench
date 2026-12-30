#!/usr/bin/env bash
# Paired benchmark: the CPU-only llama.cpp build against the OpenBLAS build.
#
# For each model the two builds run one after the other, so both see nearly
# the same board state. The build that goes first alternates between models,
# so neither one always gets the cooler board. A fixed rest precedes each run.
#
# Results go in data/raw/blas/, NOT data/raw/: plots.py reads every JSON file
# directly inside data/raw/ and must not mix OpenBLAS runs into CPU-only charts.
#
# Finishes with the held-out model (Llama 3.2 3B Q8_0, CPU-only, 3 repetitions).
#
# Usage: bash scripts/run_blas_compare.sh      Safe to re-run: skips finished runs.
set -uo pipefail

LLAMA="${LLAMA:-$HOME/llama.cpp}"
MODELS="${MODELS:-$HOME/models}"
REST="${REST:-90}"
RAW="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
OUT="$RAW/blas"
LOG="$OUT/run-log.txt"
mkdir -p "$OUT"

NAMES=(
  tinyllama-1.1b-chat-v1.0.Q4_K_M
  tinyllama-1.1b-chat-v1.0.Q8_0
  qwen2.5-1.5b-instruct-q4_k_m
  Llama-3.2-3B-Instruct-Q4_K_M
)
HELD_OUT=Llama-3.2-3B-Instruct-Q8_0

say() { echo "$(date '+%F %T')  $*" | tee -a "$LOG"; }

# Check everything exists before starting an hour-long job.
for f in "$LLAMA/build/bin/llama-bench" "$LLAMA/build-blas/bin/llama-bench" \
         "${NAMES[@]/#/$MODELS/}" "$MODELS/$HELD_OUT"; do
  case "$f" in "$MODELS"/*) f="$f.gguf" ;; esac
  [ -e "$f" ] || { echo "missing: $f"; exit 1; }
done

failed=0
run() {  # run <build folder> <model name> <output file>
  local build=$1 name=$2 out=$3
  [ -s "$out" ] && { say "skip  $(basename "$out") (already done)"; return; }
  sleep "$REST"
  say "start $(basename "$out")  $(vcgencmd measure_temp)"
  # Write to .tmp first so an interrupted run never looks finished.
  if "$LLAMA/$build/bin/llama-bench" -m "$MODELS/$name.gguf" \
       -t 4 -p 512 -n 128 -r 3 -o json > "$out.tmp" 2>> "$OUT/stderr.log"; then
    mv "$out.tmp" "$out"
    say "done  $(basename "$out")  $(vcgencmd measure_temp)"
  else
    failed=1
    say "FAILED $(basename "$out")  (see stderr.log)"
  fi
}

i=0
for name in "${NAMES[@]}"; do
  order=(build build-blas)
  (( i % 2 )) && order=(build-blas build)
  for build in "${order[@]}"; do
    label=cpu; [ "$build" = build-blas ] && label=openblas
    run "$build" "$name" "$OUT/$name.$label.json"
  done
  i=$((i + 1))
done

run build "$HELD_OUT" "$RAW/llama3b-q8.json"

say "throttle status: $(vcgencmd get_throttled)"
[ "$failed" = 0 ] && say "ALL DONE" || say "FINISHED WITH FAILURES"
exit "$failed"
