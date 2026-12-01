#!/usr/bin/env bash
# Phase 1 API stage (Aidan approved 2026-11-13 via research-a2, confirmed directly 2026-11-15; ~$30 expected).
# Per model: main conditions on all 600 episodes, static-tail conditions on the 184 episodes where trimming
# changes frames, then a second shuffle seed. Budgets are per invocation; resumed 2026-11-16 with the caps
# lowered by the $9.23 already spent, so phase 1 stays within $37 in total. Resumed again 2026-11-21 after the
# OpenRouter top-up (Aidan via research-a2): terra is done, so only Flash and Qwen run, plus the direction
# check on the success episodes. $15.37 spent before; these caps sum to $18.2, so the total stays under $37.
set -uo pipefail
cd "$(dirname "$0")/.."
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
run() { infisical run --env=dev -- uv run python pilot/audit.py "$@" 2>&1 | grep -v "Injecting"; }
model() {
  local m=$1 main=$2 extra=$3  # $4: direction-check cap
  run --model "$m" --budget "$main" \
    --conditions prog_ordered prog_shuffled prog_reversed prog_frozen prog_text succ_full succ_last succ_first succ_text succ_reversed succ_swapend
  run --model "$m" --budget "$extra" --conditions prog_active succ_active --episodes $(cat pilot/static_tail_eps.txt)
  run --model "$m" --budget "$extra" --conditions prog_shuffled --seed 1
  run --model "$m" --budget "$4" --conditions dir_ordered dir_reversed --episodes $(cat pilot/success_eps.txt)
  echo "MODEL DONE $m $(date -u +%FT%TZ)"
}
model gem3flash 12 1.5 1.5 >> pilot/runs/gem3flash.phase1.log &
model qwen3vl235 1 0.25 0.2 >> pilot/runs/qwen3vl235.phase1.log &
wait
echo "API STAGE DONE $(date -u +%FT%TZ)" | tee pilot/runs/phase1_done.log
