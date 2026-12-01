#!/usr/bin/env bash
# GPU pilot: three trained reward models x 8(+text) conditions x 600 RoboArena episodes, on GPU 1 only.
# Usage: tmux new -d -s reward-gpu 'bash gpu/run_all.sh smoke'   (1 job per model)
#        tmux new -d -s reward-gpu 'bash gpu/run_all.sh'         (full; resumable)
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=1 SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt HF_HUB_OFFLINE=1 UNSLOTH_DISABLE_CPU_FALLBACK=1
limit=$([[ "${1:-}" == smoke ]] && echo 1 || echo "")
mkdir -p runs
uv run --no-sync --project ext/robometer python run_robometer.py $limit 2>&1 | tee -a runs/robometer4b.log
PYTHONPATH=ext/TOPReward uv run --no-sync --project ext/TOPReward python run_topreward.py $limit 2>&1 | tee -a runs/topreward_qwen3vl8b.log
# Phase 1: TOPReward as shipped stays at the 50 pilot pairs (the frame-drop bug is already shown).
# PYTHONPATH=ext/TOPReward uv run --no-sync --project ext/TOPReward python run_topreward.py --asis $limit 2>&1 | tee -a runs/topreward_qwen3vl8b_asis.log
PYTHONPATH=ext/TOPReward uv run --no-sync --project ext/TOPReward python run_roboreward.py $limit 2>&1 | tee -a runs/roboreward8b.log
echo "ALL DONE $(date -u +%FT%TZ)" | tee -a runs/done.log
