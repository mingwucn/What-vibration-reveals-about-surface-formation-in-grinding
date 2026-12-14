#!/bin/bash
# Launch 5-seed stochastic repeats for AE-spectrogram CNNs.
set -e
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
SESSION="vibe-grinding__ae-cnn-seed-repeat"
LOG_DIR="${PROJECT_DIR}/logs/tmux/seed-repeat-ae-cnn"
mkdir -p "$LOG_DIR"
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -n "controller" "bash"

declare -a MODELS=("ResNetAECNN" "ChannelAttentionCNN")
SEEDS=(42 43 44 45 46)
WIN_IDX=1
for model in "${MODELS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        win=$(printf "%02d_%s_s%d" "$WIN_IDX" "$(echo "$model" | tr '[:upper:]' '[:lower:]')" "$seed")
        tmux new-window -t "$SESSION" -n "$win" "bash"
        tmux send-keys -t "$SESSION:$win" \
            "cd '$PROJECT_DIR' && python scripts/run_seed_repeats.py --model '$model' --config ae_spec --seeds $seed --no_checkpoints > '$LOG_DIR/${win}.log' 2>&1 && echo 'FINISHED $win' >> '$LOG_DIR/${win}.log'; exec bash" C-m
        WIN_IDX=$((WIN_IDX + 1))
    done
done
echo "Launched $SESSION with $((WIN_IDX - 1)) workers."
