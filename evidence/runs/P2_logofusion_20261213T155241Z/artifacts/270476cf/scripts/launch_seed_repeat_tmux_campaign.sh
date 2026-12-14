#!/bin/bash
# Launch 5-seed stochastic repeats for main DL/trajectory models in tmux.
# One window per (model, seed) pair so that seeds run in parallel.
# Each PyTorch worker is single-threaded to avoid CPU oversubscription.

set -e
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

SESSION="vibe-grinding__seed-repeat-campaign"
LOG_DIR="${PROJECT_DIR}/logs/tmux/seed-repeat"
mkdir -p "$LOG_DIR"

tmux kill-session -t "$SESSION" 2>/dev/null || true

tmux new-session -d -s "$SESSION" -n "00_controller" "bash"
tmux send-keys -t "$SESSION:00_controller" \
    "cd '$PROJECT_DIR' && echo 'Seed-repeat campaign controller. Each window runs one model/seed pair in parallel.' && bash" C-m

# Model/config/script definitions
declare -a DEFS=(
    "ResNetVibCNN:vib_spec:run_seed_repeats.py"
    "TrajectoryCNN:vib_trajectory:run_trajectory_seed_repeats.py"
    "BilinearFusionNetwork:ae_spec+vib_spec+physics+pp:run_seed_repeats.py"
    "ResNetFusion:ae_spec+vib_spec+physics:run_seed_repeats.py"
)

SEEDS=(42 43 44 45 46)
WIN_IDX=1

for entry in "${DEFS[@]}"; do
    IFS=: read -r model config script <<< "$entry"
    # run_trajectory_seed_repeats.py does not accept --no_checkpoints
    if [[ "$script" == "run_seed_repeats.py" ]]; then
        no_ckpt="--no_checkpoints"
    else
        no_ckpt=""
    fi
    prefix="$(echo "$model" | tr '[:upper:]' '[:lower:]')"
    for seed in "${SEEDS[@]}"; do
        win=$(printf "%02d_%s_s%d" "$WIN_IDX" "$prefix" "$seed")
        tmux new-window -t "$SESSION" -n "$win" "bash"
        tmux send-keys -t "$SESSION:$win" \
            "cd '$PROJECT_DIR' && echo '=== $model / $config / seed $seed ===' && python scripts/$script --model '$model' --config '$config' --seeds $seed $no_ckpt > '$LOG_DIR/${win}.log' 2>&1 && echo 'FINISHED $win' >> '$LOG_DIR/${win}.log'; exec bash" C-m
        WIN_IDX=$((WIN_IDX + 1))
    done
done

# Window 90: merge results once all workers finish
tmux new-window -t "$SESSION" -n "90_merge" "bash"
tmux send-keys -t "$SESSION:90_merge" \
    "cd '$PROJECT_DIR' && echo 'Wait for all windows to finish, then run:' && echo '  python scripts/merge_seed_repeat_results.py' && bash" C-m

# Window 91: resource monitor
tmux new-window -t "$SESSION" -n "91_resource" "bash"
tmux send-keys -t "$SESSION:91_resource" \
    "cd '$PROJECT_DIR' && while true; do echo '=== $(date) ==='; ps -eo pid,pcpu,pmem,etime,cmd | grep -E 'run_seed_repeats|run_trajectory|train_trajectory' | grep -v grep; echo ''; sleep 60; done" C-m

echo "Launched tmux session '$SESSION' with $((WIN_IDX - 1)) workers + merge + resource monitor."
echo "Attach: tmux attach -t $SESSION"
echo "Logs: $LOG_DIR/"
