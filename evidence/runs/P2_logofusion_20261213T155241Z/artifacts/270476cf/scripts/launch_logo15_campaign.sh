#!/bin/bash
# Master orchestrator for the 15-condition LOGO primary reproducible experiment campaign.
# Launches all 4 experiment suites in parallel tmux windows and starts the autonomous watchdog.
#
# Usage:
#   bash scripts/launch_logo15_campaign.sh

set -e
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

SESSION="logo15-campaign"
LOG_DIR="$PROJECT_DIR/logs/tmux/logo15"
SENTINEL_DIR="$PROJECT_DIR/reports/evidence/.sentinels"

mkdir -p "$LOG_DIR" "$SENTINEL_DIR"

# Clean up stale sentinels from previous runs
rm -f "$SENTINEL_DIR"/rf_logo15_*.done "$SENTINEL_DIR"/rf_logo15_*.failed

# Kill existing tmux session if running
tmux kill-session -t "$SESSION" 2>/dev/null || true

echo "Creating tmux session '$SESSION'..."

# Window 0: Autonomous Watchdog Controller
tmux new-session -d -s "$SESSION" -n "00_watchdog" "bash"
tmux send-keys -t "$SESSION:00_watchdog" \
    "cd '$PROJECT_DIR' && bash scripts/logo15_watchdog.sh" C-m

# Window 1: Primary Fixed RF (rf-logo15-fixed-dbz-v1)
tmux new-window -t "$SESSION" -n "01_primary_rf" "bash"
tmux send-keys -t "$SESSION:01_primary_rf" \
    "cd '$PROJECT_DIR' && python3 scripts/rf_logo15_primary.py 2>&1 | tee '$LOG_DIR/01_primary_rf.log'" C-m

# Window 2: Corrected Nested RF suite (dB-z, log-mel, dB)
tmux new-window -t "$SESSION" -n "02_nested_rf" "bash"
tmux send-keys -t "$SESSION:02_nested_rf" \
    "cd '$PROJECT_DIR' && python3 scripts/rf_logo15_nested.py 2>&1 | tee '$LOG_DIR/02_nested_rf.log'" C-m

# Window 3: Modality & Representation Ablation suite
tmux new-window -t "$SESSION" -n "03_modality" "bash"
tmux send-keys -t "$SESSION:03_modality" \
    "cd '$PROJECT_DIR' && python3 scripts/rf_logo15_modality_ablation.py 2>&1 | tee '$LOG_DIR/03_modality.log'" C-m

# Window 4: Frequency Band Ablation suite
tmux new-window -t "$SESSION" -n "04_freq_ablation" "bash"
tmux send-keys -t "$SESSION:04_freq_ablation" \
    "cd '$PROJECT_DIR' && python3 scripts/rf_logo15_freq_ablation.py 2>&1 | tee '$LOG_DIR/04_freq_ablation.log'" C-m

echo "========================================================================"
echo "Campaign successfully launched in tmux session '$SESSION'!"
echo "Windows active:"
echo "  00_watchdog     - Autonomous monitor, post-campaign chainer & git pusher"
echo "  01_primary_rf   - Primary fixed RF (AE-dB-z + Vib-dB-z)"
echo "  02_nested_rf    - Nested RF (dB-z, log-mel, dB)"
echo "  03_modality     - Modality & representation ablations"
echo "  04_freq_ablation- Frequency band ablations (>15 kHz, 16-24 kHz)"
echo ""
echo "Attach to session: tmux attach -t $SESSION"
echo "Monitor logs:      tail -f $LOG_DIR/watchdog.log"
echo "========================================================================"
