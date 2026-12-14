#!/usr/bin/env bash
# Launch 6 persistent tmux workers for the DL LOGO campaign plus a watchdog.
#
# Usage:
#     ./scripts/launch_logo_workers.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${SCRIPT_DIR}/setup_dl_env.sh"

NUM_WORKERS=6
WORKER_PREFIX="dl_logo_"
WATCHDOG_SESSION="dl_logo_watchdog"

# Ensure log directory exists
mkdir -p "${PROJECT_ROOT}/logs/tmux"

# Initialize the shared task queue
python "${PROJECT_ROOT}/scripts/logo_worker.py" --init-only --force

# Clean up any stale worker/watchdog sessions from a previous campaign
for i in $(seq 1 "${NUM_WORKERS}"); do
    session="${WORKER_PREFIX}${i}"
    if tmux has-session -t "${session}" 2>/dev/null; then
        echo "Killing stale session ${session}"
        tmux kill-session -t "${session}"
    fi
done
if tmux has-session -t "${WATCHDOG_SESSION}" 2>/dev/null; then
    echo "Killing stale session ${WATCHDOG_SESSION}"
    tmux kill-session -t "${WATCHDOG_SESSION}"
fi

# Spawn worker sessions
for i in $(seq 1 "${NUM_WORKERS}"); do
    session="${WORKER_PREFIX}${i}"
    tmux new-session -d -s "${session}" \
        "source ${SCRIPT_DIR}/setup_dl_env.sh && exec python ${PROJECT_ROOT}/scripts/logo_worker.py --worker-id ${i}"
    echo "Started tmux session: ${session}"
done

# Spawn watchdog session
if [[ -x "${SCRIPT_DIR}/logo_watchdog.sh" ]]; then
    tmux new-session -d -s "${WATCHDOG_SESSION}" \
        "exec ${SCRIPT_DIR}/logo_watchdog.sh"
    echo "Started tmux session: ${WATCHDOG_SESSION}"
else
    echo "WARN: logo_watchdog.sh not executable; skipping watchdog"
fi

echo ""
echo "Campaign launched. Inspect with:"
echo "  tmux ls"
echo "  tmux attach -t ${WORKER_PREFIX}1"
echo "Queue file: ${PROJECT_ROOT}/logs/tmux/tune_dl_queue.json"
