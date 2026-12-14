#!/bin/bash
# Autonomous watchdog for the 15-condition LOGO experiment campaign.
# Polls sentinels adaptively, chains post-campaign steps, validates evidence,
# and pushes milestone commits to origin/initialization on GitHub.

set -e
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

SENTINEL_DIR="$PROJECT_DIR/reports/evidence/.sentinels"
LOG_DIR="$PROJECT_DIR/logs/tmux/logo15"
WATCHDOG_LOG="$LOG_DIR/watchdog.log"
mkdir -p "$SENTINEL_DIR" "$LOG_DIR"

echo "=== Watchdog started at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ===" | tee -a "$WATCHDOG_LOG"

REQUIRED_SENTINELS=(
    "rf_logo15_primary.done"
    "rf_logo15_nested.done"
    "rf_logo15_modality_ablation.done"
    "rf_logo15_freq_ablation.done"
)

START_TIME=$(date +%s)
LOOP_COUNT=0

while true; do
    CURRENT_TIME=$(date +%s)
    ELAPSED=$((CURRENT_TIME - START_TIME))
    LOOP_COUNT=$((LOOP_COUNT + 1))

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Loop #$LOOP_COUNT (Elapsed: $((ELAPSED / 60)) min)" | tee -a "$WATCHDOG_LOG"

    # Check for any failures
    FAILED_SENTINELS=( $(ls "$SENTINEL_DIR"/*.failed 2>/dev/null || true) )
    if [ ${#FAILED_SENTINELS[@]} -gt 0 ]; then
        echo "ERROR: Experiment failure detected: ${FAILED_SENTINELS[*]}" | tee -a "$WATCHDOG_LOG"
        git add reports/evidence/ logs/
        git commit -m "[ALERT] 15-condition LOGO campaign experiment failure: $(basename "${FAILED_SENTINELS[0]}")" || true
        git push origin initialization || true
        exit 1
    fi

    # Check if all required experiments are done
    ALL_DONE=true
    for sentinel in "${REQUIRED_SENTINELS[@]}"; do
        if [ ! -f "$SENTINEL_DIR/$sentinel" ]; then
            ALL_DONE=false
            echo "  Waiting for: $sentinel" | tee -a "$WATCHDOG_LOG"
        else
            echo "  Finished: $sentinel" | tee -a "$WATCHDOG_LOG"
        fi
    done

    if [ "$ALL_DONE" = true ]; then
        echo "=== ALL CAMPAIGN EXPERIMENTS COMPLETE at $(date '+%Y-%m-%d %H:%M:%S') ===" | tee -a "$WATCHDOG_LOG"
        break
    fi

    # Poll frequently (30s) so post-campaign triggers immediately upon completion
    SLEEP_SEC=30
    echo "Sleeping ${SLEEP_SEC}s..." | tee -a "$WATCHDOG_LOG"
    sleep $SLEEP_SEC
done

# -------------------------------------------------------------
# MILESTONE 1: Push completed experiment artifacts to GitHub
# -------------------------------------------------------------
echo "=== Triggering Milestone 1: Pushing experiment artifacts ===" | tee -a "$WATCHDOG_LOG"
git add -f reports/evidence/predictions/*logo15*.csv || true
git add reports/evidence/metrics/ reports/evidence/tables/ reports/evidence/protocols/ reports/evidence/.sentinels/ || true
git commit -m "Milestone 1: 15-condition LOGO primary campaign experiments complete" || true
git push origin initialization || true

# -------------------------------------------------------------
# POST-CAMPAIGN CHAIN: Summarise, SHAP, Validate, Registry
# -------------------------------------------------------------
echo "=== Step 1: Generating primary summary and hierarchy comparison tables ===" | tee -a "$WATCHDOG_LOG"
python3 scripts/summarise_logo15_results.py 2>&1 | tee -a "$WATCHDOG_LOG"

echo "=== Step 2: Running 15-condition OOF TreeSHAP explainability ===" | tee -a "$WATCHDOG_LOG"
python3 scripts/rf_logo15_oof_shap.py 2>&1 | tee -a "$WATCHDOG_LOG"

echo "=== Step 3: Running automated evidence integrity validation ===" | tee -a "$WATCHDOG_LOG"
python3 scripts/validate_evidence.py 2>&1 | tee -a "$WATCHDOG_LOG"

echo "=== Step 4: Building unified experiment registry ===" | tee -a "$WATCHDOG_LOG"
python3 scripts/build_evidence_index.py 2>&1 | tee -a "$WATCHDOG_LOG"

# -------------------------------------------------------------
# MILESTONE 2: Push summary, SHAP, registry, and validation
# -------------------------------------------------------------
echo "=== Triggering Milestone 2: Pushing post-campaign artifacts ===" | tee -a "$WATCHDOG_LOG"
git add -f reports/evidence/predictions/*logo15*.csv || true
git add reports/evidence/tables/ reports/evidence/metrics/ reports/evidence/protocols/ reports/evidence/xai/ reports/evidence/experiment_registry.* || true
git commit -m "Milestone 2: 15-condition LOGO post-campaign summary, SHAP, and registry" || true
git push origin initialization || true

# -------------------------------------------------------------
# STEP 5: Update ledger & graphify
# -------------------------------------------------------------
echo "=== Step 5: Updating reproducibility ledger with review-v4 ===" | tee -a "$WATCHDOG_LOG"
python3 scripts/update_ledger.py 2>&1 | tee -a "$WATCHDOG_LOG"

if command -v graphify &> /dev/null; then
    echo "Updating graphify knowledge graph..." | tee -a "$WATCHDOG_LOG"
    graphify update . || true
fi

# -------------------------------------------------------------
# MILESTONE 3: Push ledger update to GitHub
# -------------------------------------------------------------
echo "=== Triggering Milestone 3: Pushing updated reproducibility ledger ===" | tee -a "$WATCHDOG_LOG"
git add docs/35_MANUSCRIPT_REPRODUCIBILITY_LEDGER.md reports/evidence/protocols/ || true
git commit -m "Milestone 3: Update reproducibility ledger with review-v4 primary family" || true
git push origin initialization || true

echo "=== ALL PIPELINE MILESTONES SUCCESSFULLY COMPLETED at $(date '+%Y-%m-%d %H:%M:%S') ===" | tee -a "$WATCHDOG_LOG"
