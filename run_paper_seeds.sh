#!/usr/bin/env bash
# Run the paper-scale 5-seed sweep sequentially.
# Each seed gets its own --results-dir so OPRO caches don't collide.
# Continues to the next seed even if one fails; per-seed outcome is
# recorded in paper_sweep_status.txt for later inspection.
#
# Resumable: a seed with results-seed-N/final_report.json is skipped
# entirely; a seed with matrix.npy but no final_report.json (interrupted
# after matrix build) resumes via --skip-matrix instead of restarting —
# OPRO results already in opro_cache.json are skipped per-method by
# run_pipeline.py itself regardless.

set -uo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="/Users/praneetha/experiments/mlx-llm/venv/bin/python3"

MODEL=mlx-community/Meta-Llama-3.1-8B-Instruct-4bit
OPTIMIZER_MODEL=mlx-community/Qwen3-14B-4bit
NUM_QUESTIONS=80
NUM_PROMPTS=8
BUDGET=20
OPRO_STEPS=5
SEEDS="1 2 3 4 5"

STATUS_FILE="paper_sweep_status.txt"
echo "Paper-scale sweep (re)started $(date)" >> "$STATUS_FILE"

for s in $SEEDS; do
    RESULTS_DIR="results-seed-$s"

    if [ -f "$RESULTS_DIR/final_report.json" ]; then
        echo "=== Seed $s already complete, skipping $(date) ===" | tee -a "$STATUS_FILE"
        continue
    fi

    # Bash 3.2 (macOS default) errors on "${ARR[@]}" under set -u when ARR is
    # empty, unlike bash 4.4+. Build a single string and word-split it instead
    # of using an array, since none of these paths contain spaces.
    SKIP_ARGS=""
    if [ -f "$RESULTS_DIR/matrix.npy" ]; then
        SKIP_ARGS="--skip-matrix --matrix-path $RESULTS_DIR/matrix.npy"
        echo "=== Seed $s resuming (matrix + OPRO cache found) $(date) ===" | tee -a "$STATUS_FILE"
    else
        echo "=== Seed $s starting fresh $(date) ===" | tee -a "$STATUS_FILE"
    fi

    "$PYTHON_BIN" run_pipeline.py \
        --model "$MODEL" \
        --optimizer-model "$OPTIMIZER_MODEL" \
        --num-questions "$NUM_QUESTIONS" \
        --num-prompts "$NUM_PROMPTS" \
        --budget "$BUDGET" \
        --opro-steps "$OPRO_STEPS" \
        --seed "$s" \
        --results-dir "$RESULTS_DIR" \
        $SKIP_ARGS
    rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "=== Seed $s SUCCESS $(date) ===" | tee -a "$STATUS_FILE"
    else
        echo "=== Seed $s FAILED (exit $rc) $(date) ===" | tee -a "$STATUS_FILE"
    fi
done

echo "Paper-scale sweep finished $(date)" | tee -a "$STATUS_FILE"
