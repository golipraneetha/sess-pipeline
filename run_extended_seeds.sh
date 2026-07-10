#!/usr/bin/env bash
# Two-phase extension of the paper-scale sweep:
#
# Phase A: resume seeds 1-5 (results-seed-1..5) at the original BUDGET=20.
#   Matrix/signals/similarity/confidence are already cached or fast to
#   recompute; run_pipeline.py's per-method OPRO cache means only the 4
#   newly-added OPRO_METHODS (random, least_confident, top_discrimination,
#   top_disc_var) actually run inference here — the 4 already-cached
#   methods (sess_rep, sess_wrep_difficulty, sess_wrep_discrimination,
#   sess_wrep_disc_var) are skipped. sess_wrep_variance and
#   sess_wrep_confidence were dropped from the method set (redundant with
#   disc_var / sess_wrep_difficulty respectively) and their stale cache
#   entries were already stripped from each seed's opro_cache.json.
#
# Phase B: fresh seeds 6-8 (results-seed-6..8) at BUDGET=18 instead of 20,
#   to avoid the seed-4 degeneracy where the floor/ceiling-filtered
#   candidate pool happened to exactly equal the budget, forcing every
#   weighting method to select the identical subset.
#
# Resumable the same way as run_paper_seeds.sh: skips a seed with
# final_report.json, resumes via --skip-matrix if matrix.npy exists but
# final_report.json doesn't.

set -uo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="/Users/praneetha/experiments/mlx-llm/venv/bin/python3"

MODEL=mlx-community/Meta-Llama-3.1-8B-Instruct-4bit
OPTIMIZER_MODEL=mlx-community/Qwen3-14B-4bit
NUM_QUESTIONS=80
NUM_PROMPTS=8
OPRO_STEPS=5

STATUS_FILE="paper_sweep_status.txt"
echo "Extended sweep (re)started $(date)" >> "$STATUS_FILE"

run_seed() {
    local s=$1
    local budget=$2
    local results_dir="results-seed-$s"

    if [ -f "$results_dir/final_report.json" ]; then
        # Re-run anyway if the report is missing the new methods (resumption case).
        if grep -q "top_disc_var" "$results_dir/final_report.json" 2>/dev/null; then
            echo "=== Seed $s already has new methods, skipping $(date) ===" | tee -a "$STATUS_FILE"
            return
        fi
    fi

    SKIP_ARGS=""
    if [ -f "$results_dir/matrix.npy" ]; then
        SKIP_ARGS="--skip-matrix --matrix-path $results_dir/matrix.npy"
        echo "=== Seed $s resuming (budget=$budget) $(date) ===" | tee -a "$STATUS_FILE"
    else
        echo "=== Seed $s starting fresh (budget=$budget) $(date) ===" | tee -a "$STATUS_FILE"
    fi

    "$PYTHON_BIN" run_pipeline.py \
        --model "$MODEL" \
        --optimizer-model "$OPTIMIZER_MODEL" \
        --num-questions "$NUM_QUESTIONS" \
        --num-prompts "$NUM_PROMPTS" \
        --budget "$budget" \
        --opro-steps "$OPRO_STEPS" \
        --seed "$s" \
        --results-dir "$results_dir" \
        $SKIP_ARGS
    rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "=== Seed $s SUCCESS $(date) ===" | tee -a "$STATUS_FILE"
    else
        echo "=== Seed $s FAILED (exit $rc) $(date) ===" | tee -a "$STATUS_FILE"
    fi
}

echo "--- Phase A: resuming seeds 1-5 at budget=20 for new methods ---" | tee -a "$STATUS_FILE"
for s in 1 2 3 4 5; do
    run_seed "$s" 20
done

echo "--- Phase B: fresh seeds 6-8 at budget=18 ---" | tee -a "$STATUS_FILE"
for s in 6 7 8; do
    run_seed "$s" 18
done

echo "Extended sweep finished $(date)" | tee -a "$STATUS_FILE"
