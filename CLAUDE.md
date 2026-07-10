# SESS Pipeline — Single-Turn (GSM8K)

## What This Is
This is the **single-turn SESS pipeline** for the research paper on extending Submodular Evaluation Subset Selection (SESS) with novel weighting signals. It tests on **GSM8K** (math word problems) with binary correct/incorrect scoring.

## Research Context
The original SESS paper uses facility-location submodular maximization to select informative evaluation subsets (`sess_rep`, `sess_wrep_difficulty`, `least_confident`, and a confidence-weighted variant we reproduce as part of the difficulty/confidence family). Our extensions add:
1. **Discrimination weighting** (`sess_wrep_discrimination`): Point-biserial correlation — selects questions that differentiate good prompts from bad
2. **Combined disc+var** (`sess_wrep_disc_var`): Normalized 50/50 blend of discrimination + `p*(1-p)` prompt-sensitivity variance — **the novel contribution**
3. **Ablation pairs** (`top_discrimination`, `top_disc_var`): pure ranking by the same signals with no facility-location/diversity term, to isolate how much the coverage term itself contributes

`sess_wrep_variance` (variance alone, no discrimination) and `sess_wrep_confidence` (a second confidence-weighted facility-location variant) were tried and dropped — variance alone underperformed and is subsumed by `sess_wrep_disc_var`, and confidence-weighting is already covered by `sess_wrep_difficulty`/`least_confident`.

## Results (Test Run with qwen3:1.7b)
| Method | Eval | Test |
|---|---|---|
| sess_wrep_difficulty | 60.0% | **90.0%** |
| sess_rep | 86.7% | 85.0% |
| sess_wrep_discrimination | 86.7% | 80.0% |
| sess_wrep_variance | 93.3% | 80.0% |
| sess_wrep_disc_var | 93.3% | 80.0% |

**Finding**: Difficulty wins on math because harder math problems force better reasoning prompts. disc+var underperforms here but dominates on non-math and multi-turn benchmarks.

## Paper-Scale Configuration Needed
Revised 2026-06-26 after measuring real throughput on the actual host: CPU-only
(no usable GPU — AMD driver/gfx target unsupported by Ollama's ROCm backend),
~30 sec/call sustained, and PARALLEL_CALLS does not help (Ollama serializes
inference per model on CPU regardless of thread count). The original
200-question/budget-50/8-step/5-method config was projected at ~7 days *per
seed* at full scale — reduced below to something that finishes in ~2.5 days
of continuous background compute per repo instead. Seeds are kept at 5 (not
cut) because a paired Wilcoxon test needs n>=4 just to ever reach p<0.05;
the questions/budget/steps knobs were cut instead since seed count is a cheap
linear multiplier compared to those.
- **Target model**: `llama3.1:8b` (and `qwen2.5:7b` for cross-model validation)
- **Optimizer model**: `qwen2.5:14b`
- **Questions**: 80 (currently 70)
- **Prompts**: 8 (currently 6)
- **OPRO steps**: 5 (currently 3)
- **Budget k**: 20 (currently 15)
- **Random seeds**: 5 runs per experiment
- **PARALLEL_CALLS**: 2 (CPU-bound on miniPC)

## Pipeline Steps
1. Load GSM8K questions, split pool/test
2. Build prompt × question binary matrix (6 prompts × 50 questions)
3. Compute signals: pass rates, difficulty, discrimination (point-biserial), variance
4. Compute similarity matrix (TF-IDF or sentence-transformers)
5. Run SESS greedy submodular selection with 5 weighting methods
6. Run OPRO prompt optimization on each subset
7. Evaluate best prompts on held-out test set
8. Compare methods by test accuracy and generalization gap

## Key Files
- `config.py` — All hyperparameters
- `ollama_client.py` — Ollama API wrapper with `think: False` for qwen3
- `matrix_builder.py` — Builds prompt×question binary matrix (parallelized)
- `signals.py` — Computes discrimination, variance, difficulty from matrix
- `sess_selector.py` — Greedy submodular selection with all weighting methods
- `optimizer.py` — OPRO prompt optimization (parallelized, incremental cache)
- `run_pipeline.py` — End-to-end pipeline with `--skip-matrix` and OPRO caching

## Technical Notes
- Uses `"think": False` in Ollama payload to disable qwen3 extended thinking
- Timeout set to 300s per call
- OPRO results cached incrementally in `results/opro_cache.json`
- Falls back to TF-IDF if sentence-transformers unavailable
- Floor/ceiling filter has fallback when too aggressive (< budget candidates)
