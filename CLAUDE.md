# SESS Pipeline — Single-Turn (GSM8K)

## What This Is
This is the **single-turn SESS pipeline** for the research paper on extending Submodular Evaluation Subset Selection (SESS) with novel weighting signals. It tests on **GSM8K** (math word problems) with binary correct/incorrect scoring.

## Research Context
The original SESS paper uses facility-location submodular maximization to select informative evaluation subsets. Our extensions add:
1. **Discrimination weighting** (`sess_wrep_discrimination`): Point-biserial correlation — selects questions that differentiate good prompts from bad
2. **Variance weighting** (`sess_wrep_variance`): `p*(1-p)` prompt sensitivity — selects questions where performance varies most across prompts
3. **Combined disc+var** (`sess_wrep_disc_var`): Normalized 50/50 blend of discrimination + variance — **the novel contribution**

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
For the actual paper experiments on the miniPC (UM890 Pro, 96GB RAM):
- **Target model**: `llama3.1:8b` (and `qwen2.5:7b` for cross-model validation)
- **Optimizer model**: `qwen2.5:14b`
- **Questions**: 200 (currently 70)
- **Prompts**: 10 (currently 6)
- **OPRO steps**: 8 (currently 3)
- **Budget k**: 30-50 (currently 15)
- **Random seeds**: 3 runs per experiment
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
