# SESS Pipeline — Local Ollama Implementation

A complete implementation of the SESS (Submodular Evaluation Subset Selection) framework
for automatic prompt optimization, with extensions for discrimination-based selection.

## Prerequisites

1. **Ollama** installed and running: https://ollama.com/download
2. **Python 3.9+**
3. Pull the models you want to use:

```bash
# Scorer / target model (pick one based on your hardware)
ollama pull qwen2.5:7b        # 7B - needs ~8GB VRAM
ollama pull qwen2.5:3b        # 3B - needs ~4GB VRAM  
ollama pull phi3:mini          # 3.8B - needs ~4GB VRAM
ollama pull llama3.1:8b        # 8B - needs ~8GB VRAM

# Optimizer model (can be same as above)
ollama pull qwen2.5:7b
```

## Setup

```bash
cd sess-pipeline
pip install numpy requests scikit-learn sentence-transformers tqdm datasets
```

## Quick Start

```bash
# Run the full pipeline with defaults
python run_pipeline.py

# Run with custom settings
python run_pipeline.py \
    --model qwen2.5:3b \
    --num-questions 200 \
    --budget 30 \
    --num-prompts 15 \
    --opro-steps 20
```

## What It Does

```
Step 1: Load GSM8K questions (or your own dataset)
Step 2: Generate 20 diverse prompt templates
Step 3: Build the prompt × question matrix (M prompts × N questions)
Step 4: Compute signals:
        - Multi-prompt confidence (column means)
        - Point-biserial discrimination (corrected r_pb)
        - Floor/ceiling filtering (10-90% pass rate)
Step 5: Run SESS subset selection:
        - SESS-rep (coverage only)
        - SESS-wrep-difficulty (coverage + difficulty weight)
        - SESS-wrep-discrimination (coverage + r_pb weight)  ← NEW
        - Random baseline
        - Mid-range filter baseline
Step 6: Run OPRO optimization on each subset
Step 7: Evaluate best prompts on held-out test set
Step 8: Compare results
```

## Output

```
results/
├── matrix.npy              # The prompt × question binary matrix
├── signals.json            # Confidence, discrimination, pass rates per question
├── subsets.json             # Selected question indices per method
├── optimization_log.json   # OPRO trajectory per method
└── final_report.txt        # Comparison table
```

## File Structure

```
sess-pipeline/
├── run_pipeline.py          # Main entry point
├── config.py                # All settings in one place
├── ollama_client.py         # Ollama API wrapper
├── data_loader.py           # Load GSM8K or custom data
├── prompt_templates.py      # 20 diverse prompt templates
├── matrix_builder.py        # Build prompt × question matrix
├── signals.py               # Compute confidence, discrimination, r_pb
├── sess_selector.py         # SESS submodular greedy selection
├── optimizer.py             # Simple OPRO optimization loop
└── evaluator.py             # Final evaluation and reporting
```
