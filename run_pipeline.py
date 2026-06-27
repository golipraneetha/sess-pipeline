#!/usr/bin/env python3
"""
SESS Pipeline — Main Entry Point

Run the full SESS evaluation subset selection pipeline with OPRO optimization.
Compares random, SESS-rep, SESS-wrep (difficulty), SESS-wrep (discrimination),
and mid-range filtering.

Usage:
    python run_pipeline.py
    python run_pipeline.py --model qwen2.5:3b --num-questions 100 --budget 15
    python run_pipeline.py --skip-matrix --matrix-path results/matrix.npy
"""

import argparse
import os
import time
import numpy as np

import config


def parse_args():
    parser = argparse.ArgumentParser(description="SESS Pipeline for Prompt Optimization")

    parser.add_argument("--model", type=str, default=None,
                        help=f"Ollama model for scoring (default: {config.SCORER_MODEL})")
    parser.add_argument("--optimizer-model", type=str, default=None,
                        help=f"Ollama model for OPRO (default: {config.OPTIMIZER_MODEL})")
    parser.add_argument("--num-questions", type=int, default=None,
                        help=f"Total questions to load (default: {config.NUM_QUESTIONS})")
    parser.add_argument("--budget", type=int, default=None,
                        help=f"Subset budget k (default: {config.BUDGET_K})")
    parser.add_argument("--num-prompts", type=int, default=None,
                        help=f"Prompts for matrix (default: {config.NUM_PROMPTS})")
    parser.add_argument("--opro-steps", type=int, default=None,
                        help=f"OPRO optimization steps (default: {config.OPRO_STEPS})")
    parser.add_argument("--skip-matrix", action="store_true",
                        help="Skip matrix building, load from disk")
    parser.add_argument("--matrix-path", type=str, default="results/matrix.npy",
                        help="Path to pre-built matrix")
    parser.add_argument("--skip-opro", action="store_true",
                        help="Skip OPRO, only do subset selection and analysis")

    return parser.parse_args()


def main():
    args = parse_args()

    # Apply CLI overrides to config
    if args.model:
        config.SCORER_MODEL = args.model
        config.TARGET_MODEL = args.model
    if args.optimizer_model:
        config.OPTIMIZER_MODEL = args.optimizer_model
    if args.num_questions:
        config.NUM_QUESTIONS = args.num_questions
    if args.budget:
        config.BUDGET_K = args.budget
    if args.num_prompts:
        config.NUM_PROMPTS = args.num_prompts
    if args.opro_steps:
        config.OPRO_STEPS = args.opro_steps

    # Create results directory
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    print("=" * 70)
    print("SESS PIPELINE — Submodular Evaluation Subset Selection")
    print("=" * 70)
    print(f"  Scorer model:     {config.SCORER_MODEL}")
    print(f"  Optimizer model:  {config.OPTIMIZER_MODEL}")
    print(f"  Questions:        {config.NUM_QUESTIONS}")
    print(f"  Budget k:         {config.BUDGET_K}")
    print(f"  OPRO steps:       {config.OPRO_STEPS}")
    print(f"  Matrix prompts:   {config.NUM_PROMPTS}")
    print("=" * 70)

    start_time = time.time()

    # ── Step 1: Check Ollama ──
    print("\n[Step 1] Checking Ollama connection...")
    from ollama_client import check_ollama_running
    if not check_ollama_running():
        print("\nPlease start Ollama and pull the required models. Exiting.")
        return

    # ── Step 2: Load Data ──
    print("\n[Step 2] Loading GSM8K data...")
    from data_loader import load_gsm8k, split_pool_test
    questions = load_gsm8k(config.NUM_QUESTIONS)
    pool, test = split_pool_test(questions)

    # ── Step 3: Build or Load Matrix ──
    if args.skip_matrix and os.path.exists(args.matrix_path):
        print(f"\n[Step 3] Loading pre-built matrix from {args.matrix_path}")
        from matrix_builder import load_matrix
        matrix = load_matrix(args.matrix_path)
    else:
        print("\n[Step 3] Building prompt × question matrix...")
        print("  This is the expensive step. Go get coffee.")
        from prompt_templates import get_prompt_templates
        from matrix_builder import build_matrix, save_matrix

        templates = get_prompt_templates()[:config.NUM_PROMPTS]
        matrix = build_matrix(pool, templates)
        save_matrix(matrix, os.path.join(config.RESULTS_DIR, "matrix.npy"))

    # ── Step 4: Compute Signals ──
    print("\n[Step 4] Computing signals from matrix...")
    from signals import compute_all_signals
    signals = compute_all_signals(matrix)

    # ── Step 5: Compute Similarity Matrix ──
    print("\n[Step 5] Computing similarity matrix...")
    from sess_selector import compute_similarity_matrix
    sim_matrix = compute_similarity_matrix(pool)

    # ── Step 6: Select Subsets ──
    print("\n[Step 6] Running SESS subset selection...")
    from sess_selector import select_subsets
    subsets = select_subsets(pool, signals, sim_matrix)

    if args.skip_opro:
        print("\n[Skipping OPRO] Saving subset analysis only.")
        from evaluator import save_results
        save_results({}, {}, signals, subsets)
        elapsed = time.time() - start_time
        print(f"\nTotal time: {elapsed/60:.1f} minutes")
        return

    # ── Step 7: Run OPRO on Each Subset ──
    print("\n[Step 7] Running OPRO optimization on each subset...")
    from optimizer import run_opro
    import json

    opro_methods = getattr(config, 'OPRO_METHODS', None)
    opro_cache_path = os.path.join(config.RESULTS_DIR, "opro_cache.json")

    # Load previously completed OPRO results
    optimization_results = {}
    if os.path.exists(opro_cache_path):
        with open(opro_cache_path) as f:
            optimization_results = json.load(f)
        print(f"  Loaded {len(optimization_results)} cached OPRO results")

    for method_name, indices in subsets.items():
        if opro_methods and method_name not in opro_methods:
            print(f"\n  Skipping OPRO for '{method_name}' (not in OPRO_METHODS)")
            continue
        if not indices:
            print(f"\n  Skipping '{method_name}' (empty subset)")
            continue
        if method_name in optimization_results:
            print(f"\n  '{method_name}' already cached, skipping")
            continue

        print(f"\n{'─'*60}")
        print(f"Optimizing with: {method_name} ({len(indices)} questions)")
        print(f"{'─'*60}")

        eval_questions = [pool[i] for i in indices]

        result = run_opro(eval_questions, label=method_name)
        optimization_results[method_name] = result

        # Save after each method completes
        with open(opro_cache_path, "w") as f:
            json.dump(optimization_results, f, indent=2, default=str)
        print(f"  Saved '{method_name}' result to cache")

    # ── Step 8: Final Evaluation ──
    print("\n[Step 8] Evaluating best prompts on held-out test set...")
    from evaluator import evaluate_and_report, save_results

    report = evaluate_and_report(
        optimization_results, test,
        signals=signals, subsets=subsets
    )

    # ── Save Everything ──
    save_results(report, optimization_results, signals, subsets)

    elapsed = time.time() - start_time
    print(f"\nTotal pipeline time: {elapsed/60:.1f} minutes")
    print(f"Results saved to {config.RESULTS_DIR}/")


if __name__ == "__main__":
    main()
