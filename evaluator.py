"""
Final evaluation: test optimized prompts on held-out test set.
Compare all methods.
"""

import json
import os
import config
from optimizer import evaluate_prompt


def evaluate_and_report(optimization_results: dict, test_questions: list[dict],
                        signals=None, subsets: dict = None) -> dict:
    """
    Evaluate each method's best prompt on the held-out test set.

    Args:
        optimization_results: dict mapping method_name → OPRO result
        test_questions: held-out test questions
        signals: QuestionSignals (for additional metrics)
        subsets: selected indices per method

    Returns:
        dict with full report
    """
    print(f"\n{'='*70}")
    print(f"FINAL EVALUATION ON HELD-OUT TEST SET ({len(test_questions)} questions)")
    print(f"{'='*70}")

    report = {}

    for method_name, opro_result in optimization_results.items():
        best_prompt = opro_result["best_prompt"]
        eval_score = opro_result["best_score"]

        # Evaluate on held-out test set
        test_score, test_results = evaluate_prompt(best_prompt, test_questions)

        report[method_name] = {
            "eval_score": eval_score,
            "test_score": test_score,
            "best_prompt": best_prompt,
            "num_opro_steps": len(opro_result["history"]),
        }

        # Add subset quality metrics if available
        if signals is not None and subsets is not None and method_name in subsets:
            indices = subsets[method_name]
            report[method_name]["subset_avg_disc"] = float(signals.discrimination[indices].mean())
            report[method_name]["subset_avg_pass"] = float(signals.pass_rates[indices].mean())
            report[method_name]["subset_total_disc"] = float(signals.discrimination[indices].sum())

    # ── Print comparison table ──
    print(f"\n{'Method':<28} {'Eval Score':>12} {'Test Score':>12} {'Gap':>10} {'Avg Disc':>10}")
    print(f"{'-'*72}")

    for method_name, r in sorted(report.items(), key=lambda x: x[1]["test_score"], reverse=True):
        gap = r["test_score"] - r["eval_score"]
        avg_disc = r.get("subset_avg_disc", 0)
        print(f"{method_name:<28} {r['eval_score']:>11.1%} {r['test_score']:>11.1%} "
              f"{gap:>+9.1%} {avg_disc:>10.3f}")

    # ── Print best prompts ──
    print(f"\n{'='*70}")
    print(f"BEST PROMPTS PER METHOD")
    print(f"{'='*70}")

    for method_name, r in sorted(report.items(), key=lambda x: x[1]["test_score"], reverse=True):
        print(f"\n[{method_name}] Test: {r['test_score']:.1%}")
        print(f"  Prompt: {r['best_prompt'][:200]}...")

    # ── Winner ──
    winner = max(report.items(), key=lambda x: x[1]["test_score"])
    print(f"\n{'='*70}")
    print(f"WINNER: {winner[0]} with {winner[1]['test_score']:.1%} test accuracy")
    print(f"{'='*70}")

    return report


def save_results(report: dict, optimization_results: dict,
                 signals=None, subsets: dict = None):
    """Save all results to disk."""
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    # Save report
    report_serializable = {}
    for k, v in report.items():
        report_serializable[k] = {
            key: val for key, val in v.items()
            if isinstance(val, (int, float, str, bool))
        }

    with open(os.path.join(config.RESULTS_DIR, "final_report.json"), "w") as f:
        json.dump(report_serializable, f, indent=2)

    # Save subsets
    if subsets:
        subsets_serializable = {k: [int(i) for i in v] for k, v in subsets.items()}
        with open(os.path.join(config.RESULTS_DIR, "subsets.json"), "w") as f:
            json.dump(subsets_serializable, f, indent=2)

    # Save signals
    if signals:
        signals_dict = {
            "pass_rates": signals.pass_rates.tolist(),
            "difficulty": signals.difficulty.tolist(),
            "discrimination": signals.discrimination.tolist(),
            "prompt_scores": signals.prompt_scores.tolist(),
        }
        with open(os.path.join(config.RESULTS_DIR, "signals.json"), "w") as f:
            json.dump(signals_dict, f, indent=2)

    # Save optimization logs
    opt_logs = {}
    for method, result in optimization_results.items():
        opt_logs[method] = [
            {"prompt": h["prompt"][:300], "score": h["score"]}
            for h in result["history"]
        ]
    with open(os.path.join(config.RESULTS_DIR, "optimization_log.json"), "w") as f:
        json.dump(opt_logs, f, indent=2)

    # Save human-readable report
    with open(os.path.join(config.RESULTS_DIR, "final_report.txt"), "w") as f:
        f.write("SESS PIPELINE RESULTS\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"{'Method':<28} {'Eval Score':>12} {'Test Score':>12}\n")
        f.write("-" * 52 + "\n")
        for method, r in sorted(report.items(), key=lambda x: x[1]["test_score"], reverse=True):
            f.write(f"{method:<28} {r['eval_score']:>11.1%} {r['test_score']:>11.1%}\n")
        f.write("\n\nBEST PROMPTS:\n")
        for method, r in sorted(report.items(), key=lambda x: x[1]["test_score"], reverse=True):
            f.write(f"\n[{method}] Test: {r['test_score']:.1%}\n")
            f.write(f"  {r.get('best_prompt', 'N/A')[:500]}\n")

    print(f"\nResults saved to {config.RESULTS_DIR}/")
