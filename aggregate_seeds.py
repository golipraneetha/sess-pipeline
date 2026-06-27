#!/usr/bin/env python3
"""
Aggregate `final_report.json` from multiple per-seed result directories,
compute mean +/- bootstrap CI per method, and run paired Wilcoxon
signed-rank tests of each method against chosen baselines.

Typical workflow:

    for s in 1 2 3 4 5; do
        python run_pipeline.py --seed $s --results-dir results-seed-$s
    done
    python aggregate_seeds.py results-seed-* --baselines random sess_rep

Outputs a table to stdout plus aggregate.json into the first matched
directory's parent (or --out).
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np


def bootstrap_ci(values: list[float], n_boot: int = 10_000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Return (lo, hi) percentile bootstrap CI of the mean."""
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    boots = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return lo, hi


def wilcoxon_signed_rank(a: list[float], b: list[float]) -> dict:
    """
    Paired Wilcoxon signed-rank test (a > b alternative).
    Returns dict with statistic, p_value, n_pairs, mean_diff.
    Falls back to a manual implementation if scipy is unavailable.
    """
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nonzero = diffs[diffs != 0]
    n = len(nonzero)
    result = {"n_pairs": int(n), "mean_diff": float(diffs.mean())}

    if n < 2:
        result.update({"statistic": float("nan"), "p_value": float("nan"),
                       "note": "too few non-tied pairs"})
        return result

    try:
        from scipy.stats import wilcoxon
        stat, p = wilcoxon(a, b, alternative="greater", zero_method="wilcox")
        result.update({"statistic": float(stat), "p_value": float(p)})
        return result
    except ImportError:
        pass

    # Manual fallback (two-sided), warn the user.
    ranks = np.argsort(np.argsort(np.abs(nonzero))) + 1
    signed = ranks * np.sign(nonzero)
    w_plus = signed[signed > 0].sum()
    w_minus = -signed[signed < 0].sum()
    # Normal approximation
    mean_w = n * (n + 1) / 4
    sd_w = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (min(w_plus, w_minus) - mean_w) / sd_w if sd_w > 0 else 0.0
    # Two-sided p from standard normal (rough; install scipy for proper one-sided)
    from math import erf, sqrt
    p_two = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
    result.update({
        "statistic": float(min(w_plus, w_minus)),
        "p_value": float(p_two),
        "note": "scipy unavailable; two-sided normal-approx p-value",
    })
    return result


def load_reports(dirs: list[str]) -> dict[str, list[dict]]:
    """Return {method_name: [per_seed_result_dict, ...]}."""
    out: dict[str, list[dict]] = defaultdict(list)
    for d in dirs:
        report_path = os.path.join(d, "final_report.json")
        if not os.path.exists(report_path):
            print(f"  [skip] {report_path} not found", file=sys.stderr)
            continue
        with open(report_path) as f:
            report = json.load(f)
        for method, vals in report.items():
            out[method].append({"_dir": d, **vals})
    return out


def parse_args():
    p = argparse.ArgumentParser(
        description="Aggregate multi-seed SESS pipeline results.")
    p.add_argument("dirs", nargs="+",
                   help="Per-seed result directories (e.g. results-seed-*).")
    p.add_argument("--baselines", nargs="*",
                   default=["random", "sess_rep", "sess_wrep_difficulty"],
                   help="Methods to test every other method against.")
    p.add_argument("--metric", default="test_score",
                   help="Field in final_report.json to aggregate "
                        "(default: test_score).")
    p.add_argument("--out", default=None,
                   help="Where to write aggregate.json (default: ./aggregate.json).")
    return p.parse_args()


def main():
    args = parse_args()

    # Expand globs that the shell didn't (Windows / single-quoted args).
    dirs: list[str] = []
    for d in args.dirs:
        if any(ch in d for ch in "*?["):
            dirs.extend(sorted(glob.glob(d)))
        else:
            dirs.append(d)
    dirs = [d for d in dirs if os.path.isdir(d)]

    if not dirs:
        print("No result directories found.", file=sys.stderr)
        sys.exit(1)

    print(f"Aggregating across {len(dirs)} runs:")
    for d in dirs:
        print(f"  - {d}")

    reports = load_reports(dirs)
    if not reports:
        print("No final_report.json files found.", file=sys.stderr)
        sys.exit(1)

    # Per-method aggregate.
    methods = sorted(reports.keys())
    per_method_scores: dict[str, list[float]] = {}
    summary = {}

    print(f"\n{'='*78}")
    print(f"AGGREGATE - {args.metric} across {len(dirs)} seeds")
    print(f"{'='*78}")
    print(f"{'Method':<28} {'n':>3} {'mean':>8} {'std':>8} "
          f"{'95% CI':>20}")
    print("-" * 78)

    for m in methods:
        vals = [r[args.metric] for r in reports[m] if args.metric in r]
        if not vals:
            continue
        per_method_scores[m] = vals
        mean, std = float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        lo, hi = bootstrap_ci(vals)
        summary[m] = {
            "n": len(vals), "mean": mean, "std": std,
            "ci95_lo": lo, "ci95_hi": hi,
            "per_seed": vals,
        }
        print(f"{m:<28} {len(vals):>3} {mean:>8.3f} {std:>8.3f} "
              f"  [{lo:.3f}, {hi:.3f}]")

    # Pairwise Wilcoxon: each method vs each baseline.
    available_baselines = [b for b in args.baselines if b in per_method_scores]
    missing = set(args.baselines) - set(available_baselines)
    if missing:
        print(f"\n[warning] baselines not found in reports: {sorted(missing)}",
              file=sys.stderr)

    pairwise = {}
    if available_baselines:
        print(f"\n{'='*78}")
        print(f"PAIRED WILCOXON SIGNED-RANK (method > baseline)")
        print(f"{'='*78}")
        print(f"{'method':<28} {'baseline':<24} {'mean_diff':>9} {'p-value':>10} {'n':>3}")
        print("-" * 78)
        for m in methods:
            if m not in per_method_scores:
                continue
            for b in available_baselines:
                if m == b:
                    continue
                # Pair runs on matching directory so seeds line up.
                m_by_dir = {r["_dir"]: r[args.metric] for r in reports[m]
                            if args.metric in r}
                b_by_dir = {r["_dir"]: r[args.metric] for r in reports[b]
                            if args.metric in r}
                shared = sorted(set(m_by_dir) & set(b_by_dir))
                if len(shared) < 2:
                    continue
                a_vals = [m_by_dir[d] for d in shared]
                b_vals = [b_by_dir[d] for d in shared]
                res = wilcoxon_signed_rank(a_vals, b_vals)
                pairwise[f"{m}__vs__{b}"] = {**res, "seeds": shared}
                print(f"{m:<28} {b:<24} {res['mean_diff']:>+9.3f} "
                      f"{res['p_value']:>10.4f} {res['n_pairs']:>3}")

    out_path = args.out or os.path.join(os.getcwd(), "aggregate.json")
    with open(out_path, "w") as f:
        json.dump({
            "metric": args.metric,
            "dirs": dirs,
            "summary": summary,
            "pairwise_wilcoxon": pairwise,
        }, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
