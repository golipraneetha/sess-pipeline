"""
Compute all selection signals from the prompt × question matrix.

Three signals from one matrix:
  - Multi-prompt confidence (column means) → how hard is each question
  - Point-biserial discrimination (corrected r_pb) → does it separate good from bad prompts  
  - Floor/ceiling filter → remove uninformative extremes
"""

import numpy as np
from dataclasses import dataclass
import config


@dataclass
class QuestionSignals:
    """All computed signals for the question pool."""
    pass_rates: np.ndarray          # shape (num_questions,) — column means
    difficulty: np.ndarray          # 1 - pass_rate
    discrimination: np.ndarray     # corrected point-biserial r_pb
    score_variance: np.ndarray     # p*(1-p) — prompt sensitivity
    prompt_scores: np.ndarray      # shape (num_prompts,) — row means
    floor_ceil_mask: np.ndarray    # True = keep (passes floor/ceiling filter)
    midrange_mask: np.ndarray      # True = in 30-70% band


def compute_all_signals(matrix: np.ndarray) -> QuestionSignals:
    """
    Compute all signals from the prompt × question binary matrix.

    Args:
        matrix: shape (num_prompts, num_questions), binary

    Returns:
        QuestionSignals with all computed values
    """
    num_prompts, num_questions = matrix.shape
    print(f"\nComputing signals from {num_prompts}×{num_questions} matrix...")

    # ── 1. Multi-Prompt Confidence (read columns) ──
    # For each question: what fraction of prompts got it right?
    pass_rates = matrix.mean(axis=0)  # shape: (num_questions,)
    difficulty = 1.0 - pass_rates

    # ── 2. Overall Prompt Scores (read rows) ──
    # For each prompt: what fraction of questions did it get right?
    prompt_scores = matrix.mean(axis=1)  # shape: (num_prompts,)

    # ── 3. Point-Biserial Discrimination (corrected r_pb) ──
    # For each question j:
    #   r_pb(j) = Pearson_correlation(column_j, corrected_total_scores)
    #   where corrected_total = sum of all OTHER columns (exclude j)
    discrimination = np.zeros(num_questions)

    for j in range(num_questions):
        item_scores = matrix[:, j].astype(float)  # binary: did each prompt get j right?

        # Corrected total: sum of all questions EXCEPT j (prevents self-correlation)
        total_minus_j = matrix.sum(axis=1) - matrix[:, j]
        total_minus_j = total_minus_j.astype(float)

        # Handle edge cases: if all prompts got j right or all wrong, r_pb = 0
        if item_scores.std() == 0 or total_minus_j.std() == 0:
            discrimination[j] = 0.0
        else:
            # Pearson correlation between binary item and corrected total
            correlation_matrix = np.corrcoef(item_scores, total_minus_j)
            discrimination[j] = correlation_matrix[0, 1]

    # ── 4. Floor/Ceiling Filter ──
    floor_ceil_mask = (
        (pass_rates >= config.FLOOR_THRESHOLD) &
        (pass_rates <= config.CEILING_THRESHOLD)
    )

    # ── 5. Mid-Range Filter ──
    midrange_mask = (
        (pass_rates >= config.MIDRANGE_LOW) &
        (pass_rates <= config.MIDRANGE_HIGH)
    )

    score_variance = pass_rates * (1.0 - pass_rates)

    signals = QuestionSignals(
        pass_rates=pass_rates,
        difficulty=difficulty,
        discrimination=discrimination,
        score_variance=score_variance,
        prompt_scores=prompt_scores,
        floor_ceil_mask=floor_ceil_mask,
        midrange_mask=midrange_mask,
    )

    _print_summary(signals)
    return signals


def _print_summary(signals: QuestionSignals):
    """Print a summary of computed signals."""
    n = len(signals.pass_rates)
    n_floor_ceil = signals.floor_ceil_mask.sum()
    n_midrange = signals.midrange_mask.sum()

    print(f"\n{'='*60}")
    print(f"SIGNAL SUMMARY ({n} questions)")
    print(f"{'='*60}")

    print(f"\nPass Rates (multi-prompt confidence):")
    print(f"  Range: {signals.pass_rates.min():.2f} – {signals.pass_rates.max():.2f}")
    print(f"  Mean:  {signals.pass_rates.mean():.2f}")
    print(f"  Floor (< {config.FLOOR_THRESHOLD}): {(signals.pass_rates < config.FLOOR_THRESHOLD).sum()} questions")
    print(f"  Ceiling (> {config.CEILING_THRESHOLD}): {(signals.pass_rates > config.CEILING_THRESHOLD).sum()} questions")
    print(f"  After floor/ceiling filter: {n_floor_ceil} questions remain")

    print(f"\nDiscrimination (point-biserial r_pb):")
    print(f"  Range: {signals.discrimination.min():.3f} – {signals.discrimination.max():.3f}")
    print(f"  Mean:  {signals.discrimination.mean():.3f}")
    print(f"  Negative r_pb (anomalous): {(signals.discrimination < 0).sum()} questions")
    print(f"  High r_pb (> 0.25): {(signals.discrimination > 0.25).sum()} questions")

    print(f"\nPrompt Quality Spread:")
    print(f"  Range: {signals.prompt_scores.min():.2f} – {signals.prompt_scores.max():.2f}")
    print(f"  Quality spread: {signals.prompt_scores.max() - signals.prompt_scores.min():.2f}")

    print(f"\nMid-Range Filter ({config.MIDRANGE_LOW}–{config.MIDRANGE_HIGH}): {n_midrange} questions")
    print(f"{'='*60}")


def get_filtered_indices(signals: QuestionSignals, method: str = "floor_ceiling") -> np.ndarray:
    """
    Get question indices that pass the specified filter.

    Args:
        signals: computed signals
        method: "floor_ceiling" (10-90%) or "midrange" (30-70%)

    Returns:
        array of question indices that pass the filter
    """
    if method == "floor_ceiling":
        mask = signals.floor_ceil_mask
    elif method == "midrange":
        mask = signals.midrange_mask
    else:
        mask = np.ones(len(signals.pass_rates), dtype=bool)

    # Also remove negative discrimination (anomalous items)
    mask = mask & (signals.discrimination >= 0)

    return np.where(mask)[0]
