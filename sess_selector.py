"""
SESS Submodular Evaluation Subset Selection.

Implements facility-location based submodular greedy selection
with multiple weighting strategies.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import config


def compute_similarity_matrix(questions: list[dict],
                              alpha: float = None) -> np.ndarray:
    """
    Compute blended similarity matrix: alpha * dense + (1-alpha) * tfidf.

    Args:
        questions: list of {"question": str, ...}
        alpha: blend weight (default from config)

    Returns:
        Similarity matrix of shape (N, N), values in [0, 1]
    """
    alpha = alpha if alpha is not None else config.SIMILARITY_ALPHA
    texts = [q["question"] for q in questions]
    n = len(texts)

    print(f"\nComputing similarity matrix for {n} questions...")

    # ── Dense embeddings ──
    try:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer(config.EMBEDDING_MODEL)
        embeddings = embedder.encode(texts, show_progress_bar=False,
                                     normalize_embeddings=True)
        # Cosine similarity (embeddings are normalized)
        M_dense = embeddings @ embeddings.T
    except Exception:
        print("  [WARNING] sentence-transformers unavailable. Using TF-IDF only.")
        alpha = 0.0
        M_dense = np.zeros((n, n))

    # ── TF-IDF similarity ──
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)
    M_tfidf = (tfidf_matrix @ tfidf_matrix.T).toarray()

    # ── Blend ──
    M = alpha * M_dense + (1 - alpha) * M_tfidf

    # Ensure non-negative and self-similarity = 1
    M = np.clip(M, 0, None)
    np.fill_diagonal(M, 1.0)

    print(f"  Similarity matrix computed. Shape: {M.shape}")
    print(f"  Blend: {alpha:.1f} dense + {1-alpha:.1f} TF-IDF")
    return M


def sess_greedy_select(sim_matrix: np.ndarray,
                       weights: np.ndarray = None,
                       candidate_indices: np.ndarray = None,
                       budget: int = None,
                       lam: float = None) -> list[int]:
    """
    Greedy submodular maximization for weighted facility location.

    F_wrep(S) = Σ_i max_{j∈S} w(j) · sim(i, j)

    This is monotone submodular, so greedy gives (1 - 1/e) ≈ 63% approximation.

    Args:
        sim_matrix: (N, N) similarity matrix over the FULL pool
        weights: (N,) per-question weights (difficulty, discrimination, etc.)
                 If None, uniform weights (pure coverage = F_rep)
        candidate_indices: indices eligible for selection (after filtering)
                          If None, all indices are eligible
        budget: number of questions to select
        lam: blend parameter for coverage vs weights

    Returns:
        List of selected question indices (into the original pool)
    """
    budget = budget or config.BUDGET_K
    lam = lam if lam is not None else config.LAMBDA_WREP
    N = sim_matrix.shape[0]

    # Default: all indices are candidates
    if candidate_indices is None:
        candidate_indices = np.arange(N)
    candidates = set(candidate_indices.tolist())

    # Default: uniform weights
    if weights is None:
        w = np.ones(N)
    else:
        # Normalize weights to [0, 1]
        w_min, w_max = weights[candidate_indices].min(), weights[candidate_indices].max()
        w = np.zeros(N)
        if w_max > w_min:
            for idx in candidate_indices:
                w[idx] = (weights[idx] - w_min) / (w_max - w_min)
        else:
            w[candidate_indices] = 1.0

        # Blend: (1 - lam) + lam * w  (ensures w >= (1-lam) > 0)
        w = (1 - lam) + lam * w

    # Weighted similarity: W[i][j] = w[j] * sim[i][j]
    W = sim_matrix * w[np.newaxis, :]

    # Track max weighted similarity to selected set for each pool element
    max_sim_to_selected = np.full(N, -np.inf)
    selected = []

    budget = min(budget, len(candidates))

    for step in range(budget):
        best_gain = -np.inf
        best_idx = -1

        for j in candidates:
            # Marginal gain: how much does adding j increase coverage?
            # For each pool element i: gain_i = max(0, W[i][j] - current_max[i])
            gains = np.maximum(0, W[:, j] - max_sim_to_selected)
            total_gain = gains.sum()

            if total_gain > best_gain:
                best_gain = total_gain
                best_idx = j

        if best_idx < 0:
            break

        # Add best element
        selected.append(best_idx)
        candidates.discard(best_idx)

        # Update max similarities
        max_sim_to_selected = np.maximum(max_sim_to_selected, W[:, best_idx])

    return selected


def select_subsets(pool: list[dict], signals, sim_matrix: np.ndarray,
                   budget: int = None, seed: int = None) -> dict:
    """
    Run all selection methods and return their selected indices.

    Methods:
        1. random: random baseline
        2. sess_rep: coverage only (F_rep)
        3. sess_wrep_difficulty: coverage + difficulty weight
        4. sess_wrep_discrimination: coverage + r_pb weight (our extension)
        5. midrange: simple 30-70% pass rate filter + random

    Returns:
        dict mapping method name to list of selected indices
    """
    budget = budget or config.BUDGET_K
    seed = seed if seed is not None else config.RANDOM_SEED
    N = len(pool)

    # Get filtered candidate indices
    filtered_indices = np.where(
        signals.floor_ceil_mask & (signals.discrimination >= 0)
    )[0]

    # Fall back to all questions if filter is too aggressive
    if len(filtered_indices) < budget:
        print(f"  [WARNING] Only {len(filtered_indices)} questions passed filter (need {budget}). Using full pool.")
        filtered_indices = np.arange(N)

    print(f"\n{'='*60}")
    print(f"SUBSET SELECTION (budget k={budget})")
    print(f"{'='*60}")
    print(f"Pool size: {N}")
    print(f"Candidates after filter: {len(filtered_indices)}")

    subsets = {}

    # ── 1. Random Baseline ──
    rng = np.random.RandomState(seed)
    subsets["random"] = rng.choice(N, size=min(budget, N), replace=False).tolist()
    print(f"\n1. Random: {len(subsets['random'])} questions selected")

    # ── 2. SESS-rep (pure coverage, no weights) ──
    subsets["sess_rep"] = sess_greedy_select(
        sim_matrix, weights=None,
        candidate_indices=filtered_indices, budget=budget
    )
    print(f"2. SESS-rep (coverage): {len(subsets['sess_rep'])} questions selected")

    # ── 3. SESS-wrep with difficulty weight ──
    subsets["sess_wrep_difficulty"] = sess_greedy_select(
        sim_matrix, weights=signals.difficulty,
        candidate_indices=filtered_indices, budget=budget
    )
    print(f"3. SESS-wrep (difficulty): {len(subsets['sess_wrep_difficulty'])} questions selected")

    # ── 4. SESS-wrep with discrimination weight (OUR EXTENSION) ──
    # Use r_pb as weight instead of difficulty
    disc_weights = np.clip(signals.discrimination, 0, None)  # floor at 0
    subsets["sess_wrep_discrimination"] = sess_greedy_select(
        sim_matrix, weights=disc_weights,
        candidate_indices=filtered_indices, budget=budget
    )
    print(f"4. SESS-wrep (discrimination): {len(subsets['sess_wrep_discrimination'])} questions selected")

    # ── 5. SESS-wrep with score variance ──
    subsets["sess_wrep_variance"] = sess_greedy_select(
        sim_matrix, weights=signals.score_variance,
        candidate_indices=filtered_indices, budget=budget
    )
    print(f"5. SESS-wrep (variance): {len(subsets['sess_wrep_variance'])} questions selected")

    # ── 6. SESS-wrep with combined disc+variance ──
    disc_norm = np.clip(signals.discrimination, 0, None)
    var_norm = signals.score_variance.copy()
    if disc_norm.max() > 0:
        disc_norm = disc_norm / disc_norm.max()
    if var_norm.max() > 0:
        var_norm = var_norm / var_norm.max()
    combined_weights = 0.5 * disc_norm + 0.5 * var_norm
    subsets["sess_wrep_disc_var"] = sess_greedy_select(
        sim_matrix, weights=combined_weights,
        candidate_indices=filtered_indices, budget=budget
    )
    print(f"6. SESS-wrep (disc+var): {len(subsets['sess_wrep_disc_var'])} questions selected")

    # ── 7. Mid-Range Filter Baseline ──
    midrange_indices = np.where(signals.midrange_mask)[0]
    if len(midrange_indices) >= budget:
        # Pick top-k by discrimination within mid-range
        disc_in_range = signals.discrimination[midrange_indices]
        top_k_local = np.argsort(disc_in_range)[::-1][:budget]
        subsets["midrange_disc"] = midrange_indices[top_k_local].tolist()
    else:
        subsets["midrange_disc"] = midrange_indices.tolist()
    print(f"5. Mid-range + disc: {len(subsets['midrange_disc'])} questions selected")

    # ── Print subset quality metrics ──
    print(f"\nSubset Quality Comparison:")
    print(f"{'Method':<28} {'Avg Disc':>10} {'Avg Pass':>10} {'Sum r_pb':>10}")
    print(f"{'-'*58}")
    for name, indices in subsets.items():
        avg_disc = signals.discrimination[indices].mean()
        avg_pass = signals.pass_rates[indices].mean()
        total_disc = signals.discrimination[indices].sum()
        print(f"{name:<28} {avg_disc:>10.3f} {avg_pass:>10.3f} {total_disc:>10.2f}")

    return subsets
