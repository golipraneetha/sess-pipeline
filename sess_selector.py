"""
SESS Submodular Evaluation Subset Selection.

Implements facility-location based submodular greedy selection
with multiple weighting strategies.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import config


def _row_minmax_normalize(M: np.ndarray) -> np.ndarray:
    """Row-wise min-max normalization, matching the original SESS preprocessing."""
    mn = M.min(axis=1, keepdims=True)
    mx = M.max(axis=1, keepdims=True)
    return (M - mn) / (mx - mn + 1e-8)


def compute_similarity_matrix(questions: list[dict],
                              alpha: float = None) -> np.ndarray:
    """
    Compute blended similarity matrix: alpha * dense + (1-alpha) * tfidf.

    Matches the original SESS preprocessing: cosine similarity is remapped
    from [-1, 1] to [0, 1], both components are row-wise min-max normalized,
    and sqrt is applied to TF-IDF to smooth its distribution before blending.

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
        # Cosine similarity is in [-1, 1]; remap to [0, 1]
        cos_matrix = embeddings @ embeddings.T
        M_dense = (cos_matrix + 1.0) / 2.0
    except Exception:
        print("  [WARNING] sentence-transformers unavailable. Using TF-IDF only.")
        alpha = 0.0
        M_dense = np.zeros((n, n))

    # ── TF-IDF similarity ──
    # Matches original SESS's TfidfVectorizer call exactly: no max_features cap,
    # no stop-word removal, and a token pattern that keeps single-char tokens
    # (sklearn's default token_pattern requires 2+ chars).
    vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r'\b\w+\b')
    tfidf_matrix = vectorizer.fit_transform(texts)
    M_tfidf = (tfidf_matrix @ tfidf_matrix.T).toarray()

    # ── Row-wise min-max normalization, then smooth TF-IDF with sqrt ──
    M_dense_norm = _row_minmax_normalize(M_dense)
    M_tfidf_norm = _row_minmax_normalize(M_tfidf)
    M_tfidf_norm_sqrt = np.sqrt(M_tfidf_norm)

    # ── Blend ──
    M = alpha * M_dense_norm + (1 - alpha) * M_tfidf_norm_sqrt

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

    F_wrep(S) = Σ_i w(i) · max_{j∈S} sim(i, j)

    The weight is on the covered point i (matches the original SESS
    confidence_weighted_representative_subset), not on the candidate j —
    it rewards selecting S such that high-weight points get covered well,
    regardless of which selected point provides that coverage.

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

    # Weighted similarity: W[i][j] = sim[i][j] * w[j] (weight on the covered point j).
    # sim_matrix is NOT symmetric after row-wise min-max normalization, so the
    # axis matters: candidates must be read by ROW (sim_matrix[candidate, :] is
    # "candidate's similarity to every point"), with weights applied along that
    # same row's column axis — exactly matching the original SESS
    # _weighted_greedy_subset_selection, which does `row_i = M[i]` then
    # `(weights * gain_vector).sum()`.
    W = sim_matrix * w[np.newaxis, :]

    # Track max weighted similarity to selected set for each pool element.
    # Must start at 0, not -inf: similarities are non-negative, and -inf would
    # make every candidate's first-step gain infinite (all ties), making the
    # very first pick arbitrary instead of the true facility-location optimum.
    max_sim_to_selected = np.zeros(N)
    selected = []

    budget = min(budget, len(candidates))

    for step in range(budget):
        best_gain = -np.inf
        best_idx = -1

        for j in candidates:
            # Marginal gain: how much does adding candidate j increase coverage?
            # For each pool element i (covered point): gain_i = max(0, W[j][i] - current_max[i])
            gains = np.maximum(0, W[j, :] - max_sim_to_selected)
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
        max_sim_to_selected = np.maximum(max_sim_to_selected, W[best_idx, :])

    return selected


def least_confident_select(confidence_scores: np.ndarray,
                           candidate_indices: np.ndarray,
                           budget: int = None) -> list[int]:
    """
    Pure confidence ranking, matching the original SESS's least_confident_subset
    exactly: NO facility location / diversity term at all — just sort
    candidates ascending by confidence (most negative log-likelihood = least
    confident first) and take the bottom-budget.
    """
    budget = budget or config.BUDGET_K
    budget = min(budget, len(candidate_indices))
    candidate_scores = confidence_scores[candidate_indices]
    order = np.argsort(candidate_scores)  # ascending: least confident first
    selected = candidate_indices[order[:budget]]
    return selected.tolist()


def top_k_select(weights: np.ndarray, candidate_indices: np.ndarray,
                 budget: int = None) -> list[int]:
    """
    Pure ranking baseline: select the top-budget candidates by raw weight,
    with no facility-location / diversity term at all. Pairs with the
    matching sess_wrep_* method to isolate how much the coverage/diversity
    term contributes on top of the signal alone (e.g. top_discrimination
    vs sess_wrep_discrimination).
    """
    budget = budget or config.BUDGET_K
    budget = min(budget, len(candidate_indices))
    candidate_weights = weights[candidate_indices]
    order = np.argsort(candidate_weights)[::-1]  # descending: highest weight first
    selected = candidate_indices[order[:budget]]
    return selected.tolist()


def select_subsets(pool: list[dict], signals, sim_matrix: np.ndarray,
                   budget: int = None, seed: int = None,
                   confidence_scores: np.ndarray = None) -> dict:
    """
    Run all selection methods and return their selected indices.

    Methods:
        1. random: random baseline
        2. sess_rep: coverage only (F_rep)
        3. sess_wrep_difficulty: coverage + difficulty weight
        4. sess_wrep_discrimination: coverage + r_pb weight (our extension)
        5. sess_wrep_disc_var: coverage + 50/50 disc+variance blend (our extension)
        6. least_confident: pure confidence ranking (matches original SESS,
           no facility location)
        7. top_discrimination: pure r_pb ranking, no facility location
           (our extension; ablation pair for sess_wrep_discrimination)
        8. top_disc_var: pure disc+variance ranking, no facility location
           (our extension; ablation pair for sess_wrep_disc_var)
        9. midrange_disc: simple 30-70% pass rate filter + top discrimination

    Args:
        confidence_scores: (N,) per-pool-question average log-likelihood of
            the gold answer under the scorer model (see
            mlx_client.compute_confidence_batch). Required for
            least_confident; skipped if None.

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

    # ── 5. SESS-wrep with combined disc+variance ──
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
    print(f"5. SESS-wrep (disc+var): {len(subsets['sess_wrep_disc_var'])} questions selected")

    # ── 6. Least Confident (matches original SESS, no facility location) ──
    if confidence_scores is not None:
        subsets["least_confident"] = least_confident_select(
            confidence_scores, filtered_indices, budget=budget
        )
        print(f"6. Least confident: {len(subsets['least_confident'])} questions selected")

    # ── 7. Top-discrimination (pure ranking, no facility location) ──
    # Ablation pair for sess_wrep_discrimination: isolates how much the
    # coverage/diversity term adds on top of the discrimination signal alone.
    subsets["top_discrimination"] = top_k_select(
        disc_weights, filtered_indices, budget=budget
    )
    print(f"7. Top-discrimination (no FL): {len(subsets['top_discrimination'])} questions selected")

    # ── 8. Top-disc+var (pure ranking, no facility location) ──
    # Same ablation as #7, for the combined disc+variance signal.
    subsets["top_disc_var"] = top_k_select(
        combined_weights, filtered_indices, budget=budget
    )
    print(f"8. Top-disc+var (no FL): {len(subsets['top_disc_var'])} questions selected")

    # ── 9. Mid-Range Filter Baseline ──
    midrange_indices = np.where(signals.midrange_mask)[0]
    if len(midrange_indices) >= budget:
        # Pick top-k by discrimination within mid-range
        disc_in_range = signals.discrimination[midrange_indices]
        top_k_local = np.argsort(disc_in_range)[::-1][:budget]
        subsets["midrange_disc"] = midrange_indices[top_k_local].tolist()
    else:
        subsets["midrange_disc"] = midrange_indices.tolist()
    print(f"9. Mid-range + disc: {len(subsets['midrange_disc'])} questions selected")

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
