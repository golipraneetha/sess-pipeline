"""
Configuration for the SESS pipeline.
Adjust these settings based on your hardware and requirements.
"""

# ── Ollama Settings (legacy, unused by mlx_client) ──
OLLAMA_BASE_URL = "http://localhost:11434"

# ── MLX Model Settings ──
# Llama-3.1-8B-Instruct as scorer/target (4.5GB). Optimizer is Qwen3-14B
# (8.3GB) rather than the paper's gpt-oss-120b/gpt-oss-20b: gpt-oss-20b
# (12.1GB) left only ~2-4GB of headroom on this 16GB machine and MLX itself
# warned it was close to the recommended memory ceiling. Qwen3-14B is a full
# generation newer than Qwen2.5-14B at the same footprint, so it's a quality
# upgrade at a safer memory size. mlx_client still evicts/reloads between
# optimizer and target/scorer calls rather than keeping both resident, to
# bound peak memory to one model at a time (see _MAX_RESIDENT_MODELS).
SCORER_MODEL = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
OPTIMIZER_MODEL = "mlx-community/Qwen3-14B-4bit"
TARGET_MODEL = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
TEMPERATURE = 0.0                 # 0 for deterministic scoring
OPTIMIZER_TEMPERATURE = 1.0       # Matches original SESS optimizer_temperature default
OPTIMIZER_TOP_P = 0.95            # Matches original SESS nucleus sampling for candidate generation

# ── Response Cache ──
# Caches deterministic (temperature == 0) Ollama calls to disk, keyed by
# (model, prompt, system, temperature, max_tokens). Calls at OPTIMIZER_TEMPERATURE
# are never cached so OPRO candidate generation stays creative/non-repeating.
# Shared across seeds/results-dirs on purpose: re-running with a different
# --seed often re-evaluates the same (model, prompt, question) combination,
# and a crashed run can be resumed near-instantly since finished calls replay
# from cache instead of re-querying Ollama.
USE_CACHE = True
CACHE_DIR = "cache"

# ── Dataset Settings ──
NUM_QUESTIONS = 70                # Questions to load from GSM8K pool
TEST_SIZE = 20                    # Held-out test questions
POOL_SIZE = 50                    # Pool to select from (NUM_QUESTIONS - TEST_SIZE)

# ── Matrix Building ──
NUM_PROMPTS = 6                   # Number of diverse prompts for the matrix
MAX_TOKENS_ANSWER = 512           # Max tokens for model answers
ANSWER_EXTRACT_TIMEOUT = 5        # Seconds to wait for answer extraction
PARALLEL_CALLS = 4                # Legacy; batched generation replaced threading
MAX_BATCH_SIZE = 32                # Cap per mlx_lm.batch_generate() call. Measured on this
                                   # 16GB M4: batch=52 succeeds, batch=56 hits a hard Metal
                                   # OOM crash (uncatchable in Python). 32 leaves real margin.

# ── SESS Selection ──
BUDGET_K = 15                     # How many questions to select
SIMILARITY_ALPHA = 0.9            # Blend: alpha * dense + (1-alpha) * tfidf (matches original SESS)
LAMBDA_WREP = 0.5                 # Balance: coverage vs difficulty/discrimination
FLOOR_THRESHOLD = 0.10            # Remove questions below this pass rate
CEILING_THRESHOLD = 0.90          # Remove questions above this pass rate
MIDRANGE_LOW = 0.30               # Mid-range filter lower bound
MIDRANGE_HIGH = 0.70              # Mid-range filter upper bound

# ── OPRO Optimization ──
OPRO_STEPS = 3                    # Number of optimization steps
OPRO_CANDIDATES_PER_STEP = 1      # Candidate prompts generated per step
OPRO_HISTORY_SIZE = 10            # How many (prompt, score) pairs to show OPRO
OPRO_METHODS = [                  # Which subset methods to run OPRO on
    "random",                     # no-selection baseline
    "sess_rep",                   # coverage only (original SESS)
    "sess_wrep_difficulty",       # coverage + difficulty weight (original SESS)
    "sess_wrep_discrimination",   # coverage + r_pb weight (ours)
    "sess_wrep_disc_var",         # coverage + disc/variance blend (ours)
    "least_confident",            # pure confidence ranking, no FL (original SESS)
    "top_discrimination",         # pure r_pb ranking, no FL (ours, ablation)
    "top_disc_var",               # pure disc/variance ranking, no FL (ours, ablation)
]

# ── Embedding ──
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Sentence transformer for similarity

# ── Reproducibility ──
RANDOM_SEED = 42                  # Threaded through data shuffle, pool/test split,
                                  # and the random baseline in sess_selector.
                                  # Vary this across runs to get error bars.

# ── Output ──
RESULTS_DIR = "results"
VERBOSE = True                    # Print progress
