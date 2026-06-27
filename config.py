"""
Configuration for the SESS pipeline.
Adjust these settings based on your hardware and requirements.
"""

# ── Ollama Settings ──
OLLAMA_BASE_URL = "http://localhost:11434"
SCORER_MODEL = "qwen3:1.7b"       # Small model for scoring (fast matrix building)
OPTIMIZER_MODEL = "qwen3:1.7b"    # Same small model for OPRO (faster)
TARGET_MODEL = "qwen3:1.7b"       # Model being optimized (same as scorer)
TEMPERATURE = 0.0                 # 0 for deterministic scoring
OPTIMIZER_TEMPERATURE = 0.7       # Higher for creative prompt generation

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
PARALLEL_CALLS = 4                # Concurrent LLM calls for matrix building

# ── SESS Selection ──
BUDGET_K = 15                     # How many questions to select
SIMILARITY_ALPHA = 0.7            # Blend: alpha * dense + (1-alpha) * tfidf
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
    "sess_rep",
    "sess_wrep_difficulty",
    "sess_wrep_discrimination",
    "sess_wrep_variance",
    "sess_wrep_disc_var",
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
