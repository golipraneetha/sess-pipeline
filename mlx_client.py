"""
MLX-based local inference client for the SESS pipeline.
Drop-in replacement for ollama_client.py: same generate()/check_answer()/
get_cache_stats() signatures, but runs models in-process via Apple's MLX
framework instead of an Ollama server.
"""

import gc
import hashlib
import json
import os
import re
import threading

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm import generate as _mlx_generate
from mlx_lm import batch_generate as _mlx_batch_generate
from mlx_lm.sample_utils import make_sampler

import config

_cache_lock = threading.Lock()
_cache_stats = {"hits": 0, "misses": 0}

_model_lock = threading.Lock()
_model_cache = {}  # model name -> (model, tokenizer), MRU order
_MAX_RESIDENT_MODELS = 1  # target (4.5GB) + optimizer (12.1GB) can't coexist in 16GB; swap instead

# MLX's Metal command queue isn't safely shared across Python threads — calling
# generate() concurrently from a ThreadPoolExecutor can raise "There is no
# Stream(gpu, N) in current thread". Metal compute is serialized on the GPU
# regardless, so a lock costs no real parallelism, it just makes it safe.
_generate_lock = threading.Lock()


def _get_model(name: str):
    with _model_lock:
        if name in _model_cache:
            _model_cache[name] = _model_cache.pop(name)  # bump to MRU
            return _model_cache[name]

        if len(_model_cache) >= _MAX_RESIDENT_MODELS:
            evict_name = next(iter(_model_cache))
            del _model_cache[evict_name]
            gc.collect()
            mx.clear_cache()
            print(f"[mlx_client] Evicted '{evict_name}' to free memory")

        print(f"[mlx_client] Loading '{name}' ...")
        model, tokenizer = load(name)
        _model_cache[name] = (model, tokenizer)
        return model, tokenizer


def _extract_final_channel(text: str) -> str:
    """
    gpt-oss models emit a multi-channel "harmony" format with an analysis
    (chain-of-thought) channel before the actual answer, e.g.:
    "<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>ANSWER"
    Extract just the final-channel content; other models' output passes through unchanged.
    """
    marker = "<|channel|>final<|message|>"
    if marker in text:
        return text.rsplit(marker, 1)[-1].split("<|end|>")[0].strip()
    return text


def get_cache_stats() -> dict:
    """Return cumulative {'hits': n, 'misses': n} for this process."""
    with _cache_lock:
        return dict(_cache_stats)


def _cache_key(model, prompt, system, temperature, max_tokens) -> str:
    payload = json.dumps({
        "model": model, "prompt": prompt, "system": system,
        "temperature": temperature, "max_tokens": max_tokens,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_path(key: str) -> str:
    cache_dir = getattr(config, "CACHE_DIR", "cache")
    shard_dir = os.path.join(cache_dir, key[:2])
    os.makedirs(shard_dir, exist_ok=True)
    return os.path.join(shard_dir, f"{key}.json")


def generate(prompt: str, model: str = None, temperature: float = None,
             max_tokens: int = None, system: str = None,
             use_cache: bool = None) -> str:
    """
    Call a local MLX model and return the response text.

    Deterministic calls (temperature == 0) are cached to disk by default so
    that re-running the pipeline (e.g. after a crash, or with --skip-matrix)
    replays finished calls instantly instead of re-running inference. Pass
    use_cache=False to force a fresh call, or True/False to override the
    temperature-based default.
    """
    model = model or config.TARGET_MODEL
    temperature = temperature if temperature is not None else config.TEMPERATURE
    max_tokens = max_tokens or config.MAX_TOKENS_ANSWER

    if use_cache is None:
        use_cache = bool(getattr(config, "USE_CACHE", True)) and temperature == 0

    cache_file = None
    if use_cache:
        key = _cache_key(model, prompt, system, temperature, max_tokens)
        cache_file = _cache_path(key)
        if os.path.exists(cache_file):
            try:
                with open(cache_file, encoding="utf-8") as f:
                    cached = json.load(f)["response"]
                with _cache_lock:
                    _cache_stats["hits"] += 1
                return cached
            except Exception:
                pass  # corrupt cache entry — fall through and recompute

    if use_cache:
        with _cache_lock:
            _cache_stats["misses"] += 1

    try:
        with _generate_lock:
            mlx_model, tokenizer = _get_model(model)
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            try:
                formatted = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False,
                    enable_thinking=False,  # no-op for templates without thinking mode
                )
            except TypeError:
                formatted = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False,
                )

            # top_p only applies when sampling (temp > 0); matches original SESS's
            # nucleus sampling for optimizer candidate generation.
            top_p = getattr(config, "OPTIMIZER_TOP_P", 0.0) if temperature > 0 else 0.0
            sampler = make_sampler(temp=temperature, top_p=top_p)
            raw_text = _mlx_generate(
                mlx_model, tokenizer, prompt=formatted,
                max_tokens=max_tokens, sampler=sampler, verbose=False,
            ).strip()
            text = _extract_final_channel(raw_text)
    except Exception as e:
        print(f"\n[ERROR] MLX generation failed: {e}")
        return ""

    if use_cache and cache_file and text:
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump({"response": text}, f)
        except OSError:
            pass  # best-effort cache write; never fail the call over this

    return text


def generate_batch(prompts: list[str], model: str = None,
                    temperature: float = None, max_tokens: int = None,
                    system: str = None, use_cache: bool = None) -> list[str]:
    """
    Generate responses for multiple prompts in a single batched GPU call.

    Prompts that hit the disk cache are served instantly; only cache-misses
    are sent to the model in one batch_generate() call, then results are
    stitched back into the original order.
    """
    model = model or config.TARGET_MODEL
    temperature = temperature if temperature is not None else config.TEMPERATURE
    max_tokens = max_tokens or config.MAX_TOKENS_ANSWER

    if use_cache is None:
        use_cache = bool(getattr(config, "USE_CACHE", True)) and temperature == 0

    # Phase 1: check cache for every prompt
    results = [None] * len(prompts)
    uncached_indices = []
    uncached_prompts = []

    for idx, prompt in enumerate(prompts):
        if use_cache:
            key = _cache_key(model, prompt, system, temperature, max_tokens)
            cpath = _cache_path(key)
            if os.path.exists(cpath):
                try:
                    with open(cpath, encoding="utf-8") as f:
                        results[idx] = json.load(f)["response"]
                    with _cache_lock:
                        _cache_stats["hits"] += 1
                    continue
                except Exception:
                    pass
        uncached_indices.append(idx)
        uncached_prompts.append(prompt)

    if use_cache and uncached_prompts:
        with _cache_lock:
            _cache_stats["misses"] += len(uncached_prompts)

    # Phase 2: batch-generate all cache misses, chunked to MAX_BATCH_SIZE.
    # Metal OOMs hard (an uncatchable C++ exception, not a Python exception)
    # above a hardware-dependent batch size, so large prompt sets must be
    # split into sub-batches rather than sent in one batch_generate() call.
    if uncached_prompts:
        try:
            mlx_model, tokenizer = _get_model(model)
            top_p = getattr(config, "OPTIMIZER_TOP_P", 0.0) if temperature > 0 else 0.0
            sampler = make_sampler(temp=temperature, top_p=top_p)
            chunk_size = max(1, getattr(config, "MAX_BATCH_SIZE", 32))

            for chunk_start in range(0, len(uncached_prompts), chunk_size):
                chunk_prompts = uncached_prompts[chunk_start:chunk_start + chunk_size]
                chunk_indices = uncached_indices[chunk_start:chunk_start + chunk_size]

                tokenized_prompts = []
                for prompt in chunk_prompts:
                    messages = []
                    if system:
                        messages.append({"role": "system", "content": system})
                    messages.append({"role": "user", "content": prompt})
                    try:
                        formatted = tokenizer.apply_chat_template(
                            messages, add_generation_prompt=True, tokenize=False,
                            enable_thinking=False,
                        )
                    except TypeError:
                        formatted = tokenizer.apply_chat_template(
                            messages, add_generation_prompt=True, tokenize=False,
                        )
                    tokenized_prompts.append(tokenizer.encode(formatted))

                batch_resp = _mlx_batch_generate(
                    mlx_model, tokenizer, tokenized_prompts,
                    max_tokens=max_tokens, sampler=sampler, verbose=False,
                )

                for i, raw_text in enumerate(batch_resp.texts):
                    raw_text = raw_text.strip()
                    text = _extract_final_channel(raw_text)
                    orig_idx = chunk_indices[i]
                    results[orig_idx] = text

                    if use_cache and text:
                        orig_prompt = chunk_prompts[i]
                        key = _cache_key(model, orig_prompt, system, temperature, max_tokens)
                        cpath = _cache_path(key)
                        try:
                            with open(cpath, "w", encoding="utf-8") as f:
                                json.dump({"response": text}, f)
                        except OSError:
                            pass

        except Exception as e:
            print(f"\n[ERROR] MLX batch generation failed: {e}")
            for i in uncached_indices:
                if results[i] is None:
                    results[i] = ""

    return [r if r is not None else "" for r in results]


def _confidence_cache_key(model: str, question: str, answer: str) -> str:
    payload = json.dumps({
        "model": model, "question": question, "answer": answer, "kind": "confidence",
    }, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_confidence_batch(items: list[dict], model: str = None) -> list[float]:
    """
    Average log-likelihood of each item's answer tokens given its question,
    via a teacher-forced forward pass (no autoregressive decoding needed —
    one forward pass per item over the full question+answer sequence).

    Matches the original SESS's vLLM prompt_logprobs scoring exactly: same
    completion-style prompt format (not the instruct chat template, since
    the original measures raw next-token likelihood), same "average log-prob
    over just the answer tokens" metric. Lower (more negative) = less
    confident. items: [{"question": str, "answer": str}, ...].
    """
    model = model or config.SCORER_MODEL
    results: list = [None] * len(items)
    to_compute = []

    for idx, item in enumerate(items):
        key = _confidence_cache_key(model, item["question"], item["answer"])
        cpath = _cache_path(key)
        if os.path.exists(cpath):
            try:
                with open(cpath, encoding="utf-8") as f:
                    results[idx] = json.load(f)["confidence"]
                continue
            except Exception:
                pass
        to_compute.append(idx)

    if to_compute:
        with _generate_lock:
            mlx_model, tokenizer = _get_model(model)
            for idx in to_compute:
                item = items[idx]
                prefix = (
                    "Directly give the numeric answer to the following "
                    f"question: {item['question']}\n\nAnswer: "
                )
                prefix_ids = tokenizer.encode(prefix)
                try:
                    answer_ids = tokenizer.encode(item["answer"], add_special_tokens=False)
                except TypeError:
                    answer_ids = tokenizer.encode(item["answer"])
                full_ids = prefix_ids + answer_ids
                n_ans = len(answer_ids)

                input_arr = mx.array(full_ids)[None]
                logits = mlx_model(input_arr)[0]
                log_probs = nn.log_softmax(logits, axis=-1)

                start = len(full_ids) - n_ans
                total = 0.0
                for t in range(start, len(full_ids)):
                    total += log_probs[t - 1, full_ids[t]].item()
                score = total / n_ans if n_ans else -100.0
                results[idx] = score

                key = _confidence_cache_key(model, item["question"], item["answer"])
                cpath = _cache_path(key)
                try:
                    with open(cpath, "w", encoding="utf-8") as f:
                        json.dump({"confidence": score}, f)
                except OSError:
                    pass

    return [r if r is not None else -100.0 for r in results]


def extract_number(text: str) -> str:
    """
    Extract the final numerical answer from model output.
    Handles formats like:
      - "The answer is 42"
      - "#### 42"
      - "= 42"
      - Just "42" at the end
    """
    match = re.search(r'####\s*([\d,\.]+)', text)
    if match:
        return match.group(1).replace(",", "").strip()

    match = re.search(
        r'(?:answer|result|total|equals?)\s*(?:is|=|:)\s*\$?([\d,\.]+)',
        text, re.IGNORECASE
    )
    if match:
        return match.group(1).replace(",", "").strip()

    numbers = re.findall(r'[\d,]+\.?\d*', text)
    if numbers:
        return numbers[-1].replace(",", "").strip()

    return text.strip()


def check_answer(model_output: str, ground_truth: str) -> bool:
    """Check if the model's extracted answer matches ground truth."""
    extracted = extract_number(model_output)
    gt_clean = extract_number(ground_truth)

    try:
        return abs(float(extracted) - float(gt_clean)) < 1e-6
    except (ValueError, TypeError):
        return extracted.lower().strip() == gt_clean.lower().strip()


def check_models_ready() -> bool:
    """Verify the configured model repos are reachable before a long run."""
    from huggingface_hub import repo_exists

    required = {config.SCORER_MODEL, config.TARGET_MODEL, config.OPTIMIZER_MODEL}
    ok = True
    for name in required:
        try:
            if repo_exists(name):
                print(f"  [OK] {name}")
            else:
                print(f"  [WARNING] Model repo '{name}' not found on Hugging Face Hub")
                ok = False
        except Exception as e:
            print(f"  [WARNING] Could not verify '{name}': {e}")
    return ok
