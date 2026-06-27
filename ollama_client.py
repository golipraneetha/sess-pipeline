"""
Ollama API wrapper for the SESS pipeline.
Handles all LLM calls through the local Ollama server.
"""

import requests
import json
import re
import os
import hashlib
import threading
import config

_cache_lock = threading.Lock()
_cache_stats = {"hits": 0, "misses": 0}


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
    Call Ollama generate API and return the response text.

    Deterministic calls (temperature == 0) are cached to disk by default so
    that re-running the pipeline (e.g. after a crash, or with --skip-matrix)
    replays finished calls instantly instead of re-querying Ollama. Pass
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

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,  # disable extended thinking for qwen3
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
    }
    if system:
        payload["system"] = system

    if use_cache:
        with _cache_lock:
            _cache_stats["misses"] += 1

    try:
        resp = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=300
        )
        resp.raise_for_status()
        text = resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        print("\n[ERROR] Cannot connect to Ollama. Make sure it's running:")
        print("  ollama serve")
        raise
    except Exception as e:
        print(f"\n[ERROR] Ollama call failed: {e}")
        return ""

    if use_cache and cache_file and text:
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump({"response": text}, f)
        except OSError:
            pass  # best-effort cache write; never fail the call over this

    return text


def extract_number(text: str) -> str:
    """
    Extract the final numerical answer from model output.
    Handles formats like:
      - "The answer is 42"
      - "#### 42"  
      - "= 42"
      - Just "42" at the end
    """
    # Try #### format first (GSM8K standard)
    match = re.search(r'####\s*([\d,\.]+)', text)
    if match:
        return match.group(1).replace(",", "").strip()

    # Try "answer is X" patterns
    match = re.search(
        r'(?:answer|result|total|equals?)\s*(?:is|=|:)\s*\$?([\d,\.]+)',
        text, re.IGNORECASE
    )
    if match:
        return match.group(1).replace(",", "").strip()

    # Try last number in the text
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


def check_ollama_running():
    """Verify Ollama is accessible and the required models are available."""
    try:
        resp = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        available = [m["name"] for m in resp.json().get("models", [])]
        print(f"Ollama is running. Available models: {available}")

        required = {config.SCORER_MODEL, config.TARGET_MODEL, config.OPTIMIZER_MODEL}
        for model in required:
            # Check both exact name and name without tag
            base = model.split(":")[0]
            found = any(base in m for m in available)
            if not found:
                print(f"  [WARNING] Model '{model}' not found. Run: ollama pull {model}")
                return False
        return True
    except requests.exceptions.ConnectionError:
        print("[ERROR] Ollama is not running. Start it with: ollama serve")
        return False
