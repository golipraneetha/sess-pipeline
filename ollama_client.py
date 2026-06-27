"""
Ollama API wrapper for the SESS pipeline.
Handles all LLM calls through the local Ollama server.
"""

import requests
import json
import re
import config


def generate(prompt: str, model: str = None, temperature: float = None,
             max_tokens: int = None, system: str = None) -> str:
    """Call Ollama generate API and return the response text."""
    model = model or config.TARGET_MODEL
    temperature = temperature if temperature is not None else config.TEMPERATURE
    max_tokens = max_tokens or config.MAX_TOKENS_ANSWER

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

    try:
        resp = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=300
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        print("\n[ERROR] Cannot connect to Ollama. Make sure it's running:")
        print("  ollama serve")
        raise
    except Exception as e:
        print(f"\n[ERROR] Ollama call failed: {e}")
        return ""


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
