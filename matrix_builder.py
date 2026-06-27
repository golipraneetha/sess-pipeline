"""
Build the prompt × question binary matrix.
This is the single most important data structure in the pipeline.
All signals (confidence, discrimination) are derived from it.
"""

import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import config
from ollama_client import generate, check_answer
from prompt_templates import get_prompt_templates, format_prompt


def _score_one(template, item, model):
    full_prompt = format_prompt(template, item["question"])
    response = generate(full_prompt, model=model)
    return check_answer(response, item["answer"])


def build_matrix(pool: list[dict], templates: list[dict] = None,
                 model: str = None) -> np.ndarray:
    templates = templates or get_prompt_templates()
    model = model or config.SCORER_MODEL
    num_prompts = len(templates)
    num_questions = len(pool)
    total_calls = num_prompts * num_questions
    parallel = getattr(config, 'PARALLEL_CALLS', 1)

    print(f"\nBuilding prompt x question matrix: {num_prompts} prompts x {num_questions} questions")
    print(f"Total LLM calls: {total_calls} (parallel={parallel})")
    print(f"Model: {model}")

    matrix = np.zeros((num_prompts, num_questions), dtype=int)

    for i, template in enumerate(templates):
        futures = {}
        with ThreadPoolExecutor(max_workers=parallel) as executor:
            for j, item in enumerate(pool):
                fut = executor.submit(_score_one, template, item, model)
                futures[fut] = j

            desc = f"Prompt {i+1}/{num_prompts} '{template['id']}'"
            for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
                j = futures[fut]
                try:
                    matrix[i][j] = 1 if fut.result() else 0
                except Exception:
                    matrix[i][j] = 0

        row_acc = matrix[i].mean() * 100
        print(f"  Prompt {i+1}/{num_prompts} '{template['id']}': {row_acc:.1f}% accuracy")

    print(f"\nMatrix built. Shape: {matrix.shape}")
    print(f"Overall accuracy: {matrix.mean()*100:.1f}%")
    print(f"Per-prompt accuracy range: {matrix.mean(axis=1).min()*100:.1f}% - {matrix.mean(axis=1).max()*100:.1f}%")
    print(f"Per-question pass rate range: {matrix.mean(axis=0).min()*100:.1f}% - {matrix.mean(axis=0).max()*100:.1f}%")

    return matrix


def save_matrix(matrix: np.ndarray, path: str = "results/matrix.npy"):
    """Save matrix to disk."""
    np.save(path, matrix)
    print(f"Matrix saved to {path}")


def load_matrix(path: str = "results/matrix.npy") -> np.ndarray:
    """Load matrix from disk."""
    matrix = np.load(path)
    print(f"Matrix loaded from {path}. Shape: {matrix.shape}")
    return matrix
