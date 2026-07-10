"""
Build the prompt × question binary matrix.
This is the single most important data structure in the pipeline.
All signals (confidence, discrimination) are derived from it.
"""

import numpy as np
from tqdm import tqdm
import config
from mlx_client import generate_batch, check_answer
from prompt_templates import get_prompt_templates, format_prompt


def build_matrix(pool: list[dict], templates: list[dict] = None,
                 model: str = None) -> np.ndarray:
    templates = templates or get_prompt_templates()
    model = model or config.SCORER_MODEL
    num_prompts = len(templates)
    num_questions = len(pool)
    total_calls = num_prompts * num_questions

    print(f"\nBuilding prompt x question matrix: {num_prompts} prompts x {num_questions} questions")
    print(f"Total LLM calls: {total_calls} (batched)")
    print(f"Model: {model}")

    matrix = np.zeros((num_prompts, num_questions), dtype=int)

    for i, template in enumerate(tqdm(range(num_prompts), desc="Matrix rows")):
        template = templates[i]
        prompts = [format_prompt(template, item["question"]) for item in pool]

        responses = generate_batch(prompts, model=model)

        for j, (resp, item) in enumerate(zip(responses, pool)):
            matrix[i][j] = 1 if check_answer(resp, item["answer"]) else 0

        row_acc = matrix[i].mean() * 100
        tqdm.write(f"  Prompt {i+1}/{num_prompts} '{template['id']}': {row_acc:.1f}% accuracy")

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
