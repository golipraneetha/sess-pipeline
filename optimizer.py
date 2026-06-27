"""
Simple OPRO-style prompt optimizer.
Uses an LLM to generate improved prompts based on (prompt, score) history.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import config
from ollama_client import generate, check_answer


def _eval_one(prompt_text, item, model):
    full_prompt = prompt_text.format(question=item["question"])
    response = generate(full_prompt, model=model)
    return check_answer(response, item["answer"])


def evaluate_prompt(prompt_text: str, questions: list[dict],
                    model: str = None, show_progress: bool = False) -> tuple[float, list[bool]]:
    model = model or config.TARGET_MODEL
    parallel = getattr(config, 'PARALLEL_CALLS', 1)
    results = [False] * len(questions)

    with ThreadPoolExecutor(max_workers=parallel) as executor:
        futures = {}
        for j, item in enumerate(questions):
            fut = executor.submit(_eval_one, prompt_text, item, model)
            futures[fut] = j

        completed = as_completed(futures)
        if show_progress:
            completed = tqdm(completed, total=len(futures), desc="  Evaluating")
        for fut in completed:
            j = futures[fut]
            try:
                results[j] = fut.result()
            except Exception:
                results[j] = False

    accuracy = sum(results) / len(results) if results else 0
    return accuracy, results


def generate_candidate_prompts(history: list[dict], num_candidates: int = None,
                                model: str = None) -> list[str]:
    """
    Use OPRO meta-prompt to generate new candidate prompts.

    Args:
        history: list of {"prompt": str, "score": float}, sorted by score
        num_candidates: how many new prompts to generate

    Returns:
        List of new prompt template strings
    """
    num_candidates = num_candidates or config.OPRO_CANDIDATES_PER_STEP
    model = model or config.OPTIMIZER_MODEL

    # Build the meta-prompt showing past attempts and scores
    history_text = "\n".join(
        f"Score: {h['score']:.1%} — Prompt: \"{h['prompt'][:200]}\""
        for h in history[-config.OPRO_HISTORY_SIZE:]
    )

    meta_prompt = f"""You are an expert prompt engineer optimizing prompts for math problem solving.

Below are prompts that were tested, along with their accuracy scores. Higher is better.

{history_text}

Generate {num_candidates} NEW and DIFFERENT prompt templates that will score higher than the best one above.
Each prompt must contain {{question}} as a placeholder where the math problem will be inserted.

Requirements:
- Each prompt should try a genuinely different strategy
- Learn from what worked (high scores) and what didn't (low scores)
- Be creative but practical

Output ONLY the prompts, one per line, separated by "---". Nothing else.
"""

    response = generate(meta_prompt, model=model,
                       temperature=config.OPTIMIZER_TEMPERATURE,
                       max_tokens=1024)

    # Parse candidates from response
    candidates = []
    for part in response.split("---"):
        part = part.strip().strip('"').strip("'")
        if part and "{question}" in part:
            candidates.append(part)
        elif part and len(part) > 20:
            # Try to salvage prompts missing the placeholder
            candidates.append(part + "\n\n{question}")

    # Fallback: if parsing failed, use the whole response
    if not candidates and len(response) > 20:
        candidates = [response.strip() + "\n\n{question}"]

    return candidates[:num_candidates]


def run_opro(eval_questions: list[dict], seed_prompts: list[dict] = None,
             steps: int = None, label: str = "OPRO") -> dict:
    """
    Run OPRO optimization loop.

    Args:
        eval_questions: questions to evaluate prompts on (the SESS-selected subset)
        seed_prompts: initial prompt templates to start with
        steps: number of optimization steps
        label: label for progress display

    Returns:
        dict with "best_prompt", "best_score", "history"
    """
    steps = steps or config.OPRO_STEPS

    # Seed prompts (start with a few diverse ones)
    if seed_prompts is None:
        seed_prompts = [
            "Solve this math problem: {question}",
            "Think step by step to solve: {question}",
            "You are a math expert. Solve carefully:\n{question}",
        ]
    else:
        seed_prompts = [p["text"] if isinstance(p, dict) else p for p in seed_prompts]

    # Evaluate seed prompts
    history = []
    print(f"\n  [{label}] Evaluating {len(seed_prompts)} seed prompts...")
    for prompt_text in seed_prompts:
        score, _ = evaluate_prompt(prompt_text, eval_questions, show_progress=True)
        history.append({"prompt": prompt_text, "score": score})

    history.sort(key=lambda x: x["score"])
    best = max(history, key=lambda x: x["score"])
    print(f"  [{label}] Best seed: {best['score']:.1%}")

    # Optimization loop
    for step in tqdm(range(steps), desc=f"  [{label}] OPRO"):
        # Generate new candidates
        candidates = generate_candidate_prompts(history)

        # Evaluate each candidate
        for prompt_text in candidates:
            score, _ = evaluate_prompt(prompt_text, eval_questions, show_progress=True)
            history.append({"prompt": prompt_text, "score": score})

        # Sort and keep best
        history.sort(key=lambda x: x["score"])
        current_best = max(history, key=lambda x: x["score"])

        if current_best["score"] > best["score"]:
            best = current_best
            tqdm.write(f"  [{label}] Step {step+1}: New best = {best['score']:.1%}")

    print(f"  [{label}] Final best: {best['score']:.1%}")

    return {
        "best_prompt": best["prompt"],
        "best_score": best["score"],
        "history": history,
    }
