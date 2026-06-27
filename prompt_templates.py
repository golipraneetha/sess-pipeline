"""
20 diverse prompt templates for building the prompt × question matrix.
Deliberately spans weak → medium → strong to create quality spread.
"""

PROMPT_TEMPLATES = [
    # ── WEAK (2-3): Deliberately minimal, ensure low-end of quality range ──
    {
        "id": "weak_bare",
        "text": "{question}",
        "strategy": "No instruction at all"
    },
    {
        "id": "weak_short",
        "text": "Answer this: {question}",
        "strategy": "Minimal instruction"
    },
    {
        "id": "weak_fast",
        "text": "Quick answer: {question}",
        "strategy": "Speed over accuracy"
    },

    # ── BASIC (3): Simple single-instruction prompts ──
    {
        "id": "basic_solve",
        "text": "Solve the following math problem.\n\n{question}",
        "strategy": "Basic solve instruction"
    },
    {
        "id": "basic_answer",
        "text": "Please answer the following question and provide the final numerical answer.\n\n{question}",
        "strategy": "Ask for numerical answer"
    },
    {
        "id": "basic_calculate",
        "text": "Calculate the answer to this problem:\n\n{question}\n\nAnswer:",
        "strategy": "Calculate framing"
    },

    # ── CHAIN-OF-THOUGHT (3): Step-by-step reasoning ──
    {
        "id": "cot_simple",
        "text": "Think step by step to solve this problem.\n\n{question}",
        "strategy": "Simple CoT"
    },
    {
        "id": "cot_detailed",
        "text": "Solve this problem step by step. Show each step of your reasoning clearly, then give the final answer.\n\n{question}",
        "strategy": "Detailed CoT"
    },
    {
        "id": "cot_numbered",
        "text": "Break this problem into numbered steps and solve each one:\n\n{question}\n\nStep 1:",
        "strategy": "Numbered steps"
    },

    # ── STRUCTURED (3): Format-heavy prompts ──
    {
        "id": "structured_sections",
        "text": "Problem: {question}\n\nApproach: Identify what is given and what is asked. Solve systematically.\n\nSolution:",
        "strategy": "Structured sections"
    },
    {
        "id": "structured_template",
        "text": "Given: Read the problem below.\nTask: Solve it step by step.\nFormat: Show your work, then write 'Answer: [number]'\n\n{question}",
        "strategy": "Template format"
    },
    {
        "id": "structured_extract",
        "text": "Read the following problem carefully.\n1. Identify all the numbers and quantities mentioned.\n2. Determine what operation(s) to perform.\n3. Calculate the answer.\n\n{question}",
        "strategy": "Extract-then-solve"
    },

    # ── PERSONA (2): Role-based prompts ──
    {
        "id": "persona_expert",
        "text": "You are a mathematics expert. Solve the following problem with precision and clarity.\n\n{question}",
        "strategy": "Math expert persona"
    },
    {
        "id": "persona_tutor",
        "text": "You are a patient math tutor explaining to a student. Walk through this problem step by step, making sure each calculation is correct.\n\n{question}",
        "strategy": "Tutor persona"
    },

    # ── VERIFICATION (2): Self-check prompts ──
    {
        "id": "verify_check",
        "text": "Solve this problem step by step. After reaching your answer, double-check your arithmetic by re-calculating the key steps.\n\n{question}",
        "strategy": "Self-verification"
    },
    {
        "id": "verify_reread",
        "text": "Solve the following problem. After solving, re-read the question to make sure your answer actually addresses what was asked. Correct if needed.\n\n{question}\n\nSolution:",
        "strategy": "Re-read verification"
    },

    # ── HEAVY SCAFFOLDING (2): Maximum prompt engineering ──
    {
        "id": "heavy_full",
        "text": (
            "You are a precise mathematician. Follow these steps exactly:\n"
            "1. Read the problem carefully and identify all given quantities.\n"
            "2. Determine what is being asked.\n"
            "3. Set up the calculation step by step.\n"
            "4. Perform each arithmetic operation carefully.\n"
            "5. Verify your answer makes sense in context.\n"
            "6. State your final answer as a single number.\n\n"
            "Problem: {question}\n\n"
            "Solution:"
        ),
        "strategy": "Full scaffolding"
    },
    {
        "id": "heavy_decompose",
        "text": (
            "Break this problem into the smallest possible sub-problems. "
            "Solve each sub-problem independently, then combine the results. "
            "Show all intermediate calculations. "
            "If you're unsure about a step, try it two different ways and pick the one that makes sense.\n\n"
            "{question}"
        ),
        "strategy": "Decomposition + redundancy"
    },
]


def get_prompt_templates() -> list[dict]:
    """Return all prompt templates."""
    return PROMPT_TEMPLATES


def format_prompt(template: dict, question: str) -> str:
    """Fill in a prompt template with a specific question."""
    return template["text"].format(question=question)
