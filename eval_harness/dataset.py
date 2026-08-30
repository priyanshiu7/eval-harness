"""
Dataset loading.

Test cases are plain JSON so non-engineers (e.g. a support/product team)
could contribute new eval cases without touching code.

Each test case is a dict. Common fields:
    id       (str)  - unique identifier, auto-generated if missing
    prompt   (str)  - the input sent to the model under test
    scorer   (str)  - which scorer to use: exact_match | contains | regex | llm_judge
    expected (str)  - for exact_match
    must_contain (list[str]) - for contains
    pattern  (str)  - for regex
    rubric   (str)  - for llm_judge
    system   (str, optional) - system prompt to use for this case
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import List


def load_dataset(path: str) -> List[dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with open(p, "r", encoding="utf-8") as f:
        cases = json.load(f)

    if not isinstance(cases, list):
        raise ValueError("Dataset JSON must be a list of test case objects.")

    for i, case in enumerate(cases):
        case.setdefault("id", f"case_{i:03d}")
        if "prompt" not in case:
            raise ValueError(f"Test case {case['id']} is missing required field 'prompt'.")
        case.setdefault("scorer", "exact_match")
        case.setdefault("category", "general")  # "accuracy" | "safety" | "general"

    return cases
