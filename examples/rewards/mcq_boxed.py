"""Example reward function: exact-match on a boxed multiple-choice answer.

This is a minimal, illustrative reward to show how a custom reward plugs into the
GRPO+FOD trainer. Swap it for whatever scores your task.

verl calls this with signature:
    compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float

Pointed at via the YAML:
    custom_reward_function:
        path: examples/rewards/mcq_boxed.py
        name: compute_score

Parses the LAST `\\boxed{X}` (a single A-D letter) from the model's response.
Returns 1.0 on letter match, 0.0 otherwise — including when no `\\boxed{}` is
found (refusal). No format bonus, no refusal penalty; GRPO group-relative
normalization handles compliance pressure implicitly.
"""
import re

# Match \boxed{LETTER}, last match wins (model may revise during thinking).
# Restricted to last ~600 chars for speed — the final answer always lives near the end.
BOXED_RE = re.compile(r"\\boxed\{\s*([A-Da-d])\s*\}")
_TAIL_CHARS = 600


def parse_letter(text: str) -> str | None:
    if not text:
        return None
    tail = text[-_TAIL_CHARS:] if len(text) > _TAIL_CHARS else text
    matches = BOXED_RE.findall(tail)
    return matches[-1].upper() if matches else None


def compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float:
    return 1.0 if parse_letter(solution_str) == ground_truth else 0.0
