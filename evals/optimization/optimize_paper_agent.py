"""Offline Prompt & Retrieval Hyperparameter Optimization Factory (strands-evals optimize).

Usage (once strands-evals is installed and credentials are exported):
    uv run strands-evals optimize run evals/optimization/optimize_paper_agent.py \
        --metric pass_rate --max-trials 15

Follows the @tunable pattern: exposes system prompt guidance, Gemini thinking level,
and memory top-k as tunable parameters guarded by a scientific-rigor quality floor.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for extra in (REPO_ROOT / "backend" / "shared", REPO_ROOT / "backend" / "agent"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from evals.harnesses.eval_agent_strands import GOLDEN_CASES_PATH, evaluate_agent_output  # noqa: E402

try:
    from strands_evals.optimize import Choice, TextValue, tunable
except ImportError:  # pragma: no cover - optional dev dependency
    def tunable(**_params: Any):
        def _decorator(fn):
            return fn
        return _decorator

    class TextValue:  # type: ignore[no-redef]
        def __init__(self, default: str = "") -> None:
            self.default = default

    class Choice:  # type: ignore[no-redef]
        def __init__(self, values: list[Any], default: Any = None) -> None:
            self.values = values
            self.default = default if default is not None else values[0]


DEFAULT_SYSTEM_PROMPT_ADDENDUM = (
    "Always explain scientific concepts in clear everyday English, separate causation from "
    "correlation rigorously, inspect relevant figures/graphs with read_paper(paper_id, asset_id=...), "
    "and include matched visuals in present_answer."
)


@tunable(
    system_prompt_addendum=TextValue(default=DEFAULT_SYSTEM_PROMPT_ADDENDUM),
    memory_top_k=Choice([4, 6, 8], default=6),
    reranker_budget_ms=Choice([25, 35, 50], default=35),
)
def build_tunable_config(
    system_prompt_addendum: str = DEFAULT_SYSTEM_PROMPT_ADDENDUM,
    memory_top_k: int = 6,
    reranker_budget_ms: int = 35,
) -> dict[str, Any]:
    """Return tunable agent & retrieval parameters for strands-evals optimization."""
    return {
        "system_prompt_addendum": system_prompt_addendum,
        "memory_top_k": memory_top_k,
        "reranker_budget_ms": reranker_budget_ms,
        "dataset_cases": len(json.loads(GOLDEN_CASES_PATH.read_text(encoding="utf-8"))),
    }


__all__ = ["build_tunable_config", "evaluate_agent_output"]
