from __future__ import annotations

import re

from llm_eval.evaluators.base import Evaluator
from llm_eval.models import EvalInput, Score

_STOP = {
    "the","a","an","and","or","to","of","in","on","for","with","is","are","was","were","be","as","at","by","it","this"
}

def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9']+", text.lower())
    return {w for w in words if w not in _STOP and len(w) > 2}

class RelevanceEvaluator(Evaluator):
    name = "relevance"

    async def evaluate(self, inp: EvalInput) -> Score:
        p = _tokens(inp.prompt)
        r = _tokens(inp.response)
        if not p:
            return Score(0.5, "Prompt has no meaningful tokens; defaulting to neutral relevance.")
        overlap = len(p & r)
        ratio = overlap / max(1, len(p))
        # clamp 0..1
        val = max(0.0, min(1.0, ratio))
        reason = (
            f"Prompt tokens={len(p)}, response tokens={len(r)}, "
            f"overlap={overlap}, ratio={val:.2f}."
        )
        return Score(val, reason)
