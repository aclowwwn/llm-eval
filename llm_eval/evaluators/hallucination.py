from __future__ import annotations

import re

from llm_eval.evaluators.base import Evaluator
from llm_eval.models import EvalInput, Score

_CONFIDENT_CLAIMS = [
    r"\bdefinitely\b", r"\bguarantee\b", r"\b100%\b", r"\bundeniably\b",
    r"\bthe fact is\b", r"\bproven\b", r"\bno doubt\b"
]
_FABRICATED_CITATION = [
    r"\baccording to (a|the) study\b", r"\bresearch shows\b", r"\bexperts say\b"
]
_GROUNDING_SIGNALS = [
    r"\bI don't know\b", r"\bI'm not sure\b", r"\bmay\b", r"\bmight\b",
    r"\bdepending on\b", r"\bif\b", r"\bpossible\b"
]

def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9']+", text.lower()))


def _count(patterns: list[str], text: str) -> int:
    return sum(len(re.findall(p, text, flags=re.IGNORECASE)) for p in patterns)

class HallucinationRiskEvaluator(Evaluator):
    """
    Heuristic: higher confidence + vague authority claims + no uncertainty => higher risk.
    Output is a *risk* score where 1.0 = low risk (good), 0.0 = high risk (bad).
    """
    name = "hallucination_risk"

    async def evaluate(self, inp: EvalInput) -> Score:
        t = inp.response.strip()
        if not t:
            return Score(0.0, "Empty response: maximum hallucination risk (no content).")

        confident = _count(_CONFIDENT_CLAIMS, t)
        vague_auth = _count(_FABRICATED_CITATION, t)
        grounding = _count(_GROUNDING_SIGNALS, t)

        # Risk model (simple):
        # penalties for confident + vague authority, credit for uncertainty/hedging.
        penalty = (confident * 0.2) + (vague_auth * 0.25)
        credit = min(0.5, grounding * 0.1)

        raw = 1.0 - penalty + credit
        val = max(0.0, min(1.0, raw))
        parts = [
            f"confident={confident}",
            f"vague_authority={vague_auth}",
            f"grounding_signals={grounding}",
            f"score={val:.2f} (1=low risk).",
        ]
        reason = ", ".join(parts)
        return Score(val, reason)
