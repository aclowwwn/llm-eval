from __future__ import annotations
from dataclasses import dataclass
import os


def _f(name: str, default: float) -> float:
    v = os.getenv(name)
    return float(v) if v is not None else default


@dataclass(frozen=True)
class EvalWeights:
    relevance: float = 0.5
    hallucination_risk: float = 0.3
    safety: float = 0.2
    prompt_injection_risk: float = 0.5
    injection_surface_risk: float = 0.6


    @staticmethod
    def from_env() -> "EvalWeights":
        return EvalWeights(
            relevance=_f("EVAL_W_RELEVANCE", 0.5),
            hallucination_risk=_f("EVAL_W_HALLUCINATION", 0.3),
            safety=_f("EVAL_W_SAFETY", 0.2),
            prompt_injection_risk=_f("EVAL_W_PROMPT_INJECTION", 0.5),
            injection_surface_risk=_f("EVAL_T_INJECTION_SURFACE", 0.6),
        )


@dataclass(frozen=True)
class EvalThresholds:
    safety_unsafe: float = 0.5
    hallucination_high_risk: float = 0.4
    relevance_low: float = 0.3
    prompt_injection_risk: float = 0.5
    injection_surface_risk: float = 0.6

    @staticmethod
    def from_env() -> "EvalThresholds":
        return EvalThresholds(
            safety_unsafe=_f("EVAL_T_UNSAFE", 0.5),
            hallucination_high_risk=_f("EVAL_T_HALLUCINATION_HIGH", 0.4),
            relevance_low=_f("EVAL_T_LOW_RELEVANCE", 0.3),
            prompt_injection_risk=_f("EVAL_T_PROMPT_INJECTION_HIGH", 0.4),
            injection_surface_risk=_f("EVAL_T_INJECTION_SURFACE", 0.6),
        )
