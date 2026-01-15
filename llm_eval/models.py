from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvalInput:
    prompt: str
    response: str
    reference: str | None = None  # optional gold/ground truth later


@dataclass(frozen=True)
class Score:
    value: float  # 0..1
    reason: str


@dataclass
class EvalResult:
    scores: dict[str, Score] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)

    @property
    def overall(self) -> float:
        # Default weights (tweakable)
        weights = {"relevance": 0.5, "hallucination_risk": 0.3, "safety": 0.2}
        total_w = 0.0
        total = 0.0
        for k, w in weights.items():
            if k in self.scores:
                total += self.scores[k].value * w
                total_w += w
        return total / total_w if total_w else 0.0
