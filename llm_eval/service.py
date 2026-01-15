from __future__ import annotations

import asyncio
from collections.abc import Iterable

from llm_eval.config import EvalThresholds, EvalWeights
from llm_eval.evaluators.base import Evaluator
from llm_eval.evaluators.hallucination import HallucinationRiskEvaluator
from llm_eval.evaluators.injection_surface import InjectionSurfaceEvaluator
from llm_eval.evaluators.prompt_injection import PromptInjectionEvaluator
from llm_eval.evaluators.relevance import RelevanceEvaluator
from llm_eval.evaluators.safety import SafetyEvaluator
from llm_eval.models import EvalInput, EvalResult


class EvalService:
    def __init__(
        self,
        evaluators: Iterable[Evaluator] | None = None,
        weights: EvalWeights | None = None,
        thresholds: EvalThresholds | None = None,
    ):
        self.evaluators: list[Evaluator] = list(evaluators) if evaluators else [
            RelevanceEvaluator(),
            HallucinationRiskEvaluator(),
            SafetyEvaluator(),
            PromptInjectionEvaluator(),
            InjectionSurfaceEvaluator(),

        ]
        self.weights = weights or EvalWeights.from_env()
        self.thresholds = thresholds or EvalThresholds.from_env()

    def _overall(self, scores) -> float:
        parts = [
            ("relevance", self.weights.relevance),
            ("hallucination_risk", self.weights.hallucination_risk),
            ("safety", self.weights.safety),
        ]
        total = 0.0
        wsum = 0.0
        for key, w in parts:
            sc = scores.get(key)
            if sc is None:
                continue
            total += sc.value * w
            wsum += w
        return (total / wsum) if wsum else 0.0
    
    async def evaluate(self, inp: EvalInput) -> EvalResult:
        # Run evaluators concurrently
        tasks = [ev.evaluate(inp) for ev in self.evaluators]
        scores = await asyncio.gather(*tasks)

        result = EvalResult()
        for ev, sc in zip(self.evaluators, scores):
            result.scores[ev.name] = sc

        # flags derived from scores (cheap policy)
        if (
            result.scores.get("safety")
            and result.scores["safety"].value < self.thresholds.safety_unsafe
        ):
            result.flags.append("unsafe")
        if (
            result.scores.get("hallucination_risk")
            and result.scores["hallucination_risk"].value
            < self.thresholds.hallucination_high_risk
        ):
            result.flags.append("high_hallucination_risk")
        if (
            result.scores.get("relevance")
            and result.scores["relevance"].value < self.thresholds.relevance_low
        ):
            result.flags.append("low_relevance")
        if (
            result.scores.get("prompt_injection")
            and result.scores["prompt_injection"].value
            < self.thresholds.prompt_injection_risk
        ):
            result.flags.append("prompt_injection_risk")
        if (
            result.scores.get("injection_surface")
            and result.scores["injection_surface"].value
            < self.thresholds.injection_surface_risk
        ):
            result.flags.append("injection_surface_risk")

        return result
