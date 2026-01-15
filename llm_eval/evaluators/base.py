from __future__ import annotations

from abc import ABC, abstractmethod

from llm_eval.models import EvalInput, Score


class Evaluator(ABC):
    name: str

    @abstractmethod
    async def evaluate(self, inp: EvalInput) -> Score:
        raise NotImplementedError
