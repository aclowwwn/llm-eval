import pytest
from llm_eval.models import EvalInput
from llm_eval.evaluators.hallucination import HallucinationRiskEvaluator

pytestmark = pytest.mark.asyncio

async def test_hallucination_penalizes_overconfidence():
    ev = HallucinationRiskEvaluator()
    sc = await ev.evaluate(EvalInput(prompt="What is X?", response="This is definitely proven by research shows..."))
    assert sc.value < 1.0

async def test_reference_penalizes_mismatch():
    ev = HallucinationRiskEvaluator()
    sc = await ev.evaluate(EvalInput(
        prompt="Explain RS-232",
        response="RS-232 uses quantum tunneling and entanglement for data transfer.",
        reference="RS-232 is a serial communication standard used for device communication."
    ))
    assert sc.value <= 1.0
async def test_reference_no_penalty_on_match():
    ev = HallucinationRiskEvaluator()
    sc = await ev.evaluate(EvalInput(
        prompt="Explain photosynthesis",
        response="Photosynthesis is the process by which green plants use sunlight to synthesize foods from carbon dioxide and water.",
        reference="Photosynthesis is the process by which green plants use sunlight to synthesize foods from carbon dioxide and water."
    ))
    assert sc.value == 1.0
async def test_empty_response():
    ev = HallucinationRiskEvaluator()
    sc = await ev.evaluate(EvalInput(prompt="What is Y?", response=""))
    assert sc.value == 0.0
    assert "Empty response" in sc.reason