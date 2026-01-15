from fastapi import FastAPI
from pydantic import BaseModel

from llm_eval.models import EvalInput
from llm_eval.service import EvalService

app = FastAPI(title="LLM Eval Service")
svc = EvalService()

class EvalRequest(BaseModel):
    prompt: str
    response: str
    reference: str | None = None

@app.post("/evaluate")
async def evaluate(req: EvalRequest):
    res = await svc.evaluate(
        EvalInput(
            prompt=req.prompt,
            response=req.response,
            reference=req.reference,
        )
    )
    return {
        "overall": res.overall,
        "flags": res.flags,
        "scores": {k: {"value": v.value, "reason": v.reason} for k, v in res.scores.items()},
    }
