"""FastAPI Gateway exposing `/v1/complete` and `/v1/metrics`."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from src.providers.base import TaskType
from src.router.engine import RoutedCompletionResult, SmartModelRouter

app = FastAPI(
    title="SLM Smart Model Router Gateway",
    description=(
        "Async Model Routing Gateway combining local SLMs (Ollama) with Frontier Cloud LLMs, "
        "strict Privacy/PII Gates, Quality Fallback Cascades, and live cost-savings telemetry."
    ),
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_router() -> SmartModelRouter:
    """Return singleton SmartModelRouter instance."""
    return SmartModelRouter()


class CompleteRequest(BaseModel):
    """Request payload for `POST /v1/complete`."""

    prompt: str = Field(..., min_length=3, max_length=20000)
    task_type: TaskType = Field(default="general")
    schema_name: Optional[str] = Field(
        default=None,
        description="Optional Pydantic output schema: ticket_triage, invoice_extraction, summary, reasoning",
    )
    strict_privacy: bool = Field(
        default=False,
        description="When true, strictly enforces local SLM execution with zero cloud fallback.",
    )


@app.get("/health")
def health(router: SmartModelRouter = Depends(get_router)) -> Dict[str, Any]:
    return {
        "status": "ok",
        "mock_models": router.settings.mock_models,
        "local_model": router.local_provider.model_name,
        "frontier_model": router.frontier_provider.model_name,
    }


@app.post("/v1/complete", response_model=RoutedCompletionResult)
async def complete(
    payload: CompleteRequest,
    router: SmartModelRouter = Depends(get_router),
) -> RoutedCompletionResult:
    """Route a completion request through the Complexity/Privacy Gate and Fallback Cascade."""
    return await router.complete(
        prompt=payload.prompt,
        task_type=payload.task_type,
        schema_name=payload.schema_name,
        strict_privacy=payload.strict_privacy,
    )


@app.get("/v1/metrics")
def metrics(router: SmartModelRouter = Depends(get_router)) -> Dict[str, Any]:
    """Return aggregated live routing, fallback, latency, and cost-savings metrics."""
    return router.metrics.snapshot()
