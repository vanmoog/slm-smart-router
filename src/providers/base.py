"""Provider interface, Pydantic response schemas, and structured output validation."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Literal, Optional, Type

from pydantic import BaseModel, Field, ValidationError

ProviderTier = Literal["local_slm", "frontier_llm"]
TaskType = Literal["extraction", "classification", "summarization", "reasoning", "general"]


class TicketTriageSchema(BaseModel):
    """Structured schema for support ticket classification."""

    category: str
    priority: Literal["low", "medium", "high", "critical"]
    department: str
    confidence: float = Field(ge=0.0, le=1.0)


class InvoiceExtractionSchema(BaseModel):
    """Structured schema for invoice JSON extraction."""

    invoice_number: str
    vendor: str
    amount_eur: float = Field(gt=0.0)
    due_date: str
    confidence: float = Field(ge=0.0, le=1.0)


class SummarySchema(BaseModel):
    """Structured schema for rule-constrained executive summaries."""

    summary: str = Field(min_length=10)
    key_points: List[str] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class ReasoningSchema(BaseModel):
    """Structured schema for multi-step analysis & contradiction detection."""

    conclusion: str = Field(min_length=10)
    contradictions_found: List[str]
    risk_level: Literal["low", "medium", "high"]
    confidence: float = Field(ge=0.0, le=1.0)


SCHEMA_REGISTRY: Dict[str, Type[BaseModel]] = {
    "ticket_triage": TicketTriageSchema,
    "invoice_extraction": InvoiceExtractionSchema,
    "summary": SummarySchema,
    "reasoning": ReasoningSchema,
}


class ProviderResponse(BaseModel):
    """Normalized telemetry & output returned by every model provider."""

    content: str
    parsed_json: Optional[Dict[str, Any]] = None
    model_name: str
    provider_tier: ProviderTier
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    confidence: float = 1.0
    schema_valid: bool = True
    validation_error: Optional[str] = None


def estimate_tokens(text: str) -> int:
    """Fast ~4 chars/token estimator when provider token counts are omitted."""
    return max(1, len(text) // 4)


def calculate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    """Compute exact estimated API cost in USD."""
    cost = (input_tokens / 1_000_000.0) * input_cost_per_1m + (
        output_tokens / 1_000_000.0
    ) * output_cost_per_1m
    return round(cost, 6)


def validate_against_schema(
    raw_content: str,
    schema_name: Optional[str],
) -> tuple[bool, Optional[Dict[str, Any]], float, Optional[str]]:
    """Validate raw model output against a registered Pydantic schema.

    Returns: `(schema_valid, parsed_dict, confidence, validation_error)`.
    """
    if not schema_name:
        return True, None, 0.95, None

    schema_cls = SCHEMA_REGISTRY.get(schema_name)
    if schema_cls is None:
        return False, None, 0.0, f"Unknown schema '{schema_name}'."

    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(ln for ln in lines if not ln.strip().startswith("```")).strip()

    try:
        payload = json.loads(cleaned)
        model_obj = schema_cls.model_validate(payload)
        dumped = model_obj.model_dump()
        conf = float(dumped.get("confidence", 0.90))
        return True, dumped, conf, None
    except (json.JSONDecodeError, ValidationError) as exc:
        return False, None, 0.0, f"{type(exc).__name__}: {str(exc)[:220]}"


class BaseModelProvider(ABC):
    """Abstract async interface for Local SLM and Frontier LLM providers."""

    provider_tier: ProviderTier
    model_name: str

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        task_type: TaskType = "general",
        schema_name: Optional[str] = None,
    ) -> ProviderResponse:
        """Execute an asynchronous model completion with telemetry and schema validation."""
