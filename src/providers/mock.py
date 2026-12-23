"""Deterministic Mock Providers for CI/CD, unit testing, and reproducible benchmarking."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import Optional

from src.config import Settings, get_settings
from src.providers.base import (
    BaseModelProvider,
    ProviderResponse,
    ProviderTier,
    TaskType,
    calculate_cost_usd,
    estimate_tokens,
    validate_against_schema,
)

_INV_RE = re.compile(r"\b(INV-\d{4}-\d+)\b", re.IGNORECASE)
_AMT_RE = re.compile(r"(\d[\d,\.]*)\s*EUR", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(202\d-\d{2}-\d{2})\b")


def _build_structured_mock_json(
    prompt: str,
    schema_name: Optional[str],
    tier: ProviderTier,
    task_type: TaskType = "general",
) -> str:
    """Generate realistic structured JSON (or occasional malformed/low-confidence SLM output on hard cases)."""
    lower = prompt.lower()
    is_hard = any(
        kw in lower
        for kw in (
            "contradiction",
            "widerspruch",
            "multi-step",
            "clause",
            "reconcile",
            "conflict",
            "audit discrepancy",
            "malformed_slm_trigger",
        )
    )

    # Simulate realistic SLM failure modes on complex/ambiguous prompts:
    # 1) Explicit trigger or ~30% of hard tasks -> malformed JSON (triggers Pydantic fallback cascade)
    # 2) Remaining hard tasks -> low confidence (< 0.75) (triggers confidence fallback cascade)
    if tier == "local_slm":
        if "malformed_slm_trigger" in lower:
            return '{"category": "billing", "priority": "INVALID_ENUM"'  # broken JSON
        if is_hard:
            digest = int(hashlib.md5(prompt.encode("utf-8")).hexdigest()[:4], 16)
            if digest % 3 == 0:
                return '{"conclusion": "Unclear clause", "risk_level": "unknown_tier"}'  # invalid schema
            if schema_name == "reasoning":
                return json.dumps(
                    {
                        "conclusion": "Preliminary local analysis detected potential ambiguity.",
                        "contradictions_found": ["Possible mismatch in dates or clauses"],
                        "risk_level": "medium",
                        "confidence": 0.58,
                    }
                )
            if schema_name == "summary":
                return json.dumps(
                    {
                        "summary": "Brief local summary of complex multi-section input.",
                        "key_points": ["Complex terms require deeper legal review"],
                        "confidence": 0.62,
                    }
                )

    # High-accuracy outputs (SLM on easy/medium, Frontier on all tiers)
    conf = 0.96 if tier == "frontier_llm" else 0.91

    if schema_name == "invoice_extraction":
        inv_m = _INV_RE.search(prompt)
        amt_m = _AMT_RE.search(prompt)
        date_m = _DATE_RE.search(prompt)
        raw_amt = amt_m.group(1).replace(",", "") if amt_m else "1250.00"
        try:
            amount_val = float(raw_amt)
        except ValueError:
            amount_val = 1250.00
        return json.dumps(
            {
                "invoice_number": inv_m.group(1).upper() if inv_m else "INV-2026-0001",
                "vendor": "Nordlicht Digital GmbH",
                "amount_eur": amount_val,
                "due_date": date_m.group(1) if date_m else "2026-12-31",
                "confidence": conf,
            }
        )

    if schema_name == "ticket_triage":
        if any(k in lower for k in ("outage", "breach", "down", "urgent")):
            prio = "critical"
        elif "invoice" in lower or "billing" in lower:
            prio = "high"
        else:
            prio = "medium"
        dept = "Finance" if any(k in lower for k in ("invoice", "billing", "refund", "iban")) else "IT-Ops"
        return json.dumps(
            {
                "category": "incident" if prio == "critical" else "service_request",
                "priority": prio,
                "department": dept,
                "confidence": conf,
            }
        )

    if schema_name == "summary":
        return json.dumps(
            {
                "summary": "Structured executive summary covering scope, SLA obligations, and key risks.",
                "key_points": [
                    "Primary obligations and delivery deadlines identified",
                    "Compliance and operational follow-up actions extracted",
                ],
                "confidence": conf,
            }
        )

    if schema_name == "reasoning":
        return json.dumps(
            {
                "conclusion": (
                    "Multi-step verification identified conflicting liability caps "
                    "and payment terms across sections."
                ),
                "contradictions_found": [
                    "Section A specifies 14-day payment terms while Addendum B states 45-day net terms",
                    "SLA penalty cap conflicts with master services agreement exclusion clause",
                ],
                "risk_level": "high",
                "confidence": conf,
            }
        )

    return (
        f"[{tier.upper()} Response] Processed {task_type} request accurately "
        "based on provided business context."
    )


class DeterministicMockProvider(BaseModelProvider):
    """Fast, deterministic mock simulating realistic SLM vs. Frontier latency, cost, and accuracy."""

    def __init__(
        self,
        tier: ProviderTier,
        settings: Optional[Settings] = None,
        simulate_delay: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider_tier = tier
        self.simulate_delay = simulate_delay
        self.model_name = (
            f"mock-ollama/{self.settings.ollama_model}"
            if tier == "local_slm"
            else f"mock-frontier/{self.settings.frontier_model}"
        )

    async def generate(
        self,
        prompt: str,
        task_type: TaskType = "general",
        schema_name: Optional[str] = None,
    ) -> ProviderResponse:
        # Deterministic realistic latency profiles (ms):
        # Local SLM: ~140–240 ms | Frontier Cloud LLM: ~820–1450 ms
        h = int(hashlib.md5(prompt.encode("utf-8")).hexdigest()[:4], 16)
        if self.provider_tier == "local_slm":
            sim_latency_ms = 140.0 + (h % 100)
        else:
            sim_latency_ms = 820.0 + (h % 630)

        if self.simulate_delay:
            await asyncio.sleep(sim_latency_ms / 10000.0)

        content = _build_structured_mock_json(prompt, schema_name, self.provider_tier, task_type)
        in_tokens = max(40, estimate_tokens(prompt) + 65)
        out_tokens = max(25, estimate_tokens(content) + 30)

        if self.provider_tier == "local_slm":
            cost = calculate_cost_usd(
                in_tokens,
                out_tokens,
                self.settings.local_slm_cost_per_1m,
                self.settings.local_slm_cost_per_1m,
            )
        else:
            cost = calculate_cost_usd(
                in_tokens,
                out_tokens,
                self.settings.frontier_input_cost_per_1m,
                self.settings.frontier_output_cost_per_1m,
            )

        valid, parsed, conf, err = validate_against_schema(content, schema_name)
        return ProviderResponse(
            content=content,
            parsed_json=parsed,
            model_name=self.model_name,
            provider_tier=self.provider_tier,
            latency_ms=round(sim_latency_ms, 2),
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            estimated_cost_usd=cost,
            confidence=conf,
            schema_valid=valid,
            validation_error=err,
        )
