"""Smart Model Router with Quality Fallback Cascade and Live Cost Telemetry."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from pydantic import BaseModel

from src.config import Settings, get_settings
from src.providers.base import (
    BaseModelProvider,
    TaskType,
    calculate_cost_usd,
)
from src.providers.frontier import FrontierLLMProvider
from src.providers.mock import DeterministicMockProvider
from src.providers.ollama import OllamaSLMProvider
from src.router.classifier import classify_request

logger = logging.getLogger(__name__)


class RoutedCompletionResult(BaseModel):
    """Structured response returned by SmartModelRouter and `/v1/complete`."""

    content: str
    parsed_json: Optional[Dict[str, Any]] = None
    model_used: str
    provider_tier: str
    route_reason: str
    privacy_enforced: bool
    fallback_triggered: bool
    fallback_reason: Optional[str] = None
    schema_valid: bool
    confidence: float
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    frontier_baseline_cost_usd: float
    saved_vs_frontier_usd: float


@dataclass
class MetricsTracker:
    """In-memory telemetry aggregator for `/v1/metrics`."""

    total_requests: int = 0
    local_slm_final: int = 0
    frontier_final: int = 0
    fallback_count: int = 0
    privacy_enforced_count: int = 0
    total_actual_cost_usd: float = 0.0
    total_frontier_baseline_usd: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)

    def record(self, res: RoutedCompletionResult) -> None:
        self.total_requests += 1
        if res.provider_tier == "local_slm":
            self.local_slm_final += 1
        else:
            self.frontier_final += 1
        if res.fallback_triggered:
            self.fallback_count += 1
        if res.privacy_enforced:
            self.privacy_enforced_count += 1
        self.total_actual_cost_usd += res.estimated_cost_usd
        self.total_frontier_baseline_usd += res.frontier_baseline_cost_usd
        self.latencies_ms.append(res.latency_ms)

    def snapshot(self) -> Dict[str, Any]:
        total = self.total_requests
        saved_usd = max(0.0, self.total_frontier_baseline_usd - self.total_actual_cost_usd)
        saved_pct = (
            (saved_usd / self.total_frontier_baseline_usd) * 100.0
            if self.total_frontier_baseline_usd > 0
            else 0.0
        )
        avg_latency = sum(self.latencies_ms) / total if total else 0.0
        return {
            "total_requests": total,
            "local_slm_requests": self.local_slm_final,
            "frontier_llm_requests": self.frontier_final,
            "local_routing_rate_pct": round((self.local_slm_final / total) * 100.0, 2) if total else 0.0,
            "fallback_count": self.fallback_count,
            "fallback_rate_pct": round((self.fallback_count / total) * 100.0, 2) if total else 0.0,
            "privacy_enforced_requests": self.privacy_enforced_count,
            "avg_latency_ms": round(avg_latency, 2),
            "total_actual_cost_usd": round(self.total_actual_cost_usd, 6),
            "total_frontier_baseline_usd": round(self.total_frontier_baseline_usd, 6),
            "total_saved_usd": round(saved_usd, 6),
            "total_cost_savings_pct": round(saved_pct, 2),
        }


class SmartModelRouter:
    """Two-stage router: Complexity/Privacy Gate + Quality Fallback Cascade."""

    def __init__(
        self,
        local_provider: Optional[BaseModelProvider] = None,
        frontier_provider: Optional[BaseModelProvider] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        if local_provider is not None and frontier_provider is not None:
            self.local_provider = local_provider
            self.frontier_provider = frontier_provider
        elif self.settings.mock_models:
            self.local_provider = DeterministicMockProvider(tier="local_slm", settings=self.settings)
            self.frontier_provider = DeterministicMockProvider(tier="frontier_llm", settings=self.settings)
        else:
            self.local_provider = OllamaSLMProvider(settings=self.settings)
            self.frontier_provider = FrontierLLMProvider(settings=self.settings)

        self.metrics = MetricsTracker()

    async def complete(
        self,
        prompt: str,
        task_type: TaskType = "general",
        schema_name: Optional[str] = None,
        strict_privacy: bool = False,
        force_tier: Optional[str] = None,
    ) -> RoutedCompletionResult:
        """Route request to Local SLM or Frontier LLM with optional quality fallback cascade."""
        if force_tier in {"local_slm", "frontier_llm"}:
            decision_tier = force_tier
            route_reason = f"forced_{force_tier}"
            privacy_enforced = strict_privacy
        else:
            decision = classify_request(
                prompt=prompt,
                task_type=task_type,
                strict_privacy=strict_privacy,
                complexity_char_threshold=self.settings.complexity_char_threshold,
            )
            decision_tier = decision.target_tier
            route_reason = decision.route_reason
            privacy_enforced = decision.privacy_enforced

        fallback_triggered = False
        fallback_reason: Optional[str] = None
        total_latency_ms = 0.0
        total_cost_usd = 0.0

        if decision_tier == "local_slm":
            slm_resp = await self.local_provider.generate(
                prompt=prompt,
                task_type=task_type,
                schema_name=schema_name,
            )
            total_latency_ms += slm_resp.latency_ms
            total_cost_usd += slm_resp.estimated_cost_usd

            needs_escalation = (not slm_resp.schema_valid) or (
                slm_resp.confidence < self.settings.confidence_threshold
            )

            # Quality Fallback Cascade: escalate to Frontier ONLY if privacy is NOT enforced and not forced local
            if needs_escalation and not privacy_enforced and force_tier != "local_slm":
                fallback_triggered = True
                fallback_reason = (
                    f"schema_validation_failed ({slm_resp.validation_error})"
                    if not slm_resp.schema_valid
                    else f"low_confidence ({slm_resp.confidence:.2f} < {self.settings.confidence_threshold:.2f})"
                )
                logger.warning(
                    "SLM quality fallback triggered -> escalating to Frontier LLM: %s",
                    fallback_reason,
                )
                final_resp = await self.frontier_provider.generate(
                    prompt=prompt,
                    task_type=task_type,
                    schema_name=schema_name,
                )
                total_latency_ms += final_resp.latency_ms
                total_cost_usd += final_resp.estimated_cost_usd
            else:
                final_resp = slm_resp
        else:
            final_resp = await self.frontier_provider.generate(
                prompt=prompt,
                task_type=task_type,
                schema_name=schema_name,
            )
            total_latency_ms += final_resp.latency_ms
            total_cost_usd += final_resp.estimated_cost_usd

        # Compute counterfactual Frontier baseline cost for exact savings telemetry
        frontier_baseline = calculate_cost_usd(
            final_resp.input_tokens,
            final_resp.output_tokens,
            self.settings.frontier_input_cost_per_1m,
            self.settings.frontier_output_cost_per_1m,
        )
        saved_usd = max(0.0, round(frontier_baseline - total_cost_usd, 6))

        result = RoutedCompletionResult(
            content=final_resp.content,
            parsed_json=final_resp.parsed_json,
            model_used=final_resp.model_name,
            provider_tier=final_resp.provider_tier,
            route_reason=route_reason,
            privacy_enforced=privacy_enforced,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            schema_valid=final_resp.schema_valid,
            confidence=final_resp.confidence,
            latency_ms=round(total_latency_ms, 2),
            input_tokens=final_resp.input_tokens,
            output_tokens=final_resp.output_tokens,
            estimated_cost_usd=round(total_cost_usd, 6),
            frontier_baseline_cost_usd=frontier_baseline,
            saved_vs_frontier_usd=saved_usd,
        )
        self.metrics.record(result)
        return result
