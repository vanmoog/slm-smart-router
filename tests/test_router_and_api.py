"""Automated unit & integration tests for SmartModelRouter, Privacy Gate, Fallback Cascade, and FastAPI."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.app import app, get_router
from src.config import Settings
from src.providers.base import BaseModelProvider, ProviderResponse, TaskType
from src.router.classifier import classify_request, detect_pii
from src.router.engine import SmartModelRouter


class SpyProvider(BaseModelProvider):
    """Test double that counts invocations and optionally returns broken JSON."""

    def __init__(self, tier: str, raw_content: str, schema_valid: bool = True, confidence: float = 0.95) -> None:
        self.provider_tier = tier  # type: ignore[assignment]
        self.model_name = f"spy-{tier}"
        self.raw_content = raw_content
        self._schema_valid = schema_valid
        self._confidence = confidence
        self.call_count = 0

    async def generate(
        self,
        prompt: str,
        task_type: TaskType = "general",
        schema_name: str | None = None,
    ) -> ProviderResponse:
        self.call_count += 1
        return ProviderResponse(
            content=self.raw_content,
            parsed_json=None,
            model_name=self.model_name,
            provider_tier=self.provider_tier,
            latency_ms=100.0 if self.provider_tier == "local_slm" else 900.0,
            input_tokens=200,
            output_tokens=100,
            estimated_cost_usd=0.0 if self.provider_tier == "local_slm" else 0.0015,
            confidence=self._confidence,
            schema_valid=self._schema_valid,
            validation_error=None if self._schema_valid else "JSONDecodeError: invalid JSON",
        )


def test_classifier_routes_routine_tasks_to_local_slm():
    dec = classify_request(
        prompt="Extract invoice INV-2026-1001 for 2400.00 EUR due 2026-12-01.",
        task_type="extraction",
    )
    assert dec.target_tier == "local_slm"
    assert dec.privacy_enforced is False


def test_classifier_routes_complex_reasoning_and_long_prompts_to_frontier():
    dec_reason = classify_request(
        prompt="Analyze multi-step contradiction between clause A and addendum B.",
        task_type="reasoning",
    )
    assert dec_reason.target_tier == "frontier_llm"

    long_prompt = "A" * 1500
    dec_long = classify_request(prompt=long_prompt, task_type="summarization")
    assert dec_long.target_tier == "frontier_llm"


def test_classifier_detects_pii_and_forces_local():
    assert detect_pii("Refund to DE89 3704 0044 0532 0130 00") is True
    assert detect_pii("Contact alice@company.de for approval") is True

    dec = classify_request(
        prompt="Perform multi-step contradiction analysis for client alice@company.de.",
        task_type="reasoning",
        strict_privacy=False,
    )
    assert dec.target_tier == "local_slm"
    assert dec.privacy_enforced is True
    assert dec.pii_detected is True


@pytest.mark.asyncio
async def test_strict_privacy_blocks_cloud_fallback_even_on_broken_json():
    """CRITICAL SECURITY TEST: strict_privacy=True MUST guarantee 0 Frontier cloud calls."""
    broken_slm = SpyProvider("local_slm", raw_content="{invalid json", schema_valid=False, confidence=0.0)
    frontier_spy = SpyProvider("frontier_llm", raw_content='{"ok": true}', schema_valid=True, confidence=0.98)

    router = SmartModelRouter(local_provider=broken_slm, frontier_provider=frontier_spy)
    res = await router.complete(
        prompt="Extract private IBAN DE89 3704 0044 0532 0130 00",
        task_type="extraction",
        schema_name="invoice_extraction",
        strict_privacy=True,
    )

    assert broken_slm.call_count == 1
    assert frontier_spy.call_count == 0  # Zero cloud leakage!
    assert res.provider_tier == "local_slm"
    assert res.fallback_triggered is False
    assert res.privacy_enforced is True


@pytest.mark.asyncio
async def test_quality_fallback_cascade_on_malformed_slm_json():
    """When strict_privacy=False and SLM returns invalid JSON, router MUST escalate to Frontier."""
    router = SmartModelRouter(settings=Settings(mock_models=True))
    res = await router.complete(
        prompt="Classify ticket with malformed_slm_trigger for billing inquiry.",
        task_type="classification",
        schema_name="ticket_triage",
        strict_privacy=False,
    )

    assert res.fallback_triggered is True
    assert res.fallback_reason is not None
    assert "schema_validation_failed" in res.fallback_reason
    assert res.provider_tier == "frontier_llm"
    assert res.schema_valid is True


@pytest.mark.asyncio
async def test_cost_savings_calculation_and_metrics_snapshot():
    router = SmartModelRouter(settings=Settings(mock_models=True))

    # 2 routine local SLM calls ($0) + 1 complex Frontier call
    r1 = await router.complete(
        "Extract INV-2026-1001 500 EUR due 2026-12-01",
        task_type="extraction",
        schema_name="invoice_extraction",
    )
    r2 = await router.complete(
        "Classify ticket: printer offline",
        task_type="classification",
        schema_name="ticket_triage",
    )
    r3 = await router.complete(
        "Perform multi-step contradiction analysis across clauses.",
        task_type="reasoning",
        schema_name="reasoning",
    )

    assert r1.estimated_cost_usd == 0.0 and r1.saved_vs_frontier_usd > 0.0
    assert r2.estimated_cost_usd == 0.0 and r2.saved_vs_frontier_usd > 0.0
    assert r3.provider_tier == "frontier_llm" and r3.estimated_cost_usd > 0.0

    snap = router.metrics.snapshot()
    assert snap["total_requests"] == 3
    assert snap["local_slm_requests"] == 2
    assert snap["frontier_llm_requests"] == 1
    assert snap["total_cost_savings_pct"] > 50.0


def test_fastapi_complete_and_metrics_endpoints():
    isolated_router = SmartModelRouter(settings=Settings(mock_models=True))
    app.dependency_overrides[get_router] = lambda: isolated_router
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    resp = client.post(
        "/v1/complete",
        json={
            "prompt": "Extract invoice INV-2026-4400 for 3100.00 EUR due 2026-12-20.",
            "task_type": "extraction",
            "schema_name": "invoice_extraction",
            "strict_privacy": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["provider_tier"] == "local_slm"
    assert body["schema_valid"] is True
    assert body["estimated_cost_usd"] == 0.0

    m = client.get("/v1/metrics")
    assert m.status_code == 200
    assert m.json()["total_requests"] == 1
    assert m.json()["local_routing_rate_pct"] == 100.0

    app.dependency_overrides.clear()
