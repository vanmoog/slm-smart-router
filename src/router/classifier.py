"""Fast Complexity & Privacy Policy Classifier for SLM vs. Frontier LLM routing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from src.providers.base import ProviderTier, TaskType

_PII_PATTERNS = [
    re.compile(r"\b[A-Z]{2}\d{2}(?:\s?\d{4}){4}(?:\s?\d{1,4})?\b"),  # IBAN
    re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),  # Email
    re.compile(r"\b(?:DE\s?\d{9}|Steuer-?ID[:\s]*\d{11})\b", re.IGNORECASE),  # Tax ID
    re.compile(r"(?<!\w)(?:\+49|0049)\s?\d{2,5}[\s\-/]?\d{3,8}(?!\w)"),  # DE phone
]

_HIGH_COMPLEXITY_RE = re.compile(
    r"\b("
    r"contradiction|widerspruch|multi-step|reconcile|conflict|cross-check|"
    r"legal risk|audit discrepancy|root cause|compare clauses|liability cap|"
    r"strategic trade-off|counter-argument"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RoutingDecision:
    """Output of the Complexity & Privacy Policy Classifier."""

    target_tier: ProviderTier
    route_reason: str
    privacy_enforced: bool
    pii_detected: bool
    complexity_level: Literal["low", "medium", "high"]


def detect_pii(prompt: str) -> bool:
    """Return True if structured PII (IBAN, Email, DE phone, Tax ID) appears in `prompt`."""
    return any(pattern.search(prompt) for pattern in _PII_PATTERNS)


def classify_request(
    prompt: str,
    task_type: TaskType = "general",
    strict_privacy: bool = False,
    complexity_char_threshold: int = 1200,
) -> RoutingDecision:
    """Decide whether to route a request to Local SLM or Frontier LLM."""
    pii_found = detect_pii(prompt)

    # 1. Privacy Gate always wins (Zero cloud leakage)
    if strict_privacy or pii_found:
        reason = (
            "strict_privacy_flag_enforced_local"
            if strict_privacy
            else "pii_detected_enforced_local"
        )
        return RoutingDecision(
            target_tier="local_slm",
            route_reason=reason,
            privacy_enforced=True,
            pii_detected=pii_found,
            complexity_level="low" if task_type in {"extraction", "classification"} else "medium",
        )

    # 2. Explicit complex reasoning or long context -> Frontier LLM
    if task_type == "reasoning":
        return RoutingDecision(
            target_tier="frontier_llm",
            route_reason="complex_reasoning_task",
            privacy_enforced=False,
            pii_detected=False,
            complexity_level="high",
        )

    if len(prompt) > complexity_char_threshold:
        return RoutingDecision(
            target_tier="frontier_llm",
            route_reason="long_context_exceeds_slm_threshold",
            privacy_enforced=False,
            pii_detected=False,
            complexity_level="high",
        )

    if _HIGH_COMPLEXITY_RE.search(prompt):
        return RoutingDecision(
            target_tier="frontier_llm",
            route_reason="multi_step_or_contradiction_complexity",
            privacy_enforced=False,
            pii_detected=False,
            complexity_level="high",
        )

    # 3. Structured / routine business tasks -> Local SLM
    if task_type in {"extraction", "classification", "summarization"}:
        return RoutingDecision(
            target_tier="local_slm",
            route_reason=f"routine_{task_type}_task_local_slm",
            privacy_enforced=False,
            pii_detected=False,
            complexity_level="low" if task_type != "summarization" else "medium",
        )

    return RoutingDecision(
        target_tier="local_slm",
        route_reason="default_cost_optimized_local_slm",
        privacy_enforced=False,
        pii_detected=False,
        complexity_level="low",
    )
