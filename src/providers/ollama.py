"""Asynchronous Local SLM Provider backed by Ollama (/api/chat)."""

from __future__ import annotations

import time
from typing import Optional

import httpx

from src.config import Settings, get_settings
from src.providers.base import (
    BaseModelProvider,
    ProviderResponse,
    TaskType,
    calculate_cost_usd,
    estimate_tokens,
    validate_against_schema,
)


class OllamaSLMProvider(BaseModelProvider):
    """Connects asynchronously to a local Ollama server (e.g., qwen2.5:7b, llama3.2:3b)."""

    provider_tier = "local_slm"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.base_url = self.settings.ollama_base_url.rstrip("/")
        self.model_name = self.settings.ollama_model

    async def generate(
        self,
        prompt: str,
        task_type: TaskType = "general",
        schema_name: Optional[str] = None,
    ) -> ProviderResponse:
        system_msg = (
            "You are a fast, precise local enterprise assistant. "
            + ("Respond strictly with valid JSON matching the requested schema." if schema_name else "")
        )
        payload = {
            "model": self.model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_msg.strip()},
                {"role": "user", "content": prompt},
            ],
        }
        if schema_name:
            payload["format"] = "json"

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        content = (data.get("message") or {}).get("content", "")
        in_tokens = int(data.get("prompt_eval_count") or estimate_tokens(prompt))
        out_tokens = int(data.get("eval_count") or estimate_tokens(content))
        cost = calculate_cost_usd(
            in_tokens,
            out_tokens,
            self.settings.local_slm_cost_per_1m,
            self.settings.local_slm_cost_per_1m,
        )

        valid, parsed, conf, err = validate_against_schema(content, schema_name)
        return ProviderResponse(
            content=content,
            parsed_json=parsed,
            model_name=f"ollama/{self.model_name}",
            provider_tier="local_slm",
            latency_ms=latency_ms,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            estimated_cost_usd=cost,
            confidence=conf,
            schema_valid=valid,
            validation_error=err,
        )
