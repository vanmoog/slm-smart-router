"""Asynchronous Frontier Cloud LLM Provider (Google Gemini or OpenAI-compatible API)."""

from __future__ import annotations

import asyncio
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


class FrontierLLMProvider(BaseModelProvider):
    """Calls a high-capability Frontier Cloud LLM via Gemini SDK or OpenAI-compatible API."""

    provider_tier = "frontier_llm"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.model_name = self.settings.frontier_model

    async def generate(
        self,
        prompt: str,
        task_type: TaskType = "general",
        schema_name: Optional[str] = None,
    ) -> ProviderResponse:
        t0 = time.perf_counter()
        if self.settings.frontier_provider == "openai":
            content, in_tokens, out_tokens = await self._call_openai(prompt, schema_name)
        else:
            content, in_tokens, out_tokens = await self._call_gemini(prompt, schema_name)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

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
            model_name=f"{self.settings.frontier_provider}/{self.model_name}",
            provider_tier="frontier_llm",
            latency_ms=latency_ms,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            estimated_cost_usd=cost,
            confidence=conf,
            schema_valid=valid,
            validation_error=err,
        )

    async def _call_gemini(
        self, prompt: str, schema_name: Optional[str]
    ) -> tuple[str, int, int]:
        from google import genai
        from google.genai import types

        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")

        client = genai.Client(api_key=self.settings.gemini_api_key)
        cfg = types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json" if schema_name else "text/plain",
        )
        resp = await asyncio.to_thread(
            client.models.generate_content,
            model=self.model_name,
            contents=prompt,
            config=cfg,
        )
        text = resp.text or ""
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or estimate_tokens(prompt))
        out_tok = int(getattr(usage, "candidates_token_count", 0) or estimate_tokens(text))
        return text, in_tok, out_tok

    async def _call_openai(
        self, prompt: str, schema_name: Optional[str]
    ) -> tuple[str, int, int]:
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")

        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        body: dict = {
            "model": self.model_name,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
        }
        if schema_name:
            body["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.settings.openai_base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=body,
            )
            resp.raise_for_status()
            data = resp.json()

        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or estimate_tokens(prompt))
        out_tok = int(usage.get("completion_tokens") or estimate_tokens(text))
        return text, in_tok, out_tok
