"""Application configuration and pricing settings."""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for SLM Smart Router."""

    mock_models: bool = True
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    frontier_provider: Literal["gemini", "openai"] = "gemini"
    frontier_model: str = "gemini-2.5-flash"
    gemini_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    confidence_threshold: float = 0.75
    complexity_char_threshold: int = 1200

    # Representative Frontier LLM API pricing (USD per 1M tokens) vs Local SLM ($0 API cost)
    frontier_input_cost_per_1m: float = 2.50
    frontier_output_cost_per_1m: float = 10.00
    local_slm_cost_per_1m: float = 0.00

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


def get_settings() -> Settings:
    """Load current settings from environment."""
    return Settings()
