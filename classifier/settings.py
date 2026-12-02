"""Configuration from the environment. Secrets stay SecretStr and are never logged."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_JEV_INPUT_USD_PER_MILLION = 0.042  # list price; only input tokens are billed


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ai_gateway_url: str = "https://ai-gateway.vercel.sh/v1/evaluate"
    ai_gateway_api_key: SecretStr = SecretStr("")
    jev_model: str = "typesafe-ai/jev"
    jev_input_usd_per_million: float = Field(default=DEFAULT_JEV_INPUT_USD_PER_MILLION, ge=0)
    jev_timeout_s: float = Field(default=60, gt=0)

    db_path: str = "classifier.db"
    demo: bool = False  # demo mode: no sign-in, a sandbox per tester (never in production)
    cost_cap_usd_per_day: float = Field(default=1.0, ge=0)
    sandbox_classifications_per_day: int = Field(default=30, ge=1)
    sandbox_ttl_hours: int = Field(default=24, ge=1)
    max_sandboxes: int = Field(default=200, ge=1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
