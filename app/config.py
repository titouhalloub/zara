"""
Application configuration.

Reads from environment variables (or a .env file) so the same codebase
can run against SQLite locally and Postgres in production without
code changes -- only DATABASE_URL differs.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Default is a local SQLite file so the service runs out of the box.
    # In production this would be swapped for something like:
    #   postgresql+asyncpg://user:pass@host:5432/zara
    database_url: str = "sqlite+aiosqlite:///./zara_demo.db"

    # Optional -- if unset, the LLM client falls back to a deterministic
    # heuristic scorer so the whole pipeline still runs end-to-end offline.
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-4-5"

    # Concurrency cap for batch scoring -- protects the LLM provider
    # and our own event loop from unbounded fan-out.
    max_concurrent_llm_calls: int = 5

    llm_timeout_seconds: float = 30.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
