"""Runtime settings, read from environment variables.

Nothing personal is hardcoded. In particular the SEC requires a descriptive
User-Agent with a contact address; it must come from ``SEC_USER_AGENT``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DSN = "postgresql://filings:filings@localhost:55432/filings"
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_LLM_MODEL = "claude-haiku-5-5"

# Anthropic list prices for Claude Haiku 5.5, USD per million tokens.
# Source: https://platform.claude.com/docs/en/about-claude/pricing (fetched 2026-12-16).
# Prompts over 100,000 input tokens are billed at the "long" rates.
HAIKU_55_PRICE = {
    "model": "claude-haiku-5-5",
    "input_per_mtok": 0.10,
    "output_per_mtok": 0.50,
    "long_threshold_tokens": 100_000,
    "long_input_per_mtok": 0.50,
    "long_output_per_mtok": 2.50,
    "fetched": "2026-12-16",
    "source": "https://platform.claude.com/docs/en/about-claude/pricing",
}


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    dsn: str = DEFAULT_DSN
    data_dir: Path = Path("data")
    sec_user_agent: str | None = None
    embedder: str = "st"  # "st" (sentence-transformers) or "hash" (offline, deterministic)
    embed_model: str = DEFAULT_EMBED_MODEL
    reranker: str = "ce"  # "ce" (cross-encoder) or "lexical" (offline, deterministic)
    rerank_model: str = DEFAULT_RERANK_MODEL
    llm: str = "mock"  # "mock" (offline, deterministic) or "anthropic"
    llm_model: str = DEFAULT_LLM_MODEL
    anthropic_api_key: str | None = field(default=None, repr=False)
    anthropic_base_url: str = "https://api.anthropic.com"
    chunk_words: int = 256
    chunk_overlap_words: int = 32
    chunk_set: str | None = None  # defaults to w{chunk_words}o{chunk_overlap_words}

    @property
    def chunk_set_name(self) -> str:
        return self.chunk_set or f"w{self.chunk_words}o{self.chunk_overlap_words}"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @classmethod
    def from_env(cls, **overrides: object) -> Settings:
        env = os.environ
        values: dict[str, object] = {
            "dsn": env.get("FILINGS_QA_DSN", DEFAULT_DSN),
            "data_dir": Path(env.get("FILINGS_QA_DATA_DIR", "data")),
            "sec_user_agent": env.get("SEC_USER_AGENT") or None,
            "embedder": env.get("FILINGS_QA_EMBEDDER", "st"),
            "embed_model": env.get("FILINGS_QA_EMBED_MODEL", DEFAULT_EMBED_MODEL),
            "reranker": env.get("FILINGS_QA_RERANKER", "ce"),
            "rerank_model": env.get("FILINGS_QA_RERANK_MODEL", DEFAULT_RERANK_MODEL),
            "llm": env.get("FILINGS_QA_LLM", "mock"),
            "llm_model": env.get("FILINGS_QA_LLM_MODEL", DEFAULT_LLM_MODEL),
            "anthropic_api_key": env.get("ANTHROPIC_API_KEY") or None,
        }
        values.update({k: v for k, v in overrides.items() if v is not None})
        settings = cls(**values)  # type: ignore[arg-type]
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.embedder not in {"st", "hash"}:
            raise ConfigError(f"unknown embedder {self.embedder!r}; use 'st' or 'hash'")
        if self.reranker not in {"ce", "lexical", "none"}:
            raise ConfigError(f"unknown reranker {self.reranker!r}; use 'ce', 'lexical' or 'none'")
        if self.llm not in {"mock", "anthropic"}:
            raise ConfigError(f"unknown llm {self.llm!r}; use 'mock' or 'anthropic'")
        if self.chunk_words < 16:
            raise ConfigError("chunk_words must be >= 16")
        if not 0 <= self.chunk_overlap_words < self.chunk_words:
            raise ConfigError("chunk_overlap_words must be in [0, chunk_words)")

    def require_sec_user_agent(self) -> str:
        """Return SEC_USER_AGENT or fail loudly. The SEC blocks anonymous clients."""
        ua = (self.sec_user_agent or "").strip()
        if not ua or ("@" not in ua and "http" not in ua.lower()):
            raise ConfigError(
                "SEC_USER_AGENT is required and must contain a contact, e.g. "
                "'Jane Doe jane@example.org' (see https://www.sec.gov/os/accessing-edgar-data)."
            )
        return ua

    def require_anthropic_key(self) -> str:
        if not self.anthropic_api_key:
            raise ConfigError("ANTHROPIC_API_KEY is required when FILINGS_QA_LLM=anthropic")
        return self.anthropic_api_key
