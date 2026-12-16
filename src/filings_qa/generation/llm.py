"""Pluggable LLM backends.

``MockLLM`` is deterministic and offline: it reads the same prompt the real model receives,
and answers with the highest-overlap sentences from the sources, each cited. It exists so
tests and CI run without API keys. Its answers are extractive, so they are *not* a measure of
what a generative model would produce.

``AnthropicLLM`` calls the Messages API over plain httpx (no SDK), using the
``anthropic-version`` header documented in the Claude API reference.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from filings_qa.text import content_terms, extract_numbers, split_sentences

ANTHROPIC_VERSION = "2026-10-21"
SOURCE_RE = re.compile(r'<source id="(\d+)" label="([^"]*)">\n?(.*?)</source>', re.DOTALL)
QUESTION_RE = re.compile(r"<question>\n?(.*?)\n?</question>", re.DOTALL)


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str
    usage_is_estimate: bool


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, max_tokens: int = 600) -> LLMResponse: ...


def approx_tokens(text: str) -> int:
    """Rough token count (~4 characters per token). Used only where no API usage is returned."""
    return max(1, len(text) // 4)


class MockLLM:
    name = "mock-extractive"

    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = max_sentences

    def complete(self, system: str, user: str, max_tokens: int = 600) -> LLMResponse:
        sources = [(int(i), label, body) for i, label, body in SOURCE_RE.findall(user)]
        match = QUESTION_RE.search(user)
        question = match.group(1) if match else ""
        terms = content_terms(question)
        candidates: list[tuple[int, str, set[str]]] = []
        for idx, _label, body in sources:
            for sent in split_sentences(body):
                candidates.append((idx, sent, content_terms(sent)))
        # IDF over the candidate sentences: terms that appear everywhere carry little weight.
        n = len(candidates)
        df = {t: sum(1 for _, _, toks in candidates if t in toks) for t in terms}
        idf = {t: math.log(1.0 + (n + 0.5) / (df[t] + 0.5)) for t in terms}
        total = sum(idf.values()) or 1.0
        scored: list[tuple[float, int, str]] = []
        for idx, sent, toks in candidates:
            hit = [t for t in terms if t in toks]
            if not hit:
                continue
            score = sum(idf[t] for t in hit) / total + (0.1 if extract_numbers(sent) else 0.0)
            scored.append((score, idx, sent))
        scored.sort(key=lambda t: (-t[0], t[1], t[2]))
        chosen: list[tuple[int, str]] = []
        seen: set[str] = set()
        for _score, idx, sent in scored:
            if sent in seen:
                continue
            seen.add(sent)
            chosen.append((idx, sent))
            if len(chosen) == self.max_sentences:
                break
        if chosen:
            chosen.sort(key=lambda t: t[0])
            text = " ".join(f"{sent} [{idx}]" for idx, sent in chosen)
            stop = "end_turn"
        else:
            text = "I cannot find this in the provided filings."
            stop = "end_turn"
        return LLMResponse(
            text=text,
            input_tokens=approx_tokens(system + user),
            output_tokens=approx_tokens(text),
            stop_reason=stop,
            usage_is_estimate=True,
        )


class AnthropicLLM:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.anthropic.com",
        transport: httpx.BaseTransport | None = None,
        max_attempts: int = 4,
        sleep=time.sleep,
    ) -> None:
        self.model = model
        self.name = f"anthropic:{model}"
        self.max_attempts = max_attempts
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url,
            timeout=120.0,
            transport=transport,
            headers={
                "x-api-key": api_key,
                "anthropic-version": ANTHROPIC_VERSION,
                "content-type": "application/json",
            },
        )

    def complete(self, system: str, user: str, max_tokens: int = 600) -> LLMResponse:
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        for attempt in range(1, self.max_attempts + 1):
            resp = self._http.post("/v1/messages", json=body)
            if resp.status_code == 200:
                break
            retryable = resp.status_code in {408, 409, 429} or resp.status_code >= 500
            if retryable and attempt < self.max_attempts:
                self._sleep(min(2**attempt, 20))
                continue
            raise LLMError(f"Messages API returned HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        text = "".join(
            b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"
        )
        usage = data.get("usage", {})
        stop = data.get("stop_reason") or "unknown"
        if stop == "refusal":
            text = ""
        return LLMResponse(
            text=text,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            stop_reason=stop,
            usage_is_estimate=False,
        )

    def close(self) -> None:
        self._http.close()


def make_llm(kind: str, model: str, api_key: str | None, base_url: str) -> LLM:
    if kind == "mock":
        return MockLLM()
    if kind == "anthropic":
        if not api_key:
            raise LLMError("ANTHROPIC_API_KEY is required for the anthropic backend")
        return AnthropicLLM(api_key=api_key, model=model, base_url=base_url)
    raise ValueError(f"unknown llm backend {kind!r}")
