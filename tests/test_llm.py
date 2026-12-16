import json

import httpx
import pytest

from filings_qa.generation.answer import SourceBlock, build_user_prompt, parse_citations
from filings_qa.generation.llm import ANTHROPIC_VERSION, AnthropicLLM, LLMError, MockLLM

SOURCES = [
    SourceBlock(1, 10, "AAPL 10-K | Part II Item 7", "Total net sales | 478,834 | 416,161"),
    SourceBlock(2, 11, "AAPL 10-K | Part II Item 1A", "Competition is intense in all markets."),
]


def test_mock_llm_cites_the_source_that_answers_the_question():
    user = build_user_prompt("What were total net sales?", SOURCES)
    resp = MockLLM().complete("sys", user)
    assert "478,834" in resp.text
    valid, invalid = parse_citations(resp.text, n_sources=2)
    assert valid == [1] and invalid == []
    assert resp.usage_is_estimate and resp.output_tokens > 0


def test_mock_llm_abstains_when_nothing_overlaps():
    user = build_user_prompt("Who won the football match?", SOURCES)
    assert "cannot find" in MockLLM().complete("sys", user).text


def test_prompt_escapes_quotes_in_labels():
    src = [SourceBlock(1, 1, 'label with "quotes"', "text")]
    assert "label=\"label with 'quotes'\"" in build_user_prompt("q?", src)


def test_parse_citations_separates_valid_and_invalid():
    valid, invalid = parse_citations("A [1] then B [3] and C [1].", n_sources=2)
    assert valid == [1] and invalid == [3]


def _anthropic_response(text, stop="end_turn"):
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}],
        "stop_reason": stop,
        "usage": {"input_tokens": 1200, "output_tokens": 60},
    }


def test_anthropic_backend_sends_messages_api_shape_and_parses_usage():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_anthropic_response("Net sales were 478,834 [1]."))

    llm = AnthropicLLM("test-key", "claude-haiku-5-5", transport=httpx.MockTransport(handler))
    resp = llm.complete("system text", "user text", max_tokens=300)
    assert seen["headers"]["x-api-key"] == "test-key"
    assert seen["headers"]["anthropic-version"] == ANTHROPIC_VERSION
    assert seen["body"]["model"] == "claude-haiku-5-5"
    assert seen["body"]["system"] == "system text"
    assert seen["body"]["messages"] == [{"role": "user", "content": "user text"}]
    assert seen["body"]["max_tokens"] == 300
    assert "temperature" not in seen["body"]
    assert resp.text == "Net sales were 478,834 [1]."
    assert (resp.input_tokens, resp.output_tokens) == (1200, 60)
    assert resp.usage_is_estimate is False


def test_anthropic_backend_retries_on_429_then_succeeds():
    calls = {"n": 0}
    sleeps = []

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"type": "error"})
        return httpx.Response(200, json=_anthropic_response("ok [1]"))

    llm = AnthropicLLM(
        "k", "claude-haiku-5-5", transport=httpx.MockTransport(handler), sleep=sleeps.append
    )
    assert llm.complete("s", "u").text == "ok [1]"
    assert calls["n"] == 2 and sleeps == [2]


def test_anthropic_backend_surfaces_client_errors():
    llm = AnthropicLLM(
        "k",
        "claude-haiku-5-5",
        transport=httpx.MockTransport(lambda r: httpx.Response(400, text="bad")),
    )
    with pytest.raises(LLMError):
        llm.complete("s", "u")


def test_refusal_returns_empty_text_with_stop_reason():
    llm = AnthropicLLM(
        "k",
        "claude-haiku-5-5",
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json=_anthropic_response("ignored", stop="refusal"))
        ),
    )
    resp = llm.complete("s", "u")
    assert resp.text == "" and resp.stop_reason == "refusal"
