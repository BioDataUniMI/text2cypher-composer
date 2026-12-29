import pytest
from langchain_core.runnables import RunnableLambda

from text2cypher_composer.llm import (
    DEFAULT_MAX_TOKENS,
    REASONING_MAX_TOKENS,
    is_openai_reasoning_model,
    llm_backend_for,
    resolve_model,
    resolve_pruning_model,
)


def test_backend_detection():
    assert llm_backend_for("gpt-4o") == "openai"
    assert llm_backend_for("gpt-4o-mini") == "openai"
    assert llm_backend_for("ft:gpt-4o-mini:acme::abc123") == "openai"
    assert llm_backend_for("claude-sonnet-5") == "anthropic"
    assert llm_backend_for("claude-opus-4-1") == "anthropic"
    assert llm_backend_for("gemini-2.5-pro") == "google"
    assert llm_backend_for("gemini-2.5-flash") == "google"
    assert llm_backend_for("deepseek-chat") == "deepseek"
    assert llm_backend_for("deepseek-reasoner") == "deepseek"


def test_resolve_model_passes_through_custom_runnable():
    fake = RunnableLambda(lambda x: x)
    assert resolve_model(fake) is fake


def test_resolve_pruning_model_passes_through_custom_runnable():
    fake = RunnableLambda(lambda x: x)
    assert resolve_pruning_model(fake) is fake


@pytest.mark.parametrize(
    "model, reasoning, temperature",
    [
        ("gpt-4o", False, 0),
        ("gpt-4.1-mini", False, 0),
        ("ft:gpt-4o-mini-2024-07-18:lab:gpt-5:abc", False, 0),
        ("gpt-5.4-mini", True, 0),
        ("gpt-5.1-2025-11-13", True, 0),
        ("gpt-5", True, None),
        ("gpt-5.5", True, None),
        ("gpt-6.1-sol", True, None),
        ("o3", True, None),
    ],
)
def test_openai_parameters_follow_the_model_family(monkeypatch, model, reasoning, temperature):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    bound = resolve_model(model)
    assert ("stop" in bound.kwargs) is not reasoning
    assert bound.kwargs["max_tokens"] == (REASONING_MAX_TOKENS if reasoning else DEFAULT_MAX_TOKENS)
    payload = bound.bound._get_request_payload("hi", **bound.kwargs)
    assert payload.get("temperature") == temperature
    assert ("stop" in payload) is not reasoning
    assert is_openai_reasoning_model(model) is reasoning
