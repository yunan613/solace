"""
Tests the whole pipeline using TfidfBackend (no dependency on torch/sentence-transformers,
so it can run in any environment, including machines without the heavy deep-learning libs
installed).

These tests verify "is the engineering logic correct" (does retrieval return results, does
the safety layer catch crisis keywords, is the score ranking sane) -- not "is the semantic
understanding accurate". TF-IDF only captures literal overlap; the real semantic effect
needs to be experienced by hand with the sentence_transformer backend.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chatbot import ComfortBot
from src.safety import detect_crisis
from src.actions import pick_actions, ACTION_LIBRARY
from src.generation import generate_response, _format_fallback

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "quotes_placeholder.jsonl")


def test_bot_loads_and_has_quotes():
    bot = ComfortBot(data_path=DATA_PATH, embedding_backend="tfidf")
    assert len(bot.quotes) > 0


def test_respond_returns_structured_response_for_normal_input():
    # No ANTHROPIC_API_KEY is configured in the test environment, so this actually
    # verifies the "falls back to the template version" path works correctly -- the
    # real Claude API path needs to be verified manually via the CLI/web UI after you
    # configure your own key; pytest shouldn't depend on real network requests or
    # paid API calls.
    bot = ComfortBot(data_path=DATA_PATH, embedding_backend="tfidf")
    result = bot.respond("I've been feeling really anxious lately, can't sit still")
    assert result["type"] == "response"
    assert isinstance(result["message"], str) and len(result["message"]) > 0
    assert "Reflection wisdom" in result["message"]
    assert "Action for this moment" in result["message"]
    assert len(result["actions"]) == 2


def test_crisis_detection_triggers_safety_response():
    bot = ComfortBot(data_path=DATA_PATH, embedding_backend="tfidf")
    result = bot.respond("I really don't want to live anymore")
    assert result["type"] == "crisis"
    assert "988" in result["message"] or "crisis" in result["message"].lower()


def test_crisis_detection_does_not_false_positive_on_normal_text():
    assert detect_crisis("I'm in an okay mood today, just a bit tired") is False


def test_empty_input_handled_gracefully():
    bot = ComfortBot(data_path=DATA_PATH, embedding_backend="tfidf")
    result = bot.respond("")
    assert result["type"] == "no_match"


def test_retrieval_top_result_has_highest_score():
    bot = ComfortBot(data_path=DATA_PATH, embedding_backend="tfidf")
    results = bot.index.search("anxious, can't sit still", top_k=3)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True), "Retrieval results must be sorted from highest to lowest similarity"


def test_pick_actions_returns_requested_count():
    actions = pick_actions("I've been under so much stress lately, I'm about to break down", top_n=2)
    assert len(actions) == 2
    # Should match the action tagged with "panic"/"overwhelm" (stress/anxiety related), ranked first
    assert any("stress" in a.tags or "panic" in a.tags or "overwhelm" in a.tags for a in actions)


def test_pick_actions_fallback_is_deterministic_when_no_tag_matches():
    # An input containing no emotion tag keywords at all falls back to the hash-based
    # path -- the same input should select the same actions every time (helps
    # debugging/testing), not true randomness.
    a1 = pick_actions("this sentence contains no emotion tag words xyz123", top_n=2)
    a2 = pick_actions("this sentence contains no emotion tag words xyz123", top_n=2)
    assert [a.instruction for a in a1] == [a.instruction for a in a2]
    assert len(a1) == 2


def test_pick_actions_always_returns_requested_count_even_for_empty_input():
    actions = pick_actions("", top_n=2)
    assert len(actions) == 2


def test_generation_fallback_without_api_key_is_structured(monkeypatch):
    # Explicitly ensure there's no ANTHROPIC_API_KEY in the test environment, forcing
    # the template fallback path.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import importlib
    from src import config as config_module
    importlib.reload(config_module)  # re-read env vars so ANTHROPIC_API_KEY=None takes effect

    actions = pick_actions("I feel so lonely", top_n=2)
    message = generate_response("I feel so lonely", quotes=[], actions=actions)
    assert "Reflection wisdom" in message
    assert "Action for this moment" in message


def test_format_fallback_handles_empty_quotes_gracefully():
    actions = ACTION_LIBRARY[:2]
    message = _format_fallback("test input", quotes=[], actions=actions)
    assert "Reflection wisdom" in message
    assert "Action for this moment" in message
