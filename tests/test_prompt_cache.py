"""Inspect requests after LangChain and SDK serialization, entirely offline."""

import json

import httpx
import pytest

from llm_summary import net
from llm_summary.llm import OpenAISummarizer, _OBJECT_SYSTEM
from llm_summary.metrics import CountingSummarizer, MetricsCollector

from conftest import make_pr


@pytest.fixture
def capture(config, monkeypatch):
    requests = []

    def respond(request):
        assert request.url.path.endswith("/chat/completions")
        body = json.loads(request.content)
        requests.append(body)
        cacheable = "prompt_cache_breakpoint" in str(body["messages"])
        content = "mock"
        if body.get("response_format") and len(requests) > 1:
            content = '{"date": "2026-06-27", "repo": "r"}'
        return httpx.Response(200, json={
            "id": "test", "model": config.llm.model, "object": "chat.completion",
            "created": 1,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {
                "prompt_tokens": 1500, "completion_tokens": 100, "total_tokens": 1600,
                "prompt_tokens_details": {
                    "cached_tokens": 1100 if cacheable and len(requests) > 1 else 0,
                    "cache_write_tokens": 1100 if cacheable and len(requests) == 1 else 0,
                },
            },
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(net, "build_httpx_client", lambda cfg: client)
        yield requests


def test_cached_prefix_and_grouped_input(config, capture):
    metrics = MetricsCollector()
    llm = CountingSummarizer(OpenAISummarizer(config), metrics)
    events = [
        {"event_type": "opened", "created_at": "2026-06-27T01:00:00Z"},
        {"event_type": "reviewed", "created_at": "2026-06-27T11:00:00Z",
         "body": "Please add tests.", "payload_json": '{"state":"CHANGES_REQUESTED"}'},
    ]
    pr = make_pr()
    llm.update_object_summary("", events, pr)
    llm.update_object_summary("Earlier context", events, pr)
    llm.initial_object_summary(pr)
    llm.summarize_head_diff("aaa", "bbb", {})
    assert len(capture) == metrics.llm_requests == 4
    for request in capture:
        assert request["model"] == "gpt-6.1-terra"
        assert "temperature" not in request
        assert request["prompt_cache_options"] == {"mode": "explicit"}
        system, user = request["messages"]
        assert system["content"] == [{
            "type": "text", "text": _OBJECT_SYSTEM, "prompt_cache_breakpoint": {"mode": "explicit"},
        }]
        assert "prompt_cache_breakpoint" not in str(user)
    first = capture[0]["messages"][1]["content"]
    assert first.count("Please add tests.") == 1
    data = json.loads(first.split("<input>")[1].split("</input>")[0])
    assert [e["type"] for e in data["events"]] == ["opened", "reviewed"]
    assert data["events"][1]["payload"]["state"] == "CHANGES_REQUESTED"
    assert data["object"]["body"] == pr["body"]
    assert "Earlier context" in capture[1]["messages"][1]["content"]
    assert metrics.cache_read_tokens == 3300
    assert metrics.cache_write_tokens == 1100
    assert metrics.input_tokens == 6000
    assert metrics.output_tokens == 400
    assert metrics.cost_usd == pytest.approx((3300 * 0.05 + 1100 * 1.25 + 1600 + 400 * 5) / 1e6)


def test_one_off_no_breakpoint_and_billed_json_retry(config, capture):
    metrics = MetricsCollector()
    llm = CountingSummarizer(OpenAISummarizer(config), metrics)
    llm.daily_view_model({"date": "2026-06-27"})
    assert len(capture) == metrics.llm_requests == 2
    for request in capture:
        assert request["model"] == "gpt-6.1-terra"
        assert "temperature" not in request
        assert request["prompt_cache_options"] == {"mode": "explicit"}
        assert "prompt_cache_breakpoint" not in str(request)
        assert request["response_format"] == {"type": "json_object"}
    assert metrics.input_tokens == 3000
    assert metrics.output_tokens == 200
    assert metrics.cache_read_tokens == metrics.cache_write_tokens == 0
    assert metrics.cost_usd == pytest.approx((3000 + 200 * 5) / 1e6)


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6.1-terra-2026-12-01", "gpt-5.6-terra"])
def test_cache_controls_for_supported_model_names(config, capture, model):
    config.llm.model = model
    OpenAISummarizer(config).initial_object_summary(make_pr())
    (request,) = capture
    assert request["prompt_cache_options"] == {"mode": "explicit"}
    assert request["messages"][0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert "temperature" not in request


def test_legacy_model_omits_cache_controls(config, capture):
    config.llm.model = "gpt-4o"
    OpenAISummarizer(config).initial_object_summary(make_pr())
    assert capture[0]["temperature"] == config.llm.temperature
    assert "prompt_cache" not in str(capture)
    assert isinstance(capture[0]["messages"][0]["content"], str)


def test_context_overflow_splits_in_order_without_dropping_events(config, monkeypatch):
    import openai

    calls = []

    def chat(user, **kwargs):
        data = json.loads(user.split("<input>")[1].split("</input>")[0])
        events = data["events"]
        calls.append((data["previous_summary"], [event["body"] for event in events]))
        if len(events) > 1:
            raise openai.BadRequestError(
                "context overflow",
                response=httpx.Response(400, request=httpx.Request("POST", "https://example.org")),
                body={"code": "context_length_exceeded"},
            )
        return data["previous_summary"] + events[0]["body"]

    llm = OpenAISummarizer(config)
    monkeypatch.setattr(llm, "_chat", chat)
    events = [
        {"event_type": "commented", "created_at": "2026-06-27T01:00:00Z", "body": letter}
        for letter in "ab"
    ]
    assert llm.update_object_summary("", events, make_pr()) == "ab"
    assert calls == [("", ["a", "b"]), ("", ["a"]), ("a", ["b"])]
