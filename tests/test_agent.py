import asyncio
import json

import httpx2
import pytest

from my_nutrition_wiki.agent import Agent
from my_nutrition_wiki.models import Intent, Item, Meal


def call(arguments: str, name: str = "Intent") -> dict:
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def mock_api(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[dict],
    status: int = 200,
    finish_reason: str = "tool_calls",
) -> list[httpx2.Request]:
    requests = []

    async def send(client, request, **kwargs):
        requests.append(request)
        message = {"role": "assistant", "content": "", "tool_calls": calls}
        response = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1797249600,
            "model": "gpt-4.1-mini",
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish_reason}
            ],
        }
        return httpx2.Response(status, json=response, request=request)

    monkeypatch.setattr(httpx2.AsyncClient, "send", send)
    return requests


@pytest.mark.parametrize(
    ("base_url", "model"),
    [
        ("https://api.openai.com/v1", "gpt-4.1-mini"),
        ("https://openrouter.ai/api/v1/", "openai/gpt-4.1-mini"),
    ],
)
def test_interpret_followup(monkeypatch, base_url, model):
    text = "Суп и хлеб"
    context = json.dumps(
        {
            "initial_sent_at": "2026-12-13T23:59:59+03:00",
            "sent_at": "2026-12-14T00:01:00+03:00",
            "profiles": [{"id": "p1", "title": "Саша"}],
            "history": ["Саша сегодня поел"],
            "previous": {"action": "create", "kind": "event"},
        },
        ensure_ascii=False,
    )
    arguments = {
        "action": "create",
        "kind": "event",
        "meals": [
            {
                "profile": "p1",
                "day": "today",
                "items": [{"name": "Суп"}, {"name": "Хлеб"}],
            }
        ],
    }
    requests = mock_api(monkeypatch, [call(json.dumps(arguments))])
    agent = Agent(base_url, "test-key", model)
    intent = asyncio.run(agent.interpret(text, context))

    assert intent == Intent(
        action="create",
        kind="event",
        meals=[
            Meal(profile="p1", day="today", items=[Item(name="Суп"), Item(name="Хлеб")])
        ],
    )
    (request,) = requests
    assert str(request.url) == f"{base_url.rstrip('/')}/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    payload = json.loads(request.content)
    assert payload["model"] == model
    assert [tool["function"]["name"] for tool in payload["tools"]] == ["Intent"]
    user_data = "\n".join(
        m["content"] for m in payload["messages"] if m["role"] == "user"
    )
    assert text in user_data
    assert context in user_data


@pytest.mark.parametrize(
    "calls",
    [
        [],
        [call("{")],
        [call('{"action":"help"}', "write_file")],
        [call('{"action":"help"}'), call('{"action":"delete"}')],
        [call('{"action":"create","kind":"profile","user_id":42}')],
        [call('{"action":"create","kind":"event","meals":[{"time":"25:00"}]}')],
    ],
)
def test_reject_invalid_or_ambiguous_responses(monkeypatch, calls):
    mock_api(monkeypatch, calls)
    agent = Agent("https://api.openai.com/v1", "test-key", "gpt-4.1-mini")
    with pytest.raises(ValueError):
        asyncio.run(agent.interpret("Сегодня ел суп", "{}"))


def test_reject_truncated_response_even_if_first_call_looks_complete(monkeypatch):
    mock_api(
        monkeypatch,
        [call('{"action":"create","kind":"profile","title":"Саша"}')],
        finish_reason="length",
    )
    agent = Agent("https://api.openai.com/v1", "test-key", "gpt-4.1-mini")
    with pytest.raises(ValueError):
        asyncio.run(agent.interpret("Создай профиль Саша", "{}"))


def test_provider_failure(monkeypatch):
    mock_api(monkeypatch, [], status=401)
    agent = Agent("https://api.openai.com/v1", "test-key", "gpt-4.1-mini")
    with pytest.raises(RuntimeError):
        asyncio.run(agent.interpret("Сегодня ел суп", "{}"))


def test_help_answer_uses_documents_and_quote(monkeypatch):
    requests = mock_api(
        monkeypatch,
        [call('{"action":"help","text":"Чтобы создать профиль, укажите имя."}')],
    )
    agent = Agent("https://api.openai.com/v1", "test-key", "gpt-4.1-mini")
    answer = asyncio.run(
        agent.answer_help(
            "А как?", "Отдельные правила", "Описание профиля", "Создание профиля"
        )
    )
    assert answer == "Чтобы создать профиль, укажите имя."
    payload = json.loads(requests[0].content)
    context = json.loads(payload["messages"][1]["content"])
    assert context == {
        "RULES.md": "Отдельные правила",
        "SCHEMA.md": "Описание профиля",
        "reply_text": "Создание профиля",
    }
    assert payload["messages"][2]["content"] == "А как?"
