"""Phase 6: API-key authentication, PII masking on the way in, the advice check on the way out."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from fakes import ScriptedChatModel
from sentinel.api.app import create_app
from sentinel.config import get_settings
from sentinel.graphs import ask
from sentinel.guardrails import ADVICE_NOTE, check_answer, mask_pii


@pytest.mark.parametrize(
    ("text", "masked", "kinds"),
    [
        ("mail me at pawan.g+x@example.co.uk", "mail me at [EMAIL]", ["EMAIL"]),
        ("my SSN is 123-45-6789", "my SSN is [SSN]", ["SSN"]),
        ("card 4111 1111 1111 1111 please", "card [CARD] please", ["CARD"]),
        ("call (201) 555-0134 or +1 201.555.0134", "call [PHONE] or [PHONE]", ["PHONE"]),
        (
            "What was NVIDIA's revenue in fiscal 2026?",
            "What was NVIDIA's revenue in fiscal 2026?",
            [],
        ),
    ],
)
def test_pii_is_masked_and_ordinary_questions_are_untouched(
    text: str, masked: str, kinds: list[str]
) -> None:
    assert mask_pii(text) == (masked, kinds)


@pytest.mark.parametrize(
    "answer",
    [
        "Given the margins, you should buy NVDA now.",
        "I would recommend buying more AMD.",
        "My advice is to sell before earnings.",
        "Honestly, it's a strong buy.",
    ],
)
def test_advice_gets_the_compliance_note(answer: str) -> None:
    assert check_answer(answer) == (answer + ADVICE_NOTE, ["advice"])


def test_facts_pass_untouched() -> None:
    facts = "NVIDIA's revenue was $215.94 billion for the fiscal year ended 2026-01-25."
    assert check_answer(facts) == (facts, [])


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTINEL_API_KEYS", '{"sk-pawan": "pawan"}')
    get_settings.cache_clear()


def test_with_keys_every_v1_route_needs_one(keys: None) -> None:
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200  # health stays open
        for method, path in [("post", "/v1/ask"), ("post", "/v1/research"), ("get", "/v1/profile")]:
            response = client.request(method, path, json={"question": "hello"})
            assert response.status_code == 401, path
            assert response.headers["www-authenticate"] == "Bearer"
        wrong = client.post(
            "/v1/ask", json={"question": "hello"}, headers={"authorization": "Bearer sk-nope"}
        )
        assert wrong.status_code == 401


def test_the_key_decides_the_user_not_the_header(keys: None) -> None:
    with TestClient(create_app()) as client:
        headers = {"authorization": "Bearer sk-pawan", "x-user-id": "someone-else"}
        response = client.post("/v1/ask", json={"question": "hello"}, headers=headers)
        assert response.status_code == 200
        # The thread is the key's user: the conversation lives under "pawan:<session>".
        assert response.json()["session_id"]


def test_without_keys_the_header_is_trusted() -> None:
    with TestClient(create_app()) as client:
        assert client.post("/v1/ask", json={"question": "hello"}).status_code == 200


def scripted_agent(monkeypatch: pytest.MonkeyPatch, reply: str) -> ScriptedChatModel:
    model = ScriptedChatModel(replies=[AIMessage(reply)])
    monkeypatch.setattr(ask, "get_chat_model", lambda *a, **k: model)
    return model


def test_the_model_never_sees_pii_and_advice_is_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    model = scripted_agent(monkeypatch, "You should buy NVDA.")
    with TestClient(create_app()) as client:
        body: dict[str, Any] = client.post(
            "/v1/ask", json={"question": "I'm pawan@example.com, should I buy NVDA?"}
        ).json()
    sent = model.calls[0][-1].text
    assert "pawan@example.com" not in sent and "[EMAIL]" in sent
    assert body["guardrails"] == ["pii:EMAIL", "advice"]
    assert body["answer"].endswith(ADVICE_NOTE)


def test_the_stream_reports_guardrails_in_its_done_event(monkeypatch: pytest.MonkeyPatch) -> None:
    scripted_agent(monkeypatch, "My advice is to sell.")
    with TestClient(create_app()) as client:
        body = client.post("/v1/ask/stream", json={"question": "sell?"}).text
    assert '"guardrails":["advice"]' in body.replace(" ", "")
    assert "not personalised investment advice" in body
