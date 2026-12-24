import json

import httpx
import pytest

from local_coder.config import Config, ModelConfig
from local_coder.model import (
    Chunk,
    FakeModelClient,
    ModelClient,
    ModelError,
    ModelNotReady,
    ServerUnavailable,
    StructuredOutputError,
)

NATIVE = {
    "models": [
        {
            "type": "llm",
            "key": "coder",
            "max_context_length": 32768,
            "loaded_instances": [{"id": "coder:2", "config": {"context_length": 16000}}],
        },
        {"type": "llm", "key": "idle", "max_context_length": 4096, "loaded_instances": []},
        {"type": "embedding", "key": "embed", "loaded_instances": []},
    ]
}
MESSAGES = [{"role": "user", "content": "hi"}]
SCHEMA = {
    "type": "object",
    "properties": {
        "picks": {"type": "array", "maxItems": 2, "items": {"type": "string", "enum": ["a", "b"]}}
    },
    "required": ["picks"],
    "additionalProperties": False,
}


def sse(*events):
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"


def delta(finish=None, **content):
    return {"choices": [{"delta": content, "finish_reason": finish}]}


def client_for(chat_body="", name="coder", native=NATIVE, **model):
    sent = []

    def handle(request):
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, json=native)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "coder"}]})
        sent.append(json.loads(request.content))
        return httpx.Response(200, text=chat_body)

    config = Config(model=ModelConfig(name=name, **model))
    client = ModelClient(config, transport=httpx.MockTransport(handle))
    client.sent = sent
    return client


def test_lists_language_models_with_load_state():
    models = client_for().list_models()
    assert [(m.id, m.key, m.loaded, m.context_tokens) for m in models] == [
        ("coder:2", "coder", True, 16000),
        ("idle", "idle", False, None),
    ]


def test_falls_back_when_native_api_is_missing():
    client = client_for(native={"error": "Unexpected endpoint"})
    model = client.resolve()
    assert model.loaded is None
    assert client.context_size(model).tokens == 8192


@pytest.mark.parametrize(
    ("name", "message"), [("", "No model"), ("typo", "no model named"), ("idle", "not loaded")]
)
def test_never_chats_with_a_model_that_is_not_ready(name, message):
    client = client_for(name=name)
    with pytest.raises(ModelNotReady, match=message):
        list(client.chat(MESSAGES, 10))
    assert client.sent == []


@pytest.mark.parametrize(("configured", "expected"), [(None, 16000), (9000, 9000), (99999, 16000)])
def test_context_size(configured, expected):
    client = client_for(context_tokens=configured)
    assert client.context_size(client.resolve()).tokens == expected


def test_streams_thinking_and_text_separately():
    usage = {"prompt_tokens": 3}
    body = sse(
        delta(reasoning_content="hmm"),
        delta(content="Hel"),
        delta(content="lo"),
        delta(finish="stop"),
        {"choices": [], "usage": usage},
    )
    client = client_for(body)
    assert list(client.chat(MESSAGES, 10)) == [
        Chunk("thinking", "hmm"),
        Chunk("text", "Hel"),
        Chunk("text", "lo"),
        Chunk("end", finish_reason="stop", usage=usage),
    ]
    assert client.sent[0]["model"] == "coder:2"


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ('event: error\ndata: {"error": {"message": "bad schema"}}\n\n', "bad schema"),
        ('{"error": "Unexpected endpoint"}', "Unexpected endpoint"),
        (f"data: {json.dumps(delta(content='partial'))}\n\n", "ended early"),
    ],
)
def test_errors_inside_a_200_reply(body, message):
    with pytest.raises(ModelError, match=message):
        list(client_for(body).chat(MESSAGES, 10))


def test_unreachable_server_names_the_setting():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    client = ModelClient(Config(), transport=httpx.MockTransport(refuse))
    with pytest.raises(ServerUnavailable, match="server.base_url"):
        client.list_models()


ONLY_THINKING = [Chunk("thinking", "..."), Chunk("end", finish_reason="length")]


def test_fails_when_thinking_uses_the_whole_limit():
    client = FakeModelClient([ONLY_THINKING])
    with pytest.raises(ModelError, match="max_output_tokens"):
        list(client.chat(MESSAGES, 100))
    assert len(client.requests) == 1  # a silent retry could take minutes


def test_sends_a_thinking_limit_only_if_there_is_one():
    client = client_for(sse(delta(content="Hi"), delta(finish="stop")))
    list(client.chat(MESSAGES, 10, max_thinking=5))
    list(client.chat(MESSAGES, 10))
    assert [body.get("thinking_budget_tokens") for body in client.sent] == [5, None]


@pytest.mark.parametrize(("thoughts", "works"), [(55, True), (400, False), (0, None)])
def test_notices_whether_the_thinking_limit_works(thoughts, works):
    reply = [Chunk("thinking", "x")] * thoughts + [Chunk("end", finish_reason="length")]
    assert FakeModelClient([reply]).limits_thinking() is works


def test_choose_retries_with_the_problem_then_gives_up():
    client = FakeModelClient(['{"picks": ["invented"]}', '{"picks": ["a"]}'])
    assert client.choose(MESSAGES, SCHEMA, 50) == {"picks": ["a"]}
    assert "invented" in client.requests[1]["messages"][-1]["content"]

    with pytest.raises(StructuredOutputError):
        FakeModelClient(["not json", '{"picks": ["a", "a", "b"]}']).choose(MESSAGES, SCHEMA, 50)


def embedding_client(reply, loaded=("embed",)):
    sent = []

    def handle(request):
        if request.url.path == "/api/v1/models":
            instances = [{"id": name, "config": {}} for name in loaded]
            models = [{"type": "embedding", "key": "embed", "loaded_instances": instances}]
            return httpx.Response(200, json={"models": models})
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=reply)

    client = ModelClient(Config(), transport=httpx.MockTransport(handle))
    client.sent = sent
    return client


def test_embed_returns_vectors_in_order():
    reply = {"data": [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]}
    client = embedding_client(reply, loaded=["embed:2"])
    assert client.embed("embed", ["a", "b"]) == [[1.0], [2.0]]
    assert client.sent == [{"model": "embed:2", "input": ["a", "b"]}]


def test_embed_needs_the_configured_model_to_be_loaded():
    # LM Studio would otherwise answer with another embedding model.
    for client, name in ((embedding_client({}, loaded=[]), "embed"), (embedding_client({}), "x")):
        with pytest.raises(ModelNotReady, match="understand.intent_model"):
            client.embed(name, ["a"])
        assert client.sent == []


@pytest.mark.parametrize("reply", [{"error": "bad"}, {"data": []}, [], {"data": [{"index": 0}]}])
def test_embed_reports_bad_replies(reply):
    with pytest.raises(ModelError, match="could not embed"):
        embedding_client(reply).embed("embed", ["a"])
