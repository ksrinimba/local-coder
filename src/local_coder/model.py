"""Client for LM Studio's OpenAI-compatible API.

LM Studio behaviours this module guards against (observed on a real server):
- A request naming an unknown model is silently answered by whichever model is loaded.
- The same goes for embedding models.
- Unknown endpoints and failed requests can return HTTP 200 with an `error` body.
- Reasoning tokens count toward max_tokens, so an answer can come back empty.
"""

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from local_coder.config import Config

FALLBACK_CONTEXT_TOKENS = 8192

Message = dict[str, str]

PROBE: list[Message] = [
    {"role": "user", "content": "How many prime numbers are below 60? Check each candidate."}
]
PROBE_LIMIT = 50  # tokens


class ModelError(Exception):
    """The model or server could not do what was asked."""


class ServerUnavailable(ModelError):
    """The server could not be reached."""


class ModelNotReady(ModelError):
    """The configured model is missing, unset or not loaded."""


class StructuredOutputError(ModelError):
    """The model did not return valid structured output, even after a retry."""


@dataclass(frozen=True)
class ModelInfo:
    id: str  # name to use in requests
    key: str  # name in the LM Studio library; differs from id for renamed instances
    loaded: bool | None  # None when the server does not say
    context_tokens: int | None = None  # as loaded
    max_context_tokens: int | None = None  # supported by the model


@dataclass(frozen=True)
class ContextSize:
    tokens: int
    note: str


@dataclass(frozen=True)
class Chunk:
    """Part of a reply. Thinking must never be shown as the answer.

    The last chunk has kind "end". Its finish_reason is "length" if the answer was cut off.
    """

    kind: Literal["thinking", "text", "end"]
    text: str = ""
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None


def schema_problem(value: Any, schema: dict[str, Any], where: str = "reply") -> str | None:
    """Check value against the small part of JSON Schema that this project uses."""
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int}
    kind = schema.get("type")
    if kind is not None:
        if kind not in types:
            raise ValueError(f"unsupported schema type: {kind}")
        if not isinstance(value, types[kind]) or (kind == "integer" and isinstance(value, bool)):
            return f"{where} must be of type {kind}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{where} must be one of the allowed values, not {value!r}"
    if kind == "object":
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                return f"{where}.{name} is missing"
        for name, item in value.items():
            if name in properties:
                if problem := schema_problem(item, properties[name], f"{where}.{name}"):
                    return problem
            elif schema.get("additionalProperties") is False:
                return f"{where}.{name} is not allowed"
    if kind == "array":
        if len(value) > schema.get("maxItems", len(value)):
            return f"{where} has more than {schema['maxItems']} items"
        for index, item in enumerate(value):
            if problem := schema_problem(item, schema.get("items", {}), f"{where}[{index}]"):
                return problem
    return None


class BaseModelClient:
    """Retry and validation logic shared by the real and fake clients."""

    def list_models(self) -> list[ModelInfo]:
        raise NotImplementedError

    def context_tokens(self) -> int:
        """The context size of the model that will answer. Fails if it is not loaded."""
        raise NotImplementedError

    def _stream(
        self,
        messages: Sequence[Message],
        max_tokens: int,
        schema: dict[str, Any] | None,
        max_thinking: int,
    ) -> Iterator[Chunk]:
        raise NotImplementedError

    def embed(self, model: str, texts: Sequence[str]) -> list[list[float]]:
        """Return a vector for each text, using an embedding model that is already loaded."""
        raise NotImplementedError

    def chat(
        self,
        messages: Sequence[Message],
        max_tokens: int,
        *,
        schema: dict[str, Any] | None = None,
        max_thinking: int = 0,
    ) -> Iterator[Chunk]:
        """Stream a reply. Fails if thinking uses up the whole output limit.

        max_thinking is the number of tokens after which the model has to answer, or 0 for no limit.
        """
        has_text = False
        for chunk in self._stream(messages, max_tokens, schema, max_thinking):
            has_text = has_text or (chunk.kind == "text" and bool(chunk.text.strip()))
            if chunk.kind == "end" and not has_text:
                if chunk.finish_reason != "length":
                    raise ModelError("The model returned an empty answer.")
                raise ModelError(
                    f"The model used all {max_tokens:,} output tokens for thinking. Ask about "
                    "something smaller, or increase model.max_output_tokens."
                )
            yield chunk

    def choose(
        self,
        messages: Sequence[Message],
        schema: dict[str, Any],
        max_tokens: int,
        max_thinking: int = 0,
    ) -> dict[str, Any]:
        """Get JSON matching schema, which must describe an object. Retries once if invalid."""
        conversation = list(messages)
        problem = ""
        for _ in range(2):
            chunks = self.chat(conversation, max_tokens, schema=schema, max_thinking=max_thinking)
            raw = "".join(chunk.text for chunk in chunks if chunk.kind == "text")
            try:
                value = json.loads(raw)
            except ValueError as exc:
                problem = f"reply is not valid JSON: {exc}"
            else:
                problem = schema_problem(value, schema) or ""
                if not problem:
                    return value
            conversation = [
                *messages,
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That was invalid: {problem}. Reply again."},
            ]
        raise StructuredOutputError(f"The model did not return a valid choice: {problem}")

    def limits_thinking(self) -> bool | None:
        """Test whether a thinking limit works. None if the model thinks too little to tell."""
        chunks = self._stream(PROBE, 8 * PROBE_LIMIT, None, PROBE_LIMIT)
        thinking = sum(chunk.kind == "thinking" for chunk in chunks)  # about one token each
        if thinking > 2 * PROBE_LIMIT:
            return False
        return True if thinking > PROBE_LIMIT / 2 else None


class ModelClient(BaseModelClient):
    def __init__(self, config: Config, transport: httpx.BaseTransport | None = None):
        self.config = config
        self.base_url = config.server.base_url
        # trust_env=False: proxy variables must not route source code off this machine.
        self._http = httpx.Client(
            timeout=httpx.Timeout(config.server.timeout_seconds, connect=5),
            transport=transport,
            trust_env=False,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "ModelClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _transport_error(self, exc: httpx.TransportError) -> ModelError:
        if isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout):
            return ServerUnavailable(
                f"Could not reach LM Studio at {self.base_url}.\n"
                "Start it with `lms server start`, or correct server.base_url "
                "(`lms server status` shows the port)."
            )
        if isinstance(exc, httpx.TimeoutException):
            return ModelError(
                f"LM Studio sent nothing for {self.config.server.timeout_seconds} seconds. "
                "Increase server.timeout_seconds if the model is just slow."
            )
        return ModelError(f"Lost the connection to LM Studio: {exc}")

    def _get(self, url: str) -> dict[str, Any]:
        try:
            response = self._http.get(url, timeout=10)
        except httpx.TransportError as exc:
            raise self._transport_error(exc) from exc
        try:
            data = response.json()
        except ValueError:
            data = None
        if response.is_error or not isinstance(data, dict) or "error" in data:
            raise ModelError(
                f"Unexpected reply from {url} (HTTP {response.status_code}). "
                "Check that server.base_url points to LM Studio."
            )
        return data

    def list_models(self) -> list[ModelInfo]:
        """List language models, using LM Studio's own API for load state and context size."""
        try:
            data = self._native_models()
            return self._parse_native(data)
        except ServerUnavailable:
            raise
        except (ModelError, KeyError, TypeError, AttributeError):
            pass  # native API missing or changed: use the standard endpoint
        data = self._get(self.base_url + "/models")
        try:
            return [ModelInfo(id=item["id"], key=item["id"], loaded=None) for item in data["data"]]
        except (KeyError, TypeError) as exc:
            raise ModelError(f"Could not read the model list from {self.base_url}.") from exc

    def _native_models(self) -> dict[str, Any]:
        return self._get(self.base_url.removesuffix("/v1") + "/api/v1/models")

    def _embedding_model(self, name: str) -> str:
        """Confirm that an embedding model is loaded, and return the name to use in requests."""
        try:
            for item in self._native_models()["models"]:
                ids = [instance["id"] for instance in item["loaded_instances"]]
                if item["type"] == "embedding" and ids and name in (item["key"], *ids):
                    return name if name in ids else ids[0]
        except (KeyError, TypeError, AttributeError) as exc:
            raise ModelError(f"Could not read the model list from {self.base_url}.") from exc
        raise ModelNotReady(
            f"The embedding model {name!r} is not loaded in LM Studio (understand.intent_model)."
        )

    def embed(self, model: str, texts: Sequence[str]) -> list[list[float]]:
        payload = {"model": self._embedding_model(model), "input": list(texts)}
        try:
            response = self._http.post(self.base_url + "/embeddings", json=payload)
        except httpx.TransportError as exc:
            raise self._transport_error(exc) from exc
        try:
            items = sorted(response.json()["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in items]
        except (ValueError, KeyError, TypeError):
            vectors = []
        if response.is_error or len(vectors) != len(texts) or not all(vectors):
            raise ModelError(f"LM Studio could not embed the text: {response.text[:300]}")
        return vectors

    @staticmethod
    def _parse_native(data: dict[str, Any]) -> list[ModelInfo]:
        models = []
        for item in data["models"]:
            if item["type"] != "llm":
                continue
            key, maximum = item["key"], item.get("max_context_length")
            instances = item["loaded_instances"]
            for instance in instances:
                context = instance["config"].get("context_length")
                models.append(ModelInfo(instance["id"], key, True, context, maximum))
            if not instances:
                models.append(ModelInfo(key, key, False, None, maximum))
        return models

    def resolve(self, models: Sequence[ModelInfo] | None = None) -> ModelInfo:
        """Find the configured model and confirm it is loaded."""
        name = self.config.model.name
        models = self.list_models() if models is None else models
        found = next((item for item in models if item.id == name), None) or next(
            (item for item in models if item.key == name), None
        )
        if not name:
            raise ModelNotReady("No model is set. Set model.name to a loaded model.")
        if found is None:
            raise ModelNotReady(f"LM Studio has no model named {name!r}. Correct model.name.")
        if found.loaded is False:
            raise ModelNotReady(
                f"{name!r} is not loaded. Load it in LM Studio, "
                "or set model.name to a loaded model."
            )
        return found

    def context_size(self, model: ModelInfo) -> ContextSize:
        configured, loaded = self.config.model.context_tokens, model.context_tokens
        if configured is None:
            if loaded is None:
                return ContextSize(
                    FALLBACK_CONTEXT_TOKENS,
                    "default, because LM Studio did not report it; set model.context_tokens",
                )
            return ContextSize(loaded, "from LM Studio")
        if loaded is not None and configured > loaded:
            return ContextSize(
                loaded, f"model.context_tokens is {configured}, but the model is loaded with less"
            )
        return ContextSize(configured, "from model.context_tokens")

    def context_tokens(self) -> int:
        return self.context_size(self.resolve()).tokens

    def _stream(
        self,
        messages: Sequence[Message],
        max_tokens: int,
        schema: dict[str, Any] | None,
        max_thinking: int,
    ) -> Iterator[Chunk]:
        # Resolved every time: if the model was unloaded, another would silently answer.
        payload: dict[str, Any] = {
            "model": self.resolve().id,
            "messages": list(messages),
            "temperature": self.config.model.temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if max_thinking:
            # A llama.cpp setting that LM Studio passes on but does not document.
            payload["thinking_budget_tokens"] = max_thinking
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "choice", "strict": True, "schema": schema},
            }
        url = self.base_url + "/chat/completions"
        try:
            with self._http.stream("POST", url, json=payload) as response:
                if response.is_error:
                    response.read()
                    raise ModelError(
                        f"LM Studio returned HTTP {response.status_code}: {response.text[:500]}"
                    )
                yield from self._parse_stream(response.iter_lines())
        except httpx.TransportError as exc:
            raise self._transport_error(exc) from exc

    @staticmethod
    def _parse_stream(lines: Iterator[str]) -> Iterator[Chunk]:
        finish_reason = usage = None
        for line in lines:
            # A plain JSON body (no "data:" prefix) is how some errors arrive.
            body = line.removeprefix("data:").strip()
            if body == "[DONE]":
                break
            if not body.startswith("{"):
                continue
            try:
                event = json.loads(body)
            except ValueError as exc:
                raise ModelError(f"LM Studio sent an unreadable reply: {body[:200]}") from exc
            if error := event.get("error"):
                message = error.get("message") if isinstance(error, dict) else error
                raise ModelError(f"LM Studio reported an error: {message}")
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if thinking := delta.get("reasoning_content"):
                    yield Chunk("thinking", thinking)
                if text := delta.get("content"):
                    yield Chunk("text", text)
                finish_reason = choice.get("finish_reason") or finish_reason
        if finish_reason is None:
            raise ModelError("The reply from LM Studio ended early.")
        yield Chunk("end", finish_reason=finish_reason, usage=usage)


class FakeModelClient(BaseModelClient):
    """Replays scripted replies, so tests need no server.

    Each reply is the answer text, or a list of chunks for full control.
    """

    def __init__(self, replies: Sequence[str | list[Chunk]]):
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo("fake", "fake", True, FALLBACK_CONTEXT_TOKENS, FALLBACK_CONTEXT_TOKENS)]

    def context_tokens(self) -> int:
        return 32768

    def _stream(
        self,
        messages: Sequence[Message],
        max_tokens: int,
        schema: dict[str, Any] | None,
        max_thinking: int,
    ) -> Iterator[Chunk]:
        self.requests.append(
            {
                "messages": list(messages),
                "max_tokens": max_tokens,
                "schema": schema,
                "max_thinking": max_thinking,
            }
        )
        if not self.replies:
            raise AssertionError("FakeModelClient ran out of replies")
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            reply = [Chunk("text", reply), Chunk("end", finish_reason="stop")]
        yield from reply
