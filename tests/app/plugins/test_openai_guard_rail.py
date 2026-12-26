import asyncio
import gc
import json
import logging
import multiprocessing
import random
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import AsyncIterator, Awaitable, Callable, Iterable, Optional
from unittest.mock import MagicMock, AsyncMock

import aiohttp.web as web
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind

from tests.app.conftest import (
    CHAT_WIRE,
    RESPONSES_WIRE,
    ResponsesStream,
    Wire,
    parse_sse_payloads,
    responses_request,
    sse_content,
    sse_done,
    sse_event,
    sse_finish_reason,
    sse_reasoning,
    sse_tool_call,
    sse_tool_call_null_fields,
    sse_usage,
    extract_sse_field,
    extract_sse_tool_call_args,
    extract_sse_tool_call_name,
)
from app.config import ConfigError
from app.plugins.openai_guard_rail import OpenAIGuardRail
from app.plugins.openai_token_stats import OpenAITokenStats
from app.responses import AbstractMutatingResponse
from app.telemetry.tracing import (
    LLMRequest,
    get_request_trace_context,
    start_span,
    use_request_trace_context,
)

logging.getLogger("plugins.openai_guard_rail").setLevel(logging.DEBUG)


def _make_client_response() -> MagicMock:
    """Create a mock client response that records write calls."""
    response = MagicMock(spec=AbstractMutatingResponse)
    response.prepare = AsyncMock()
    response.write = AsyncMock()
    response.write_eof = AsyncMock()
    response.set_status = MagicMock()
    response.prepared = True
    response.headers = {}
    return response


def _make_web_request() -> MagicMock:
    """Create a mock web.Request."""
    return MagicMock()


def _request(messages: list[dict], stream: Optional[bool] = True) -> bytes:
    """Build a chat request body carrying the given message history.

    Args:
        messages: The conversation the client sends.
        stream: What the client asks for in the "stream" field, or None to
            leave the field out of the request entirely.

    Returns:
        The encoded request body.
    """
    body: dict[str, str | list[dict] | bool] = {"model": "test", "messages": messages}
    if stream is not None:
        body["stream"] = stream
    return json.dumps(body).encode()


def _user_message(content: str = "do something") -> dict[str, str]:
    """A user turn, as a fresh dict the caller may keep.

    Args:
        content: What the user asks for. Defaults to the opening request the
            multi-turn tests share.

    Returns:
        The user history message.
    """
    return {"role": "user", "content": content}


def _assistant_message(content: str, reasoning: str = "") -> dict[str, str]:
    """An assistant history message carrying prose and no tool call.

    Args:
        content: The answer the model gave, omitted from the message when empty.
        reasoning: The thinking the model emitted, omitted when empty.

    Returns:
        The assistant history message.
    """
    message: dict[str, str] = {"role": "assistant"}
    if reasoning:
        message["reasoning_content"] = reasoning
    if content:
        message["content"] = content
    return message


def _assistant_tool_call(
    name: str,
    arguments: str,
    tc_id: str = "tc1",
    reasoning: str = "",
    content: str = "",
) -> dict[str, str | list]:
    """An assistant history message carrying one tool call.

    Args:
        name: The tool the model asked to run.
        arguments: The tool arguments, already encoded as JSON text.
        tc_id: The id the model gave the tool call.
        reasoning: The thinking that preceded the call, omitted when empty.
        content: The prose that preceded the call, omitted when empty.

    Returns:
        The assistant history message.
    """
    message: dict[str, str | list] = {"role": "assistant"}
    if reasoning:
        message["reasoning_content"] = reasoning
    if content:
        message["content"] = content
    message["tool_calls"] = [
        {"id": tc_id, "type": "function", "function": {"name": name, "arguments": arguments}}
    ]
    return message


def _tool_result(content: str, tool_call_id: str = "") -> dict[str, str]:
    """A tool-result history message answering an earlier tool call.

    Args:
        content: What the tool returned.
        tool_call_id: The tool call being answered, omitted when empty.

    Returns:
        The tool history message.
    """
    message: dict[str, str] = {"role": "tool"}
    if tool_call_id:
        message["tool_call_id"] = tool_call_id
    message["content"] = content
    return message


STREAM_REQUEST = _request([])
NON_STREAM_REQUEST = _request([], stream=False)
NO_STREAM_FIELD_REQUEST = _request([], stream=None)
FIRST_TURN = _request([_user_message()])
TOOL_ARGS = '{"path":"config.yaml","mode":"strict_validation"}'
CHAT_COMPLETIONS = "/v1/chat/completions"
THINKING_ONLY = "thinking_only"

# Repeating blocks sized around the 50 characters a repeat must span before the
# guard rail calls it a loop.
LOOP_BLOCK = "repeating_loop_content_" * 3   # 69 chars
MIN_SIZE_BLOCK = "a" * 50                    # exactly at the minimum
LONG_BLOCK = "repeating_block_content_" * 4  # 96 chars

_ForwardFn = Callable[
    [dict[str, str], bytes, str, web.Request, AbstractMutatingResponse], Awaitable[Optional[bool]]
]


def _written(client: MagicMock) -> bytes:
    """Join every chunk the plugin wrote to the client response."""
    return b"".join(call[0][0] for call in client.write.call_args_list)


def _capture_ui(plugin: OpenAIGuardRail) -> list[tuple[str, str]]:
    """Attach a UI publisher to the plugin and return the list it fills."""
    published: list[tuple[str, str]] = []

    def publish(title: str, html: str) -> None:
        published.append((title, html))

    plugin.init_ui(publish)
    return published


class _Upstream:
    """An upstream that answers each attempt with the next scripted reply.

    The guard rail retries by issuing a fresh request, so a test lists one
    reply per attempt it expects and afterwards asserts how many it took. The
    last reply is repeated if the plugin retries more often than that.
    """

    def __init__(self, *replies: bytes) -> None:
        self._replies = replies
        self.calls = 0
        self.bodies: list[bytes] = []
        self.headers: list[dict[str, str]] = []

    async def forward(
        self,
        headers: dict[str, str],
        body: bytes,
        _path: str,
        web_req: web.Request,
        resp: AbstractMutatingResponse,
    ) -> None:
        """Record the request and stream back the reply scripted for it."""
        self.calls += 1
        self.bodies.append(body)
        self.headers.append(headers)
        await resp.prepare(web_req)
        await resp.write(self._replies[min(self.calls, len(self._replies)) - 1])
        await resp.write_eof()


def _forwarded_body(upstream: _Upstream) -> dict:
    """The request body the upstream received on its most recent attempt."""
    return json.loads(upstream.bodies[-1])


def _forwarded_messages(upstream: _Upstream) -> list[dict]:
    """The message history the upstream received on its most recent attempt."""
    return _forwarded_body(upstream)["messages"]


def _forwarded_assistant_messages(upstream: _Upstream) -> list[dict]:
    """The assistant messages the upstream received on its most recent attempt."""
    return [m for m in _forwarded_messages(upstream) if m.get("role") == "assistant"]


def _forwarded_system_message(upstream: _Upstream) -> str:
    """The system message the upstream received on its most recent attempt."""
    return next((m["content"] for m in _forwarded_messages(upstream) if m.get("role") == "system"), "")


def _assert_retry_names_tool_call(upstream: _Upstream, name: str) -> None:
    """Assert the retry told the model which tool call it took issue with."""
    system_msg = _forwarded_system_message(upstream)
    assert "The tool call was:" in system_msg
    assert name in system_msg


def _loop_reply(block: str = LOOP_BLOCK) -> bytes:
    """A reply whose content repeats often enough for the guard rail to call it a loop.

    Args:
        block: The text every repeat carries.

    Returns:
        The scripted reply.
    """
    return sse_content("1", block) * 3 + sse_done()


def _reasoning_only_reply(finish_reason: str = "stop") -> bytes:
    """A reply that thinks and then stops, leaving the turn with no final output.

    Args:
        finish_reason: The reason the reply finishes on, or "" to end the
            stream without announcing one at all.

    Returns:
        The scripted reply.
    """
    reply = sse_reasoning("1", THINKING_ONLY)
    if finish_reason:
        reply += sse_finish_reason("1", finish_reason)
    return reply + sse_done()


def _final_answer_reply() -> bytes:
    """A reply carrying the final output the previous attempt owed."""
    return (
        sse_content("1", "final_answer")
        + sse_finish_reason("1", "stop")
        + sse_done()
    )


def _recovered_reply(chat_id: str = "1", finish_reason: str = "") -> bytes:
    """A reply that answers cleanly, as a retry does once the guard rail intervened.

    Args:
        chat_id: The id every event of the reply carries.
        finish_reason: The reason the reply finishes on, or "" to end the
            stream without announcing one at all.

    Returns:
        The scripted reply.
    """
    reply = sse_content(chat_id, "recovered")
    if finish_reason:
        reply += sse_finish_reason(chat_id, finish_reason)
    return reply + sse_done()


def _tool_call_reply(
    name: str,
    chat_id: str,
    tc_id: str,
    reasoning: str = "",
    content: str = "",
    arguments: str = TOOL_ARGS,
) -> bytes:
    """A reply that optionally thinks and answers, then calls one tool.

    Args:
        name: The tool the model asks to run.
        chat_id: The id every event of the reply carries.
        tc_id: The id the model gives the tool call.
        reasoning: The thinking that precedes the call, omitted when empty.
        content: The prose that precedes the call, omitted when empty.
        arguments: The tool arguments, already encoded as JSON text.

    Returns:
        The scripted reply.
    """
    reply = b""
    if reasoning:
        reply += sse_reasoning(chat_id, reasoning)
    if content:
        reply += sse_content(chat_id, content)
    return (
        reply
        + sse_tool_call(tc_id, name, json.loads(arguments), chat_id)
        + sse_finish_reason(chat_id, "stop")
        + sse_done()
    )


def _repeat_history_tool_call_reply(name: str, arguments: str) -> bytes:
    """A reply that re-emits the tool call the history already carries.

    Args:
        name: The tool the history already called.
        arguments: The arguments the history already passed it, already encoded
            as JSON text.

    Returns:
        The scripted reply.
    """
    return sse_tool_call("tc2", name, json.loads(arguments)) + sse_done()


_KEEPALIVE_COMMENT = b": keep-alive\n\n"


def _build_tool_call_delta(
    arguments: str,
    name: str = "",
    tool_call_id: str = "",
    index: int = 0,
    chat_id: str = "1",
) -> bytes:
    """Build one SSE event carrying a tool call delta."""
    function: dict[str, str] = {"arguments": arguments}
    if name:
        function["name"] = name
    tool_call: dict[str, int | str | dict[str, str]] = {"index": index, "function": function}
    if tool_call_id:
        tool_call["id"] = tool_call_id
        tool_call["type"] = "function"
    return sse_event({"id": chat_id, "choices": [{"delta": {"tool_calls": [tool_call]}}]})


_SPLIT_TOOL_CALL_OPENING = _build_tool_call_delta('{"tasks":', name="delegate_task", tool_call_id="tc1")
_SPLIT_TOOL_CALL_CLOSING = _build_tool_call_delta('["a"]}')


def _build_chat_chunk_sse_event(
    chat_id: str,
    created: int,
    choices: list[dict],
    model: str = "qwen3-coder",
    usage: Optional[dict] = None,
    should_include_null_usage: bool = False,
) -> bytes:
    """Build one chat completion chunk SSE event with metadata and optional usage."""
    payload: dict = {
        "id": chat_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": choices,
    }
    if usage is not None or should_include_null_usage:
        payload["usage"] = usage
    return sse_event(payload)


def _build_responses_completed_sse_event(
    response_id: str,
    created_at: int,
    text: str,
    usage: dict,
    model: str = "qwen3-coder",
) -> bytes:
    """Build one response completed SSE event carrying text and token usage."""
    return sse_event({
        "type": "response.completed",
        "response": {
            "id": response_id,
            "object": "response",
            "created_at": created_at,
            "model": model,
            "status": "completed",
            "output": [
                {
                    "id": "msg_0",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "usage": usage,
        },
    })


def _loop_upstream() -> _Upstream:
    """An upstream whose first attempt loops and whose retry recovers."""
    return _Upstream(
        _loop_reply(),
        _recovered_reply(),
    )


def _history_echo_upstream(text: str) -> _Upstream:
    """An upstream whose first attempt echoes history text and whose retry recovers.

    Args:
        text: The text from history the model repeats.

    Returns:
        The scripted upstream.
    """
    return _Upstream(
        sse_content("1", text) + sse_done(),
        _recovered_reply(),
    )


def _duplicate_tool_call_upstream(name: str, arguments: dict) -> _Upstream:
    """An upstream whose first attempt repeats one tool call and whose retry recovers."""
    return _Upstream(
        sse_tool_call("tc1", name, arguments)
        + sse_tool_call("tc2", name, arguments)
        + sse_finish_reason("1", "stop")
        + sse_done(),
        _recovered_reply(finish_reason="stop"),
    )


def _repeat_history_upstream(name: str, arguments: str) -> _Upstream:
    """An upstream whose only attempt re-emits the tool call the history already carries.

    Args:
        name: The tool the history already called.
        arguments: The arguments the history already passed it, already encoded
            as JSON text.

    Returns:
        The scripted upstream.
    """
    return _Upstream(
        _repeat_history_tool_call_reply(name, arguments),
    )


def _no_final_output_upstream(finish_reason: str = "stop") -> _Upstream:
    """An upstream whose first attempt only thinks and whose retry answers.

    Args:
        finish_reason: The reason the first attempt finishes on, or "" to end
            that attempt without announcing one at all.

    Returns:
        The scripted upstream.
    """
    return _Upstream(
        _reasoning_only_reply(finish_reason),
        _final_answer_reply(),
    )


def _repeat_tool_call_upstream(name: str, reasoning: str = "", content: str = "") -> _Upstream:
    """An upstream whose second turn calls a tool the first turn already called.

    Args:
        name: The tool the model calls again.
        reasoning: The thinking that precedes the repeat, omitted when empty.
        content: The prose that precedes the repeat, omitted when empty.

    Returns:
        The scripted upstream.
    """
    return _Upstream(
        _tool_call_reply(name, "2", "tc2", reasoning, content),
        _recovered_reply("2"),
    )


async def _drive_tool_call_turn(
    plugin: OpenAIGuardRail,
    name: str,
    reasoning: str = "",
    content: str = "",
) -> None:
    """Drive an opening turn the model answers with optional prose and then one tool call."""
    upstream = _Upstream(
        _tool_call_reply(name, "1", "tc1", reasoning, content),
    )
    await _drive_result(plugin, upstream.forward, _make_client_response(), FIRST_TURN)
    assert upstream.calls == 1


async def _single_panel(plugin: OpenAIGuardRail, upstream: _Upstream) -> str:
    """Drive one interruption off the given upstream and return the panel it published."""
    published = _capture_ui(plugin)
    await _drive_result(plugin, upstream.forward, _make_client_response())
    assert upstream.calls == 2
    assert len(published) == 1
    return published[0][1]


def _panel_count(html: str, label: str) -> int:
    """The number the telemetry panel shows on the tile carrying the given label."""
    label_tag = f">{label}</div>"
    assert label_tag in html, f"panel has no {label!r} tile"
    count_tag = html.split(label_tag, 1)[1]
    return int(count_tag.split(">", 1)[1].split("<", 1)[0])


async def _drive_result(
    plugin: OpenAIGuardRail,
    forward: _ForwardFn,
    client: MagicMock,
    body: bytes = STREAM_REQUEST,
    path: str = CHAT_COMPLETIONS,
) -> bool:
    """Run one request through the guard rail and return the plugin's own verdict."""
    return await plugin.handle_overridden_request(
        1,
        {},
        body,
        path,
        _make_web_request(),
        forward,
        client,
    )


async def _drive(
    plugin: OpenAIGuardRail,
    forward: _ForwardFn,
    client: MagicMock,
    body: bytes = STREAM_REQUEST,
    path: str = CHAT_COMPLETIONS,
) -> bytes:
    """Run one request through the guard rail, returning what reached the client."""
    await _drive_result(plugin, forward, client, body, path)
    return _written(client)


async def _assert_rejected_before_prepare(
    plugin: OpenAIGuardRail,
    status: int,
    reason: str,
    body: bytes = STREAM_REQUEST,
) -> None:
    """Assert a forward that rejects before preparing leaves the client untouched.

    Args:
        plugin: The guard rail under test.
        status: The status the rejecting forward sets.
        reason: The reason phrase the rejecting forward sets.
        body: The request body the client sends.
    """
    client = _make_client_response()

    async def reject(
        _headers: dict[str, str],
        _body: bytes,
        _path: str,
        _web_req: web.Request,
        resp: AbstractMutatingResponse,
    ) -> bool:
        resp.set_status(status, reason)
        return False

    result = await _drive_result(plugin, reject, client, body)
    assert result is False
    client.prepare.assert_not_called()
    client.write.assert_not_called()
    client.write_eof.assert_not_called()


class TestPluginBasics:
    async def test_name_configured(self) -> None:
        plugin = OpenAIGuardRail({"name": "my_guard"})
        assert plugin.name() == "my_guard"

    async def test_name_default(self) -> None:
        plugin = OpenAIGuardRail({})
        assert plugin.name() == "openai_guard_rail"

    async def test_overridden_paths(self) -> None:
        plugin = OpenAIGuardRail({})
        assert plugin.overridden_paths() == [CHAT_COMPLETIONS, "/v1/responses"]


class TestForceStream:
    async def test_non_streaming_request_forces_stream(self) -> None:
        """A client that asked for no streaming is still forwarded as a stream."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client, NON_STREAM_REQUEST)
        forwarded = _forwarded_body(upstream)
        assert forwarded["stream"] is True
        assert forwarded["stream_options"]["include_usage"] is True

    async def test_streaming_request_keeps_stream(self) -> None:
        """A client that asked for streaming keeps it, with usage requested."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client)
        forwarded = _forwarded_body(upstream)
        assert forwarded["stream"] is True
        assert forwarded["stream_options"]["include_usage"] is True

    async def test_content_length_updated(self) -> None:
        """Rewriting the body updates the Content-Length that goes upstream."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client, NON_STREAM_REQUEST)
        assert int(upstream.headers[-1]["Content-Length"]) == len(upstream.bodies[-1])


class TestStreamingPassthrough:
    async def test_content_events_pass_through(self) -> None:
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_content("1", "hello") + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert extract_sse_field(written) == "hello"
        assert client.headers["Content-Type"] == "text/event-stream"

    async def test_reasoning_events_pass_through(self) -> None:
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_reasoning("1", "thinking") + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert extract_sse_field(written, "reasoning") == "thinking"
        assert client.headers["Content-Type"] == "text/event-stream"

    async def test_tool_call_events_pass_through(self) -> None:
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_tool_call("tc1", "se", {"query": "arch"}) + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert extract_sse_tool_call_name(written) == "se"
        assert extract_sse_tool_call_args(written) == {"query": "arch"}
        assert client.headers["Content-Type"] == "text/event-stream"

    async def test_tool_call_with_explicit_null_fields_pass_through(self) -> None:
        """Tool call deltas with a null name and a null id relay through."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_tool_call_null_fields("tc1", "read_file", {"path": "/etc/hostname"})
            + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert extract_sse_tool_call_name(written) == "read_file"
        assert extract_sse_tool_call_args(written) == {"path": "/etc/hostname"}
        assert client.headers["Content-Type"] == "text/event-stream"

    async def test_mixed_event_types_pass_through(self) -> None:
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_reasoning("1", "think")
            + sse_content("1", "hello")
            + sse_tool_call("tc1", "f")
            + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert extract_sse_field(written, "reasoning") == "think"
        assert extract_sse_field(written, "content") == "hello"
        assert extract_sse_tool_call_name(written) == "f"
        assert client.headers["Content-Type"] == "text/event-stream"


class TestUsageEventPassthrough:
    async def test_usage_event_passes_through(self) -> None:
        """Test that usage events (no choices) pass through without being dropped."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_content("1", "hello")
            + sse_usage(10, 20, 30)
            + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert extract_sse_field(written) == "hello"
        assert b'"prompt_tokens": 10' in written


class TestFinishReasonPassthrough:
    async def test_finish_reason_event_with_empty_delta_passes_through(self) -> None:
        """Test that SSE events with finish_reason and empty delta are not dropped."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_content("chatcmpl-1", "hello")
            + sse_finish_reason("chatcmpl-1", "tool_calls")
            + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert extract_sse_field(written) == "hello"
        assert b'"finish_reason": "tool_calls"' in written

    async def test_finish_reason_stop_passes_through(self) -> None:
        """Test that stop finish_reason events pass through."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_content("1", "done")
            + sse_finish_reason("1", "stop")
            + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert extract_sse_field(written) == "done"
        assert b'"finish_reason": "stop"' in written


class TestNonStreamingAssembly:
    async def test_non_streaming_gets_json_notsse_event(self) -> None:
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_content("1", "answer")
            + sse_finish_reason("1", "stop")
            + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client, NON_STREAM_REQUEST)
        result = json.loads(written)
        assert result["choices"][0]["message"]["content"] == "answer"
        assert result["choices"][0]["finish_reason"] == "stop"

    @pytest.mark.parametrize(
        "request_body",
        [
            pytest.param(NON_STREAM_REQUEST, id="stream-false"),
            pytest.param(NO_STREAM_FIELD_REQUEST, id="stream-omitted"),
        ],
    )
    async def test_non_streaming_chat_preserves_model_created_and_usage(
        self, request_body: bytes
    ) -> None:
        """Non-streaming chat requests ask upstream for usage and keep model, created, and nested usage."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()
        created_timestamp = 1700001000
        expected_usage = {
            "prompt_tokens": 128,
            "completion_tokens": 64,
            "total_tokens": 192,
            "prompt_tokens_details": {"cached_tokens": 32},
            "completion_tokens_details": {"reasoning_tokens": 40},
        }
        upstream = _Upstream(
            _build_chat_chunk_sse_event(
                "chatcmpl-42",
                created_timestamp,
                [{"index": 0, "delta": {"reasoning_content": "step 1"}}],
                should_include_null_usage=True,
            )
            + _build_chat_chunk_sse_event(
                "chatcmpl-42",
                created_timestamp,
                [{"index": 0, "delta": {"content": "answer"}, "finish_reason": "stop"}],
                should_include_null_usage=True,
            )
            + _build_chat_chunk_sse_event("chatcmpl-42", created_timestamp, [], usage=expected_usage)
            + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client, request_body)
        forwarded = _forwarded_body(upstream)
        result = json.loads(written)

        assert forwarded["stream"] is True
        assert forwarded["stream_options"]["include_usage"] is True
        assert client.headers["Content-Type"] == "application/json"
        assert result["id"] == "chatcmpl-42"
        assert result["object"] == "chat.completion"
        assert result["created"] == created_timestamp
        assert result["model"] == "qwen3-coder"
        assert result["usage"] == expected_usage
        assert result["choices"][0]["message"]["reasoning_content"] == "step 1"
        assert result["choices"][0]["message"]["content"] == "answer"
        assert result["choices"][0]["finish_reason"] == "stop"

    async def test_non_streaming_chat_omits_usage_when_upstream_omits_it(self) -> None:
        """Non-streaming chat responses omit usage when upstream never sends one."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()
        created_timestamp = 1700001100
        upstream = _Upstream(
            _build_chat_chunk_sse_event(
                "chatcmpl-43",
                created_timestamp,
                [{"index": 0, "delta": {"content": "answer"}, "finish_reason": "stop"}],
                should_include_null_usage=True,
            )
            + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client, NON_STREAM_REQUEST)
        result = json.loads(written)

        assert result["id"] == "chatcmpl-43"
        assert result["created"] == created_timestamp
        assert result["model"] == "qwen3-coder"
        assert result["choices"][0]["message"]["content"] == "answer"
        assert "usage" not in result

    async def test_non_streaming_chat_retry_preserves_model_created_and_usage(self) -> None:
        """A retried non-streaming chat request keeps model, latest created, and final attempt usage."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()
        first_created = 1700001200
        second_created = 1700001205
        expected_usage = {
            "prompt_tokens": 210,
            "completion_tokens": 45,
            "total_tokens": 255,
            "completion_tokens_details": {"reasoning_tokens": 15},
        }
        loop_chunk = _build_chat_chunk_sse_event(
            "chatcmpl-try1", first_created, [{"index": 0, "delta": {"content": LOOP_BLOCK}}]
        )
        attempt_two = (
            _build_chat_chunk_sse_event(
                "chatcmpl-try2",
                second_created,
                [{"index": 0, "delta": {"content": "recovered"}, "finish_reason": "stop"}],
            )
            + _build_chat_chunk_sse_event("chatcmpl-try2", second_created, [], usage=expected_usage)
            + sse_done()
        )
        upstream = _Upstream(loop_chunk * 3, attempt_two)

        written = await _drive(plugin, upstream.forward, client, NON_STREAM_REQUEST)
        result = json.loads(written)

        assert upstream.calls == 2
        assert json.loads(upstream.bodies[0])["stream_options"]["include_usage"] is True
        assert json.loads(upstream.bodies[1])["stream_options"]["include_usage"] is True
        assert result["id"] == "chatcmpl-try1"
        assert result["object"] == "chat.completion"
        assert result["created"] == second_created
        assert result["model"] == "qwen3-coder"
        assert result["usage"] == expected_usage
        assert result["choices"][0]["message"]["content"] == LOOP_BLOCK + "recovered"
        assert result["choices"][0]["finish_reason"] == "stop"

    async def test_non_streaming_responses_preserves_model_created_and_usage(self) -> None:
        """Non-streaming Responses replies keep model, created_at, and nested usage."""
        created_at = 1700002000
        expected_usage = {
            "input_tokens": 90,
            "output_tokens": 35,
            "total_tokens": 125,
            "input_tokens_details": {"cached_tokens": 20},
            "output_tokens_details": {"reasoning_tokens": 12},
        }
        stream = ResponsesStream("resp_single")
        completed_event = _build_responses_completed_sse_event(
            "resp_single", created_at, "hello", expected_usage
        )
        upstream = _Upstream(stream.start() + stream.content("hello") + completed_event)

        written, client = await _drive_wire(
            OpenAIGuardRail({}),
            RESPONSES_WIRE,
            upstream,
            _first_turn(RESPONSES_WIRE, stream=False),
        )
        forwarded = _forwarded_body(upstream)
        result = json.loads(written)

        assert forwarded["stream"] is True
        assert "stream_options" not in forwarded
        assert client.headers["Content-Type"] == "application/json"
        assert result["id"] == "resp_single"
        assert result["object"] == "response"
        assert result["created_at"] == created_at
        assert result["model"] == "qwen3-coder"
        assert result["usage"] == expected_usage

    async def test_non_streaming_responses_retry_preserves_model_created_and_usage(self) -> None:
        """Retried non-streaming Responses replies keep initial id and final model, created_at, and usage."""
        created_at = 1700002100
        expected_usage = {
            "input_tokens": 150,
            "output_tokens": 40,
            "total_tokens": 190,
            "output_tokens_details": {"reasoning_tokens": 10},
        }
        retry_stream = ResponsesStream("resp_2")
        retry_completed = _build_responses_completed_sse_event(
            "resp_2", created_at, "recovered", expected_usage
        )
        upstream = _Upstream(
            RESPONSES_WIRE.reply(
                "1", ("content", LOOP_BLOCK), ("content", LOOP_BLOCK), ("content", LOOP_BLOCK), finish=None
            ),
            retry_stream.start() + retry_stream.content("recovered") + retry_completed,
        )

        written, client = await _drive_wire(
            OpenAIGuardRail({"break_loops": True}),
            RESPONSES_WIRE,
            upstream,
            _first_turn(RESPONSES_WIRE, stream=False),
        )
        result = json.loads(written)

        assert upstream.calls == 2
        assert client.headers["Content-Type"] == "application/json"
        assert result["id"] == "resp_1"
        assert result["object"] == "response"
        assert result["created_at"] == created_at
        assert result["model"] == "qwen3-coder"
        assert result["usage"] == expected_usage
        assert result["output"][-1]["content"][0]["text"] == "recovered"


class TestUpstreamErrorPropagation:
    async def test_upstream_500_propagated(self) -> None:
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        async def mock_forward(
            _headers: dict[str, str],
            _body: bytes,
            _path: str,
            web_req: web.Request,
            resp: AbstractMutatingResponse,
        ) -> None:
            resp.set_status(500, "Internal Server Error")
            await resp.prepare(web_req)
            await resp.write(b'{"error":"fail"}')
            await resp.write_eof()

        result = await _drive_result(plugin, mock_forward, client, NO_STREAM_FIELD_REQUEST)
        assert result is False
        status_arg = client.set_status.call_args[0][0]
        assert status_arg == 500
        written = _written(client)
        assert b'{"error":"fail"}' in written


class TestMissingReasonPhrase:
    """Upstream may omit the reason phrase, which HTTP/1.1 permits."""

    async def test_empty_reason_still_relays_the_response(self) -> None:
        """A 200 carrying no reason phrase reaches the client with the standard one."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        async def blank_reason(
            _headers: dict[str, str],
            _body: bytes,
            _path: str,
            web_req: web.Request,
            resp: AbstractMutatingResponse,
        ) -> None:
            resp.set_status(200, "")
            await resp.prepare(web_req)
            await resp.write(sse_content("1", "hello") + sse_done())
            await resp.write_eof()

        result = await _drive_result(plugin, blank_reason, client, STREAM_REQUEST)
        assert result is True
        assert client.set_status.call_args[0] == (200, "OK")
        assert extract_sse_field(_written(client)) == "hello"

    async def test_unknown_status_gets_no_invented_reason(self) -> None:
        """A status outside the registry keeps an empty reason rather than a made-up one."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        async def unknown_status(
            _headers: dict[str, str],
            _body: bytes,
            _path: str,
            web_req: web.Request,
            resp: AbstractMutatingResponse,
        ) -> None:
            resp.set_status(599, "")
            await resp.prepare(web_req)
            await resp.write(b'{"error":"odd"}')
            await resp.write_eof()

        result = await _drive_result(plugin, unknown_status, client, STREAM_REQUEST)
        assert result is False
        assert client.set_status.call_args[0] == (599, "")
        assert b'{"error":"odd"}' in _written(client)


class TestInvalidSsePassthrough:
    async def test_garbage_data_is_passed_through(self) -> None:
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            b'garbage data here\n\n',
        )

        written = await _drive(plugin, upstream.forward, client, NO_STREAM_FIELD_REQUEST)
        assert b"garbage data here" in written

    async def test_invalid_json_in_sse_is_passed_through(self) -> None:
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            b'data: not valid json\n\n',
        )

        written = await _drive(plugin, upstream.forward, client, NO_STREAM_FIELD_REQUEST)
        assert b"not valid json" in written


class TestPrepareError:
    async def test_response_prepare_exception_does_not_crash(self) -> None:
        """Test that an exception during response.prepare() doesn't cause UnboundLocalError."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()
        client.prepare = AsyncMock(side_effect=RuntimeError("prepare failed"))

        upstream = _Upstream(
            sse_done(),
        )

        result = await _drive_result(plugin, upstream.forward, client)
        assert result is False


class TestChatCompletionsPath:
    async def test_chat_completions(self) -> None:
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_done(),
        )

        result = await _drive_result(plugin, upstream.forward, client, b'{}')
        assert result is True


class TestCompletionsPath:
    async def test_completions(self) -> None:
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_done(),
        )

        result = await _drive_result(plugin, upstream.forward, client, b'{}', path='/v1/completions')
        assert result is True


class TestForwardWithoutPrepare:
    async def test_forward_returns_without_prepare_does_not_hang(self) -> None:
        """Test that forward returning early without calling prepare() doesn't cause a hang."""
        plugin = OpenAIGuardRail({})

        await _assert_rejected_before_prepare(plugin, 502, "Bad Gateway")

    async def test_forward_without_prepare_non_streaming(self) -> None:
        """Test forward without prepare on non-streaming request."""
        plugin = OpenAIGuardRail({})

        await _assert_rejected_before_prepare(plugin, 401, "Unauthorized", NON_STREAM_REQUEST)


class TestForwardCrashHang:
    async def test_forward_crash_without_write_eof_does_not_hang(self) -> None:
        """A forward that crashes midway fails without a hang or a clean end."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        async def mock_forward(
            _headers: dict[str, str],
            _body: bytes,
            _path: str,
            web_req: web.Request,
            resp: AbstractMutatingResponse,
        ) -> None:
            await resp.prepare(web_req)
            await resp.write(sse_content("1", "ok"))
            raise ConnectionError("upstream crashed without write_eof")

        result = await asyncio.wait_for(
            _drive_result(plugin, mock_forward, client),
            timeout=5,
        )
        assert result is False
        assert extract_sse_field(_written(client)) == "ok"
        client.write_eof.assert_not_called()


class TestStreamValidationAndRetry:
    async def test_loop_detection_triggers_retry(self) -> None:
        """Repeating content triggers retry with recovery."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()
        upstream = _loop_upstream()

        written = await _drive(plugin, upstream.forward, client)
        assert upstream.calls == 2
        assert "recovered" in extract_sse_field(written)

    async def test_loop_causing_delta_not_in_output(self) -> None:
        """The delta that caused loop detection is dropped from output."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()

        upstream = _Upstream(
            sse_content("1", "safe")
            + sse_content("1", MIN_SIZE_BLOCK) * 3
            + sse_done(),
            _recovered_reply(),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert upstream.calls == 2
        content = extract_sse_field(written)
        assert "safe" in content
        assert "recovered" in content
        # Loop detection triggered on the repeating 'a' blocks
        assert content.count("a") == 99

    async def test_last_retry_suppresses_loop_detection(self) -> None:
        """Loop detection is disabled on the last retry attempt."""
        plugin = OpenAIGuardRail({"break_loops": True, "max_retry_attempt": 1})
        client = _make_client_response()

        upstream = _Upstream(
            _loop_reply(MIN_SIZE_BLOCK),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert upstream.calls == 2
        assert MIN_SIZE_BLOCK in extract_sse_field(written)

    async def test_retry_message_appended_to_request(self) -> None:
        """Verify the retry message is appended to the request body."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()

        upstream = _Upstream(
            _loop_reply(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 3
        messages = _forwarded_messages(upstream)
        assert any("repetition loop" in (m.get("content") or "").lower() for m in messages)

    async def test_retry_includes_partial_assistant_message(self) -> None:
        """The retry request includes the assistant's partial message up to the loop point."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()

        safe_text = "this_is_safe_content_" * 3

        upstream = _Upstream(
            sse_content("1", safe_text)
            + sse_content("1", LOOP_BLOCK) * 3
            + sse_done(),
            _recovered_reply(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 2
        # The assistant message on retry has safe_text + 1 LOOP_BLOCK (triggering copy excluded)
        assistant_msgs = _forwarded_assistant_messages(upstream)
        assert len(assistant_msgs) >= 1
        last_assistant = assistant_msgs[-1]
        content = last_assistant.get("content", "")
        assert safe_text in content
        assert content.count(LOOP_BLOCK) == 1

    async def test_identical_thinking_and_content_no_loop(self) -> None:
        """Identical text in thinking then content doesn't trigger loop detection."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()

        text = "this_is_the_same_text_in_both_sections_" * 3

        upstream = _Upstream(
            sse_reasoning("1", text)
            + sse_content("1", text)
            + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 1

    async def test_history_repeated_in_response_triggers_retry(self) -> None:
        """Text from history repeated in new response triggers loop detection."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()

        history_text = "history_block_content_" * 3
        upstream = _history_echo_upstream(history_text)

        await _drive_result(plugin, upstream.forward, client, _request([
            _assistant_message(history_text),
        ]))
        assert upstream.calls == 2

    async def test_suffix_of_history_repeated_triggers_retry(self) -> None:
        """A suffix of history repeated in new response triggers loop detection."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()

        prefix = "unique_prefix_history_block_xyz_" * 5
        repeated = "repeated_suffix_content_here_" * 6  # 174 chars, well above min_block_size
        upstream = _history_echo_upstream(repeated)

        await _drive_result(plugin, upstream.forward, client, _request([
            _assistant_message(prefix + repeated),
        ]))
        assert upstream.calls == 2

    async def test_history_thinking_repeated_as_content_no_loop(self) -> None:
        """Text from history thinking repeated as content in new response doesn't trigger loop."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()

        text = "history_thinking_block_" * 3

        upstream = _Upstream(
            sse_content("1", text) + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client, _request([
            _assistant_message("", reasoning=text),
        ]))
        assert upstream.calls == 1

    async def test_history_prefix_loop_excluded_no_retry(self) -> None:
        """Looping prefix in history is excluded; new non-repeating content doesn't trigger retry."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()

        loop_unit = "abc_loop_unit_" * 10  # 140 chars
        safe_suffix = "xyz_safe_unique_suffix_" * 3  # different from loop_unit
        history = loop_unit + loop_unit + safe_suffix

        upstream = _Upstream(
            sse_content("1", "completely_new_content_here") + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client, _request([
            _assistant_message(history),
        ]))
        assert upstream.calls == 1

    async def test_history_safe_suffix_repeated_triggers_retry(self) -> None:
        """New content repeating the safe suffix of history triggers loop detection."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()

        loop_unit = "abc_loop_prefix_" * 10  # looping prefix, excluded by init
        safe_suffix = "xyz_safe_suffix_content_" * 4  # 96 chars, stays in detector
        upstream = _history_echo_upstream(safe_suffix)

        await _drive_result(plugin, upstream.forward, client, _request([
            _assistant_message(loop_unit + loop_unit + safe_suffix),
        ]))
        assert upstream.calls == 2

    async def test_history_loop_suffix_repeated_triggers_retry(self) -> None:
        """History with looping pattern: new response repeating safe suffix triggers retry."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()

        block = "history_loop_block_xyz_" * 4  # 92 chars, above min_block_size
        upstream = _history_echo_upstream(block)

        await _drive_result(plugin, upstream.forward, client, _request([
            _assistant_message(block + block),
        ]))
        assert upstream.calls == 2

    async def test_tool_call_repeated_in_response_triggers_retry(self) -> None:
        """History with tool call repeated in new response triggers loop detection."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()

        tc_name = "write_file_v2"
        tc_args = '{"path":"test.txt","content":"' + "x" * 100 + '"}'  # long enough

        upstream = _Upstream(
            _repeat_history_tool_call_reply(tc_name, tc_args),
            _recovered_reply(),
        )

        await _drive_result(plugin, upstream.forward, client, _request([
            _assistant_tool_call(tc_name, tc_args),
        ]))
        assert upstream.calls == 2

    async def test_multi_section_history_repeated_triggers_retry(self) -> None:
        """History with thinking+content+tool_call repeated in new response triggers retry."""
        plugin = OpenAIGuardRail({"break_loops": True})
        client = _make_client_response()

        thinking = "thinking_section_text_" * 5  # 110 chars
        content = "content_section_text_" * 5    # 105 chars
        tc_name = "my_tool"
        tc_args = '{"arg":"' + "x" * 90 + '"}'  # 100 chars

        upstream = _Upstream(
            sse_reasoning("1", thinking)
            + sse_content("1", content)
            + sse_tool_call("tc2", tc_name, json.loads(tc_args))
            + sse_done(),
            _recovered_reply(),
        )

        await _drive_result(plugin, upstream.forward, client, _request([
            _assistant_tool_call(tc_name, tc_args, reasoning=thinking, content=content),
        ]))
        assert upstream.calls == 2

    async def test_last_retry_loop_content_passes_through(self) -> None:
        """On last retry, loop detection is suppressed and repeating content passes through."""
        plugin = OpenAIGuardRail({"break_loops": True, "max_retry_attempt": 1})
        client = _make_client_response()

        upstream = _Upstream(
            _loop_reply(LONG_BLOCK),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert upstream.calls == 2
        assert LONG_BLOCK in extract_sse_field(written)

    async def test_break_loops_disabled_no_retry(self) -> None:
        """When break_loops is False (default), loop content passes through without retry."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            _loop_reply(LONG_BLOCK),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert upstream.calls == 1
        assert LONG_BLOCK in extract_sse_field(written)

    async def test_force_final_output_no_content_triggers_retry(self) -> None:
        """When force_final_output is True and stop is reached with no content, retry."""
        plugin = OpenAIGuardRail({"force_final_output": True})
        client = _make_client_response()
        upstream = _no_final_output_upstream()

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 2

    async def test_force_final_output_tool_calls_without_tool_calls_triggers_retry(self) -> None:
        """When finish_reason is tool_calls but no tool calls were sent, retry."""
        plugin = OpenAIGuardRail({"force_final_output": True})
        client = _make_client_response()
        upstream = _no_final_output_upstream("tool_calls")

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 2

    async def test_force_final_output_missing_finish_reason_triggers_retry_if_reasoning_only(self) -> None:
        """When stream ends without finish_reason and no content/tool_calls, retry."""
        plugin = OpenAIGuardRail({"force_final_output": True})
        client = _make_client_response()
        upstream = _no_final_output_upstream("")

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 2

    async def test_force_final_output_missing_finish_reason_not_triggers_retry_if_has_tool_call(self) -> None:
        """When the stream ends without finish_reason but a tool call was sent, no retry."""
        plugin = OpenAIGuardRail({"force_final_output": True})
        client = _make_client_response()

        upstream = _Upstream(
            sse_tool_call("tc1", "write_file", {"path": "a.txt"}) + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 1

    async def test_force_final_output_tool_call_with_null_fields_no_retry(self) -> None:
        """A tool call sent with null fields counts as a tool call, so no retry."""
        plugin = OpenAIGuardRail({"force_final_output": True})
        client = _make_client_response()

        upstream = _Upstream(
            sse_tool_call_null_fields("tc1", "write_file", {"path": "a.txt"})
            + sse_finish_reason("1", "tool_calls")
            + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert upstream.calls == 1
        assert extract_sse_tool_call_name(written) == "write_file"
        assert extract_sse_tool_call_args(written) == {"path": "a.txt"}
        assert b'"finish_reason": "tool_calls"' in written

    async def test_force_final_output_missing_finish_reason_not_triggers_retry_if_has_content(self) -> None:
        """When the stream ends without finish_reason but content was sent, no retry."""
        plugin = OpenAIGuardRail({"force_final_output": True})
        client = _make_client_response()

        upstream = _Upstream(
            sse_content("1", "content") + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 1

    async def test_force_final_output_with_content_no_retry(self) -> None:
        """When force_final_output is True but content exists, no retry."""
        plugin = OpenAIGuardRail({"force_final_output": True})
        client = _make_client_response()

        upstream = _Upstream(
            sse_reasoning("1", "thinking")
            + sse_content("1", "valid_output")
            + sse_finish_reason("1", "stop")
            + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 1

    async def test_force_final_output_disabled_no_retry(self) -> None:
        """When force_final_output is False (default), no content at stop doesn't retry."""
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            _reasoning_only_reply(),
        )

        written = await _drive(plugin, upstream.forward, client)
        assert upstream.calls == 1
        assert THINKING_ONLY in extract_sse_field(written, "reasoning")

    async def test_dedup_tool_calls_repeated_triggers_retry(self) -> None:
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        client = _make_client_response()

        tc_name = "write_file"
        upstream = _duplicate_tool_call_upstream(tc_name, {"path": "a.txt"})

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 2
        _assert_retry_names_tool_call(upstream, tc_name)

    async def test_dedup_tool_calls_different_no_retry(self) -> None:
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        client = _make_client_response()

        upstream = _Upstream(
            sse_tool_call("tc1", "write_file", {"path": "a"})
            + sse_tool_call("tc2", "read_file", {"path": "b"})
            + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 1

    async def test_dedup_tool_calls_prev_user_turn_not_deduped(self) -> None:
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        client = _make_client_response()

        tc_name = "write_file"
        tc_args = '{"path":"a.txt"}'
        upstream = _repeat_history_upstream(tc_name, tc_args)

        await _drive_result(plugin, upstream.forward, client, _request([
            _user_message("first turn"),
            _assistant_tool_call(tc_name, tc_args),
            _user_message("second turn"),
        ]))
        assert upstream.calls == 1

    async def test_dedup_tool_calls_disabled_no_retry(self) -> None:
        plugin = OpenAIGuardRail({})
        client = _make_client_response()

        upstream = _Upstream(
            sse_tool_call("tc1", "write_file", {"path": "a"})
            + sse_tool_call("tc2", "write_file", {"path": "a"})
            + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 1

    async def test_validate_tool_calls_invalid_json_triggers_retry(self) -> None:
        """When validate_tool_calls is True and tool call has invalid JSON, retry."""
        plugin = OpenAIGuardRail({"validate_tool_calls": True})
        client = _make_client_response()

        tc_name = "write_file"
        tc_data = {"id": "tc1", "type": "function", "function": {"name": tc_name, "arguments": "invalid json here"}}

        upstream = _Upstream(
            sse_event({"id": "1", "choices": [{"delta": {"tool_calls": [tc_data]}}]}) + sse_done(),
            _recovered_reply(finish_reason="stop"),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 2
        _assert_retry_names_tool_call(upstream, tc_name)
        assert "invalid JSON arguments" in _forwarded_system_message(upstream)

    async def test_validate_tool_calls_valid_json_no_retry(self) -> None:
        """When validate_tool_calls is True but JSON is valid, no retry."""
        plugin = OpenAIGuardRail({"validate_tool_calls": True})
        client = _make_client_response()

        upstream = _Upstream(
            sse_tool_call("tc1", "write_file", {"path": "a.txt"}) + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 1

    @pytest.mark.parametrize(
        ("filler", "flushes_immediately"),
        [
            pytest.param(_KEEPALIVE_COMMENT, True, id="sse-comment"),
            pytest.param(_build_tool_call_delta(""), False, id="empty-tool-args-delta"),
            pytest.param(sse_event({"id": "1", "choices": [{"delta": {}}]}), False, id="empty-delta"),
        ],
    )
    async def test_validate_tool_calls_ignores_keepalive_and_empty_events_mid_tool_call(
        self, filler: bytes, flushes_immediately: bool
    ) -> None:
        """Keepalive comments and empty deltas between argument chunks do not break a tool call."""
        plugin = OpenAIGuardRail({"validate_tool_calls": True})
        client = _make_client_response()
        upstream = _Upstream(
            _SPLIT_TOOL_CALL_OPENING
            + filler
            + _SPLIT_TOOL_CALL_CLOSING
            + sse_finish_reason("1", "tool_calls")
            + sse_done()
        )

        written = await _drive(plugin, upstream.forward, client, STREAM_REQUEST)

        assert upstream.calls == 1
        assert filler in written
        assert extract_sse_tool_call_name(written) == "delegate_task"
        assert extract_sse_tool_call_args(written) == {"tasks": ["a"]}
        opening_pos = written.index(_SPLIT_TOOL_CALL_OPENING)
        filler_pos = written.index(filler)
        closing_pos = written.index(_SPLIT_TOOL_CALL_CLOSING)
        if flushes_immediately:
            assert filler_pos < opening_pos < closing_pos
        else:
            assert opening_pos < filler_pos < closing_pos

    async def test_validate_tool_calls_flushes_keepalive_before_tool_call_completes(self) -> None:
        """A keepalive comment reaches a streaming client before the buffered tool call finishes."""
        plugin = OpenAIGuardRail({"validate_tool_calls": True})
        client = _make_client_response()
        keepalive_written = asyncio.Event()
        mid_stream_bytes = b""

        async def record_write(chunk: bytes) -> None:
            if chunk:
                keepalive_written.set()

        client.write = AsyncMock(side_effect=record_write)

        async def slow_upstream(
            _headers: dict[str, str],
            _body: bytes,
            _path: str,
            web_req: web.Request,
            resp: AbstractMutatingResponse,
        ) -> bool:
            nonlocal mid_stream_bytes
            await resp.prepare(web_req)
            await resp.write(_SPLIT_TOOL_CALL_OPENING + _KEEPALIVE_COMMENT)
            await asyncio.wait_for(keepalive_written.wait(), timeout=1.0)
            mid_stream_bytes = _written(client)
            await resp.write(_SPLIT_TOOL_CALL_CLOSING + sse_finish_reason("1", "tool_calls") + sse_done())
            await resp.write_eof()
            return True

        written = await _drive(plugin, slow_upstream, client, STREAM_REQUEST)

        assert mid_stream_bytes == _KEEPALIVE_COMMENT
        assert extract_sse_tool_call_name(written) == "delegate_task"
        assert extract_sse_tool_call_args(written) == {"tasks": ["a"]}

    async def test_validate_tool_calls_keepalive_mid_tool_call_non_streaming(self) -> None:
        """A keepalive comment mid tool call still assembles a valid non streaming reply."""
        plugin = OpenAIGuardRail({"validate_tool_calls": True})
        client = _make_client_response()
        upstream = _Upstream(
            _SPLIT_TOOL_CALL_OPENING
            + _KEEPALIVE_COMMENT
            + _SPLIT_TOOL_CALL_CLOSING
            + sse_finish_reason("1", "tool_calls")
            + sse_done()
        )

        written = await _drive(plugin, upstream.forward, client, NON_STREAM_REQUEST)

        assert upstream.calls == 1
        data = json.loads(written)
        tool_call = data["choices"][0]["message"]["tool_calls"][0]
        assert tool_call["function"]["name"] == "delegate_task"
        assert json.loads(tool_call["function"]["arguments"]) == {"tasks": ["a"]}

    async def test_validate_tool_calls_keepalive_mid_responses_tool_call(self) -> None:
        """A keepalive comment between Responses tool call deltas does not trigger a retry."""
        plugin = OpenAIGuardRail({"validate_tool_calls": True})
        stream = ResponsesStream("resp_1")
        body = (
            stream.start()
            + stream.tool_call_opening("tc1", "delegate_task")
            + sse_event({"type": "response.function_call_arguments.delta", "item_id": "fc_tc1", "delta": '{"tasks":'})
            + _KEEPALIVE_COMMENT
            + sse_event({"type": "response.function_call_arguments.delta", "item_id": "fc_tc1", "delta": '["a"]}'})
            + sse_event({"type": "response.function_call_arguments.done", "item_id": "fc_tc1", "name": "delegate_task", "arguments": '{"tasks":["a"]}'})
            + stream.completed()
        )
        upstream = _Upstream(body)

        written, _ = await _drive_wire(plugin, RESPONSES_WIRE, upstream, _first_turn(RESPONSES_WIRE))

        assert upstream.calls == 1
        assert _KEEPALIVE_COMMENT in written
        assert written.index(_KEEPALIVE_COMMENT) < written.index(b'"response.function_call_arguments.delta"')
        payloads = parse_sse_payloads(written)
        deltas = [p["delta"] for p in payloads if p.get("type") == "response.function_call_arguments.delta"]
        assert "".join(deltas) == '{"tasks":["a"]}'
        done_events = [p for p in payloads if p.get("type") == "response.function_call_arguments.done"]
        assert len(done_events) == 1
        assert done_events[0]["name"] == "delegate_task"
        assert json.loads(done_events[0]["arguments"]) == {"tasks": ["a"]}
        completed_events = [p for p in payloads if p.get("type") == "response.completed"]
        assert len(completed_events) == 1
        assert completed_events[0]["response"]["id"] == "resp_1"
        assert completed_events[0]["response"]["status"] == "completed"

    async def test_validate_tool_calls_keepalive_still_catches_broken_json(self) -> None:
        """A keepalive comment does not hide truly invalid tool call JSON."""
        plugin = OpenAIGuardRail({"validate_tool_calls": True})
        client = _make_client_response()
        upstream = _Upstream(
            _SPLIT_TOOL_CALL_OPENING
            + _KEEPALIVE_COMMENT
            + _build_tool_call_delta("not-json")
            + sse_finish_reason("1", "tool_calls")
            + sse_done(),
            _recovered_reply(finish_reason="stop"),
        )

        await _drive_result(plugin, upstream.forward, client, STREAM_REQUEST)

        assert upstream.calls == 2
        assert "invalid JSON arguments" in _forwarded_system_message(upstream)

    async def test_force_final_output_retries_when_stream_has_only_keepalive(self) -> None:
        """A stream with only a keepalive comment and no output still triggers a retry."""
        plugin = OpenAIGuardRail({"force_final_output": True})
        client = _make_client_response()
        upstream = _Upstream(
            _KEEPALIVE_COMMENT + sse_done(),
            _recovered_reply(finish_reason="stop"),
        )

        written = await _drive(plugin, upstream.forward, client, STREAM_REQUEST)

        assert upstream.calls == 2
        assert extract_sse_field(written) == "recovered"

    async def test_dedup_tool_call_from_same_turn_history_triggers_retry(self) -> None:
        """Tool call from current turn history repeated in new response triggers retry."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        client = _make_client_response()

        tc_name = "write_file"
        tc_args = '{"path":"a.txt"}'

        upstream = _Upstream(
            sse_reasoning("1", "other_reasoning")
            + sse_tool_call("tc2", tc_name, json.loads(tc_args))
            + sse_finish_reason("1", "stop")
            + sse_done(),
            _recovered_reply(),
        )

        await _drive_result(plugin, upstream.forward, client, _request([
            _user_message("request"),
            _assistant_tool_call(tc_name, tc_args, reasoning="thinking"),
            _tool_result("result"),
        ]))
        assert upstream.calls == 2
        _assert_retry_names_tool_call(upstream, tc_name)

    async def test_history_tool_calls_repeated_in_order_trigger_retry(self) -> None:
        """Repeating the history's tool calls in order is a loop, whatever was thought between them."""
        upstream = _Upstream(
            sse_tool_call("tc3", "web_fetch", {"url": "a"})
            + sse_tool_call("tc4", "web_fetch", {"url": "b"})
            + sse_finish_reason("1", "stop")
            + sse_done(),
            _recovered_reply(),
        )
        history = _request([
            _user_message(),
            _assistant_tool_call("web_fetch", '{"url": "a"}', "tc1", reasoning="Fetch page a first."),
            _tool_result("page a", "tc1"),
            _assistant_tool_call("web_fetch", '{"url": "b"}', "tc2", reasoning="Now fetch page b."),
            _tool_result("page b", "tc2"),
        ])
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        await _drive_result(plugin, upstream.forward, _make_client_response(), history)
        assert upstream.calls == 2, "history calls a, b repeated as a, b were not caught as a loop"

    async def test_dedup_tool_call_repeated_args_no_retry(self) -> None:
        """Tool call with repeated content in arguments should not trigger dedup."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        client = _make_client_response()

        repeated = "this_is_a_repeated_argument_value_" * 3

        upstream = _Upstream(
            sse_tool_call("tc1", "process", {"a": repeated, "b": repeated, "c": repeated, "d": repeated})
            + sse_finish_reason("1", "stop")
            + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 1

    async def test_dedup_tool_call_streaming_format_triggers_retry(self) -> None:
        """Real streaming format: first delta has id+name, subsequent deltas have only arguments.
        Duplicate calls in this format should still trigger retry."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        client = _make_client_response()

        tc_name = "process"
        long_args = {"data": "long_argument_value_for_dedup_check_" * 3}
        upstream = _duplicate_tool_call_upstream(tc_name, long_args)

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 2
        _assert_retry_names_tool_call(upstream, tc_name)

    async def test_dedup_tool_call_repeating_pattern_in_args_no_retry(self) -> None:
        """Tool call argument with repeating pattern should not trigger loop detector."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True, "break_loops": True})
        client = _make_client_response()

        repeated = "long_repeated_pattern_xyz_" * 5

        upstream = _Upstream(
            sse_tool_call("tc1", "process", repeated)
            + sse_finish_reason("1", "stop")
            + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 1

    async def test_dedup_tool_call_before_last_user_turn_no_retry(self) -> None:
        """Tool call matching one before the last user turn should not trigger dedup."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        client = _make_client_response()

        tc_name = "read_file"
        tc_args = '{"path":"data.txt"}'
        upstream = _repeat_history_upstream(tc_name, tc_args)

        await _drive_result(plugin, upstream.forward, client, _request([
            _user_message("first"),
            _assistant_tool_call(tc_name, tc_args),
            _tool_result("result1"),
            _user_message("last user turn"),
        ]))
        assert upstream.calls == 1


class TestCrossRequestToolCallDedup:
    """Test tool call dedup across requests using resumption state LRU cache."""

    async def test_history_has_duplicate_tool_calls_no_retry(self) -> None:
        """History already contains 2 duplicate tool calls. A new normal request
        with a different tool call should NOT trigger dedup retry."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        client = _make_client_response()

        tc_name_dup = "read_file"
        tc_args_dup = '{"path":"data.txt"}'
        tc_name_new = "write_file"

        upstream = _Upstream(
            sse_tool_call("tc_new", tc_name_new, {"path": "output.txt", "content": "hello"})
            + sse_finish_reason("1", "stop")
            + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client, _request([
            _user_message("request"),
            _assistant_tool_call(tc_name_dup, tc_args_dup),
            _tool_result("result1"),
            _assistant_tool_call(tc_name_dup, tc_args_dup, tc_id="tc2"),
            _tool_result("result2"),
            _user_message("now write something"),
        ]))
        assert upstream.calls == 1

    async def test_tool_call_after_user_turn_same_as_history_no_retry(self) -> None:
        """History has a tool call, then a user message, then the same tool call in
        the current response. This should NOT trigger dedup retry because the user
        message resets the dedup window."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        client = _make_client_response()

        tc_name = "read_file"
        tc_args = '{"path":"config.yaml"}'
        upstream = _repeat_history_upstream(tc_name, tc_args)

        await _drive_result(plugin, upstream.forward, client, _request([
            _user_message("first request"),
            _assistant_tool_call(tc_name, tc_args),
            _tool_result("result"),
            _assistant_message("I read the file."),
            _user_message("can you read it again?"),
        ]))
        assert upstream.calls == 1

    async def test_cross_request_duplicate_tool_call_triggers_retry(self) -> None:
        """Request 1: LLM generates tool call.
        Request 2: tool result without assistant tool call in history.
        LLM repeats same tool call → retry triggered via resumption state."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        tc_name = "read_file"

        await _drive_tool_call_turn(plugin, tc_name)

        client = _make_client_response()
        upstream = _repeat_tool_call_upstream(tc_name)

        await _drive_result(plugin, upstream.forward, client, _request([
            _user_message(),
            _tool_result("result", "tc1"),
        ]))
        assert upstream.calls == 2

    async def test_cross_request_duplicate_tool_call_streaming_format_triggers_retry(self) -> None:
        """Request 1: LLM generates tool call in real streaming format (id in first delta, arguments in subsequent).
        Request 2: tool result without assistant tool call in history.
        LLM repeats same tool call in streaming format → retry triggered via resumption state."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        tc_name = "read_file"

        await _drive_tool_call_turn(plugin, tc_name)

        client = _make_client_response()

        # the repeat arrives in real streaming shape: id first, arguments after
        upstream = _Upstream(
            sse_event({"id": "2", "choices": [{"delta": {"tool_calls": [{"id": "tc2", "type": "function", "index": 0, "function": {"name": tc_name}}]}}]})
            + sse_event({"id": "2", "choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": TOOL_ARGS}}]}}]})
            + sse_finish_reason("2", "stop")
            + sse_done(),
            _recovered_reply("2"),
        )

        await _drive_result(plugin, upstream.forward, client, _request([
            _user_message(),
            _tool_result("result", "tc1"),
        ]))
        assert upstream.calls == 2

    async def test_cross_turn_reasoning_before_repeat_triggers_retry(self) -> None:
        """Request 1: LLM generates reasoning + tool call.
        Request 2: history includes assistant message (with reasoning + tool_calls) + tool result.
        LLM generates reasoning then repeats the same tool call → the repeat is deduped and the turn retries."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        tc_name = "read_file"
        reasoning1 = "i need to check the config file"

        await _drive_tool_call_turn(plugin, tc_name, reasoning=reasoning1)

        client = _make_client_response()
        upstream = _repeat_tool_call_upstream(tc_name, "config loaded, let me read it again to confirm")

        await _drive_result(plugin, upstream.forward, client, _request([
            _user_message(),
            _assistant_tool_call(tc_name, TOOL_ARGS, reasoning=reasoning1),
            _tool_result("result", "tc1"),
        ]))
        assert upstream.calls == 2

    async def test_cross_turn_reasoning_content_before_repeat_triggers_retry(self) -> None:
        """Request 1: LLM generates reasoning + content + tool call.
        Request 2: history includes assistant message (with reasoning + content + tool_calls) + tool result.
        LLM generates reasoning + content, then repeats the same tool call → should be deduped."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        tc_name = "read_file"
        reasoning1 = "let me check the config"
        content1 = "I'll read the config file first."

        await _drive_tool_call_turn(plugin, tc_name, reasoning=reasoning1, content=content1)

        client = _make_client_response()

        upstream = _repeat_tool_call_upstream(
            tc_name,
            "config loaded, but let me verify",
            "Reading the file again to confirm...",
        )

        await _drive_result(plugin, upstream.forward, client, _request([
            _user_message(),
            _assistant_tool_call(tc_name, TOOL_ARGS, reasoning=reasoning1, content=content1),
            _tool_result("result", "tc1"),
        ]))
        assert upstream.calls == 2

    async def test_reasoning_resumption_with_cross_turn_dedup_triggers_retry(self) -> None:
        """Request 1: LLM generates reasoning + tool call.
        Request 2: client sends assistant message with tool_calls but WITHOUT reasoning_content,
        plus tool result. LLM generates reasoning + repeats same tool call.
        Verify BOTH: the reasoning from request 1 reappears in the forwarded body,
        AND the repeated tool call is deduped so the turn retries."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        tc_name = "read_file"
        reasoning1 = "i need to check the config file first"

        await _drive_tool_call_turn(plugin, tc_name, reasoning=reasoning1)

        client = _make_client_response()
        upstream = _repeat_tool_call_upstream(tc_name, "let me verify the config again")

        # the client strips reasoning_content from the assistant message it sends back
        await _drive_result(plugin, upstream.forward, client, _request([
            _user_message(),
            _assistant_tool_call(tc_name, TOOL_ARGS),
            _tool_result("result", "tc1"),
        ]))
        assert upstream.calls == 2

        # Verify reasoning was recovered and included in the forwarded body
        assistant_msgs = _forwarded_assistant_messages(upstream)
        assert len(assistant_msgs) >= 1
        assert any(m.get("reasoning_content") == reasoning1 for m in assistant_msgs)

    async def test_rejected_tool_call_not_in_streamed_output(self) -> None:
        """A tool call rejected by dedup should not appear in the streamed output,
        while the accepted tool call from the retry should."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        client = _make_client_response()

        rejected_name = "search"
        accepted_name = "read_file"

        upstream = _Upstream(
            sse_tool_call("tc1", rejected_name, {"query": "test"})
            + sse_tool_call("tc_dup", rejected_name, {"query": "test"})
            + sse_finish_reason("1", "stop")
            + sse_done(),
            sse_tool_call("tc2", accepted_name, {"path": "output.txt"})
            + sse_finish_reason("1", "stop")
            + sse_done(),
        )

        written = await _drive(plugin, upstream.forward, client, FIRST_TURN)
        assert upstream.calls == 2  # 1 rejected by dedup, 1 retry succeeds

        # The duplicate tool call (tc_dup) should NOT appear in streamed output
        assert b'tc_dup' not in written
        # First accepted tool call (tc1) was already streamed before dedup kicked in
        assert b'tc1' in written
        # Accepted tool call from retry SHOULD appear in streamed output
        assert b'tc2' in written
        assert "read_file" in extract_sse_tool_call_name(written)
        assert '{"path": "output.txt"}' in extract_sse_field(written, "arguments")


class TestMultiTurnReasoningPreservation:
    """Test reasoning_content recovery across multi-turn tool call scenarios
    when the client strips reasoning tokens from assistant messages."""

    async def test_reasoning_preserved_across_three_turns(self) -> None:
        """Turn 1: LLM reasons then generates tool call.
        Turn 2: tool response arrives (reasoning stripped from turn 1). LLM reasons again, generates next tool call.
        Turn 3: tool response arrives (reasoning stripped from both assistant msgs). LLM generates final output.
        Verify reasoning is recovered and forwarded to upstream in turn 2 and turn 3."""
        plugin = OpenAIGuardRail({})

        reasoning1 = "let me check the config file first"
        content1 = "I'll read the config"
        tc1_name = "read_file"

        reasoning2 = "config loaded, now I need to write the output"
        content2 = "Processing complete, writing result"
        tc2_name = "write_file"
        tc2_args = '{"path":"output.txt","data":"result"}'

        reasoning3 = "both operations completed successfully"
        content3 = "Done! Files processed."

        # Turn 1: LLM generates reasoning + tool call
        await _drive_tool_call_turn(plugin, tc1_name, reasoning=reasoning1, content=content1)

        # Turn 2: tool response arrives; reasoning from turn 1 is STRIPPED by client
        turn2_client = _make_client_response()

        turn2 = _Upstream(
            _tool_call_reply(tc2_name, "2", "tc2", reasoning2, content2, tc2_args),
        )

        await _drive_result(plugin, turn2.forward, turn2_client, _request([
            _user_message(),
            _assistant_tool_call(tc1_name, TOOL_ARGS, content=content1),
            _tool_result("file content", "tc1"),
        ]))

        # Verify reasoning from turn 1 was recovered in forwarded body
        assert turn2.calls == 1
        assistant_msgs = _forwarded_assistant_messages(turn2)
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["reasoning_content"] == reasoning1
        assert assistant_msgs[0]["content"] == content1

        # Turn 3: second tool response arrives; reasoning from BOTH assistant msgs is STRIPPED
        turn3_client = _make_client_response()

        turn3 = _Upstream(
            sse_reasoning("3", reasoning3)
            + sse_content("3", content3)
            + sse_finish_reason("3", "stop")
            + sse_done(),
        )

        await _drive_result(plugin, turn3.forward, turn3_client, _request([
            _user_message(),
            _assistant_tool_call(tc1_name, TOOL_ARGS, content=content1),
            _tool_result("file content", "tc1"),
            _assistant_tool_call(tc2_name, tc2_args, tc_id="tc2", content=content2),
            _tool_result("written", "tc2"),
        ]))

        # Verify reasoning from BOTH assistant turns was recovered
        assert turn3.calls == 1
        assistant_msgs = _forwarded_assistant_messages(turn3)
        assert len(assistant_msgs) == 2
        assert assistant_msgs[0]["reasoning_content"] == reasoning1
        assert assistant_msgs[0]["content"] == content1
        assert assistant_msgs[1]["reasoning_content"] == reasoning2
        assert assistant_msgs[1]["content"] == content2


class TestTelemetry:
    async def test_generic_loop_increases_count(self) -> None:
        """Trigger a generic loop interruption and verify UI count."""
        plugin = OpenAIGuardRail({"break_loops": True})
        upstream = _loop_upstream()

        html = await _single_panel(plugin, upstream)
        assert _panel_count(html, "Generic Loop") == 1
        assert _panel_count(html, "Total") == 1

    async def test_duplicate_tool_call_increases_count(self) -> None:
        """Trigger a duplicate tool call interruption and verify UI count."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        upstream = _duplicate_tool_call_upstream("write_file", {"path": "a.txt"})

        html = await _single_panel(plugin, upstream)
        assert _panel_count(html, "Duplicate Tool Call") == 1

    async def test_no_final_output_increases_count(self) -> None:
        """Trigger a no-final-output interruption and verify UI count."""
        plugin = OpenAIGuardRail({"force_final_output": True})
        upstream = _no_final_output_upstream()

        html = await _single_panel(plugin, upstream)
        assert _panel_count(html, "No Final Output") == 1

    async def test_multiple_interruptions_accumulate(self) -> None:
        """Multiple interruptions from different types accumulate in total count."""
        plugin = OpenAIGuardRail({"break_loops": True, "force_final_output": True, "max_retry_attempt": 2})
        client = _make_client_response()
        published = _capture_ui(plugin)

        upstream = _Upstream(
            _loop_reply(),
            _reasoning_only_reply(),
            _final_answer_reply(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 3
        assert len(published) >= 2
        final_html = published[-1][1]
        assert _panel_count(final_html, "Total") == 2

    async def test_timestamps_show_after_interruption(self) -> None:
        """Timestamps show relative time after an interruption occurs."""
        plugin = OpenAIGuardRail({"break_loops": True})
        upstream = _loop_upstream()

        html = await _single_panel(plugin, upstream)
        assert "Last: just now" in html


class TestTelemetryIntegration:
    async def test_no_interruptions_keeps_zero_counts(self) -> None:
        plugin = OpenAIGuardRail({"break_loops": True, "force_final_output": True})
        client = _make_client_response()
        published = _capture_ui(plugin)

        upstream = _Upstream(
            sse_content("1", "ok") + sse_done(),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 1
        assert len(published) == 0


class TestOngoingRequestLifecycle:
    async def test_on_request_adds_to_ongoing(self) -> None:
        """Verify on_request adds the request to the ongoing tracking set."""
        plugin = OpenAIGuardRail({})
        await plugin.on_request(1, {}, STREAM_REQUEST, CHAT_COMPLETIONS)
        assert plugin.is_request_ongoing(1) is True

    async def test_on_response_chunk_final_removes_from_ongoing(self) -> None:
        """Verify on_response_chunk with is_final=True removes the request from ongoing."""
        plugin = OpenAIGuardRail({})
        await plugin.on_request(1, {}, STREAM_REQUEST, CHAT_COMPLETIONS)
        await plugin.on_response_chunk(1, {}, b"", CHAT_COMPLETIONS, 200, is_final=True)
        assert plugin.is_request_ongoing(1) is False

    async def test_on_cancelled_removes_from_ongoing(self) -> None:
        """Verify on_cancelled removes the request from ongoing."""
        plugin = OpenAIGuardRail({})
        await plugin.on_request(1, {}, STREAM_REQUEST, CHAT_COMPLETIONS)
        plugin.on_cancelled(1)
        assert plugin.is_request_ongoing(1) is False


class TestDedupToolCallExclusions:
    """Test tool_call_dedup_exclusions keeping matching duplicates out of dedup retry."""

    async def test_excluded_by_name_no_retry(self) -> None:
        """A duplicate tool call whose name matches an exclusion is not retried."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [{"tool_name_regex": "(?i)read"}],
            }
        )
        client = _make_client_response()

        upstream = _duplicate_tool_call_upstream("read_file", {"path": "a.txt"})

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 1

    async def test_excluded_by_args_no_retry(self) -> None:
        """A duplicate tool call whose arguments match an exclusion is not retried."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [{"tool_args_regex": "(?i)skills?\\.md"}],
            }
        )
        client = _make_client_response()

        upstream = _duplicate_tool_call_upstream("process", {"path": "skills.md"})

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 1

    async def test_non_matching_exclusion_still_retries(self) -> None:
        """An exclusion that does not match the duplicate still triggers retry."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [{"tool_name_regex": "(?i)read"}],
            }
        )
        client = _make_client_response()

        upstream = _duplicate_tool_call_upstream("write_file", {"path": "a.txt"})

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 2
        _assert_retry_names_tool_call(upstream, "write_file")

    async def test_entry_requires_both_patterns(self) -> None:
        """An entry carrying both patterns only excludes when both match."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "(?i)read", "tool_args_regex": "(?i)skills?\\.md"}
                ],
            }
        )
        client = _make_client_response()

        upstream = _duplicate_tool_call_upstream("read_file", {"path": "other.txt"})

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 2
        _assert_retry_names_tool_call(upstream, "read_file")

    async def test_mixed_excluded_and_non_excluded(self) -> None:
        """Exclusion is per tool call: the non-excluded duplicate still triggers retry."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [{"tool_name_regex": "(?i)read"}],
            }
        )
        client = _make_client_response()

        upstream = _Upstream(
            sse_tool_call("tc1", "read_file", {"path": "a.txt"})
            + sse_tool_call("tc2", "read_file", {"path": "a.txt"})
            + sse_tool_call("tc3", "write_file", {"path": "b.txt"})
            + sse_tool_call("tc4", "write_file", {"path": "b.txt"})
            + sse_finish_reason("1", "stop")
            + sse_done(),
            _recovered_reply(finish_reason="stop"),
        )

        await _drive_result(plugin, upstream.forward, client)
        assert upstream.calls == 2
        _assert_retry_names_tool_call(upstream, "write_file")


@dataclass(frozen=True, slots=True)
class _HistoricalToolCall:
    """One past assistant tool call in a test conversation."""

    name: str
    arguments: str
    tool_call_id: str


def _build_tool_call_history(
    calls: list[_HistoricalToolCall],
) -> list[dict]:
    """Build a single-user-turn history of assistant tool calls and tool results."""
    messages: list[dict] = [_user_message()]
    for index, call in enumerate(calls):
        messages.append(
            _assistant_tool_call(call.name, call.arguments, tc_id=call.tool_call_id)
        )
        messages.append(_tool_result(f"result_{index}", call.tool_call_id))
    return messages


def _build_repeated_tool_call_reply(
    name: str, args: dict, count: int, id_prefix: str = "tc"
) -> bytes:
    """Build one streaming reply containing count consecutive copies of a tool call."""
    chunks = b"".join(
        sse_tool_call(f"{id_prefix}{index}", name, args) for index in range(count)
    )
    return chunks + sse_finish_reason("1", "tool_calls") + sse_done()


class TestMaxDupExclusionCount:
    """Bounded consecutive duplicate counts for tool_call_dedup_exclusions."""

    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param({"tool_name_regex": "^task$"}, id="omitted"),
            pytest.param({"tool_name_regex": "^task$", "max_dup_exclusion_count": None}, id="null"),
            pytest.param({"tool_name_regex": "^task$", "max_dup_exclusion_count": 1}, id="one"),
            pytest.param({"tool_name_regex": "^task$", "max_dup_exclusion_count": 2}, id="two"),
            pytest.param({"tool_name_regex": "^task$", "max_dup_exclusion_count": 5}, id="five"),
        ],
    )
    def test_valid_max_dup_exclusion_count_configs(self, entry: dict) -> None:
        """Valid max_dup_exclusion_count entries pass plugin startup validation."""
        plugin = OpenAIGuardRail(
            {"dedup_tool_calls": True, "tool_call_dedup_exclusions": [entry]}
        )
        assert plugin.name() == "openai_guard_rail"

    @pytest.mark.parametrize(
        "entry, expected_pattern",
        [
            pytest.param(
                {"tool_name_regex": "^task$", "max_dup_exclusion_count": 0},
                r"OpenAIGuardRail: tool_call_dedup_exclusions\[0\] max_dup_exclusion_count",
                id="zero",
            ),
            pytest.param(
                {"tool_name_regex": "^task$", "max_dup_exclusion_count": -1},
                r"OpenAIGuardRail: tool_call_dedup_exclusions\[0\] max_dup_exclusion_count",
                id="negative",
            ),
            pytest.param(
                {"tool_name_regex": "^task$", "max_dup_exclusion_count": True},
                r"OpenAIGuardRail: tool_call_dedup_exclusions\[0\] max_dup_exclusion_count",
                id="bool-true",
            ),
            pytest.param(
                {"tool_name_regex": "^task$", "max_dup_exclusion_count": False},
                r"OpenAIGuardRail: tool_call_dedup_exclusions\[0\] max_dup_exclusion_count",
                id="bool-false",
            ),
            pytest.param(
                {"tool_name_regex": "^task$", "max_dup_exclusion_count": 1.5},
                r"OpenAIGuardRail: tool_call_dedup_exclusions\[0\] max_dup_exclusion_count",
                id="float",
            ),
            pytest.param(
                {"tool_name_regex": "^task$", "max_dup_exclusion_count": "2"},
                r"OpenAIGuardRail: tool_call_dedup_exclusions\[0\] max_dup_exclusion_count",
                id="string",
            ),
            pytest.param(
                {"tool_name_regex": "^task$", "max_dup_exclusion_count": [2]},
                r"OpenAIGuardRail: tool_call_dedup_exclusions\[0\] max_dup_exclusion_count",
                id="list",
            ),
            pytest.param(
                {"tool_name_regex": "^task$", "max_dup_exclusion_count": {"n": 2}},
                r"OpenAIGuardRail: tool_call_dedup_exclusions\[0\] max_dup_exclusion_count",
                id="dict",
            ),
            pytest.param(
                {"tool_name_regex": "^task$", "unknown_key": 3},
                r"OpenAIGuardRail: tool_call_dedup_exclusions\[0\].*unrecognized key.*unknown_key",
                id="unknown-key",
            ),
            pytest.param(
                {"max_dup_exclusion_count": 3},
                r"OpenAIGuardRail: tool_call_dedup_exclusions\[0\].*tool_name_regex or tool_args_regex",
                id="count-without-regex",
            ),
        ],
    )
    def test_invalid_max_dup_exclusion_count_raises_config_error(
        self, entry: dict, expected_pattern: str
    ) -> None:
        """Invalid max_dup_exclusion_count entries fail fast with ConfigError at startup."""
        with pytest.raises(ConfigError, match=expected_pattern):
            OpenAIGuardRail({"tool_call_dedup_exclusions": [entry]})

    @pytest.mark.parametrize("limit", [1, 2, 3])
    async def test_single_response_allows_up_to_limit_and_retries_next(
        self, limit: int
    ) -> None:
        """A single response allows N consecutive repeats and retries on call N + 1."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": limit}
                ],
            }
        )
        args = {"action": "status", "id": "1"}

        at_limit_upstream = _Upstream(_build_repeated_tool_call_reply("task", args, limit))
        await _drive_result(plugin, at_limit_upstream.forward, _make_client_response())
        assert at_limit_upstream.calls == 1

        over_limit_upstream = _Upstream(
            _build_repeated_tool_call_reply("task", args, limit + 1),
            _recovered_reply(finish_reason="stop"),
        )
        await _drive_result(plugin, over_limit_upstream.forward, _make_client_response())
        assert over_limit_upstream.calls == 2
        _assert_retry_names_tool_call(over_limit_upstream, "task")

    @pytest.mark.parametrize("limit", [1, 2, 3])
    async def test_cross_request_allows_up_to_limit_and_retries_next(
        self, limit: int
    ) -> None:
        """Consecutive repeats across HTTP requests in one turn follow the N limit."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": limit}
                ],
            }
        )
        args_dict = {"action": "status", "id": "1"}
        args_json = json.dumps(args_dict)

        at_limit_history = _build_tool_call_history(
            [
                _HistoricalToolCall("task", args_json, f"h{index}")
                for index in range(limit - 1)
            ]
        )
        at_limit_upstream = _Upstream(
            _build_repeated_tool_call_reply("task", args_dict, 1, "live")
        )
        await _drive_result(
            plugin,
            at_limit_upstream.forward,
            _make_client_response(),
            _request(at_limit_history),
        )
        assert at_limit_upstream.calls == 1

        over_limit_history = _build_tool_call_history(
            [
                _HistoricalToolCall("task", args_json, f"h{index}")
                for index in range(limit)
            ]
        )
        over_limit_upstream = _Upstream(
            _build_repeated_tool_call_reply("task", args_dict, 1, "live"),
            _recovered_reply(finish_reason="stop"),
        )
        await _drive_result(
            plugin,
            over_limit_upstream.forward,
            _make_client_response(),
            _request(over_limit_history),
        )
        assert over_limit_upstream.calls == 2
        _assert_retry_names_tool_call(over_limit_upstream, "task")

    async def test_unlimited_exclusion_passes_after_many_repeats(self) -> None:
        """Omitting max_dup_exclusion_count allows repeats beyond any fixed cap."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": None}
                ],
            }
        )
        args_dict = {"action": "status", "id": "1"}
        history = _build_tool_call_history(
            [
                _HistoricalToolCall("task", json.dumps(args_dict), f"h{index}")
                for index in range(5)
            ]
        )
        upstream = _Upstream(_build_repeated_tool_call_reply("task", args_dict, 2, "live"))
        await _drive_result(plugin, upstream.forward, _make_client_response(), _request(history))
        assert upstream.calls == 1

    async def test_mixed_history_and_multi_call_response(self) -> None:
        """History calls combine with multiple calls in the active response."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": 3}
                ],
            }
        )
        args_dict = {"action": "status"}
        history = _build_tool_call_history(
            [
                _HistoricalToolCall("task", json.dumps(args_dict), "h0"),
                _HistoricalToolCall("task", json.dumps(args_dict), "h1"),
            ]
        )

        pass_upstream = _Upstream(
            _build_repeated_tool_call_reply("task", args_dict, 1, "live")
        )
        await _drive_result(
            plugin, pass_upstream.forward, _make_client_response(), _request(history)
        )
        assert pass_upstream.calls == 1

        retry_upstream = _Upstream(
            _build_repeated_tool_call_reply("task", args_dict, 2, "live"),
            _recovered_reply(finish_reason="stop"),
        )
        await _drive_result(
            plugin, retry_upstream.forward, _make_client_response(), _request(history)
        )
        assert retry_upstream.calls == 2
        _assert_retry_names_tool_call(retry_upstream, "task")

    async def test_idless_and_empty_historical_tool_calls(self) -> None:
        """ID-less history calls count independently and empty history calls are skipped."""
        plugin = OpenAIGuardRail(
            {
                "break_loops": True,
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": 2}
                ],
            }
        )
        args_dict = {"action": "status"}
        args_json = json.dumps(args_dict)
        history = [
            _user_message(),
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "", "type": "function", "function": {"name": "task", "arguments": args_json}},
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    {"id": "", "type": "function", "function": {"name": "task", "arguments": args_json}},
                ],
            },
            _tool_result("ok", ""),
        ]
        upstream = _Upstream(
            _build_repeated_tool_call_reply("task", args_dict, 1, "live"),
            _recovered_reply(finish_reason="stop"),
        )
        await _drive_result(
            plugin, upstream.forward, _make_client_response(), _request(history)
        )
        assert upstream.calls == 2
        _assert_retry_names_tool_call(upstream, "task")

    async def test_chunked_compact_json_matches_standardized_history_and_args_regex(
        self,
    ) -> None:
        """Multi-chunk compact JSON arguments standardize once on completion."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {
                        "tool_name_regex": "^task$",
                        "tool_args_regex": '"action": "status"',
                        "max_dup_exclusion_count": 2,
                    }
                ],
            }
        )
        compact_chunks = (
            _chunk({"tool_calls": [{"index": 0, "id": "live1", "type": "function", "function": {"name": "task", "arguments": '{"action":'}}]})
            + _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"status","id":"1"}'}}]})
            + sse_finish_reason("1", "tool_calls")
            + sse_done()
        )
        history_one = _build_tool_call_history(
            [_HistoricalToolCall("task", '{"action": "status", "id": "1"}', "h0")]
        )
        pass_upstream = _Upstream(compact_chunks)
        await _drive_result(
            plugin, pass_upstream.forward, _make_client_response(), _request(history_one)
        )
        assert pass_upstream.calls == 1

        history_two = _build_tool_call_history(
            [
                _HistoricalToolCall("task", '{"action":"status","id":"1"}', "h0"),
                _HistoricalToolCall("task", '{"action": "status", "id": "1"}', "h1"),
            ]
        )
        retry_upstream = _Upstream(compact_chunks, _recovered_reply(finish_reason="stop"))
        await _drive_result(
            plugin, retry_upstream.forward, _make_client_response(), _request(history_two)
        )
        assert retry_upstream.calls == 2
        _assert_retry_names_tool_call(retry_upstream, "task")

    async def test_large_payload_tool_call_bounded_by_limit(self) -> None:
        """Large tool call payloads are hashed and bounded accurately."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^write_blob$", "max_dup_exclusion_count": 2}
                ],
            }
        )
        large_args = {"data": "x" * 12000}
        history = _build_tool_call_history(
            [
                _HistoricalToolCall("write_blob", json.dumps(large_args), "h0"),
                _HistoricalToolCall("write_blob", json.dumps(large_args), "h1"),
            ]
        )
        upstream = _Upstream(
            _build_repeated_tool_call_reply("write_blob", large_args, 1, "live"),
            _recovered_reply(finish_reason="stop"),
        )
        await _drive_result(
            plugin, upstream.forward, _make_client_response(), _request(history)
        )
        assert upstream.calls == 2

    async def test_multi_call_cycle_same_limit(self) -> None:
        """A repeating two-call cycle passes through count N and retries on N + 1."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^(poll_a|poll_b)$", "max_dup_exclusion_count": 2}
                ],
            }
        )
        args_a = {"k": "a"}
        args_b = {"k": "b"}
        pass_reply = (
            sse_tool_call("c1", "poll_a", args_a)
            + sse_tool_call("c2", "poll_b", args_b)
            + sse_tool_call("c3", "poll_a", args_a)
            + sse_tool_call("c4", "poll_b", args_b)
            + sse_tool_call("c5", "poll_a", args_a)
            + sse_finish_reason("1", "tool_calls")
            + sse_done()
        )
        pass_upstream = _Upstream(pass_reply)
        await _drive_result(plugin, pass_upstream.forward, _make_client_response())
        assert pass_upstream.calls == 1

        retry_reply = (
            sse_tool_call("c1", "poll_a", args_a)
            + sse_tool_call("c2", "poll_b", args_b)
            + sse_tool_call("c3", "poll_a", args_a)
            + sse_tool_call("c4", "poll_b", args_b)
            + sse_tool_call("c5", "poll_a", args_a)
            + sse_tool_call("c6", "poll_b", args_b)
            + sse_finish_reason("1", "tool_calls")
            + sse_done()
        )
        retry_upstream = _Upstream(retry_reply, _recovered_reply(finish_reason="stop"))
        await _drive_result(plugin, retry_upstream.forward, _make_client_response())
        assert retry_upstream.calls == 2
        _assert_retry_names_tool_call(retry_upstream, "poll_b")

    async def test_multi_call_cycle_mixed_limits(self) -> None:
        """In a mixed cycle, the call completing a repeat checks its own effective limit."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^poll_a$", "max_dup_exclusion_count": 2}
                ],
            }
        )
        args_a = {"k": "a"}
        args_b = {"k": "b"}

        ab_upstream = _Upstream(
            sse_tool_call("c1", "poll_a", args_a)
            + sse_tool_call("c2", "other_b", args_b)
            + sse_tool_call("c3", "poll_a", args_a)
            + sse_tool_call("c4", "other_b", args_b)
            + sse_finish_reason("1", "tool_calls")
            + sse_done(),
            _recovered_reply(finish_reason="stop"),
        )
        await _drive_result(plugin, ab_upstream.forward, _make_client_response())
        assert ab_upstream.calls == 2
        _assert_retry_names_tool_call(ab_upstream, "other_b")

        ba_pass_upstream = _Upstream(
            sse_tool_call("c1", "other_b", args_b)
            + sse_tool_call("c2", "poll_a", args_a)
            + sse_tool_call("c3", "other_b", args_b)
            + sse_tool_call("c4", "poll_a", args_a)
            + sse_finish_reason("1", "tool_calls")
            + sse_done()
        )
        await _drive_result(plugin, ba_pass_upstream.forward, _make_client_response())
        assert ba_pass_upstream.calls == 1

        ba_retry_upstream = _Upstream(
            sse_tool_call("c1", "other_b", args_b)
            + sse_tool_call("c2", "poll_a", args_a)
            + sse_tool_call("c3", "other_b", args_b)
            + sse_tool_call("c4", "poll_a", args_a)
            + sse_tool_call("c5", "other_b", args_b)
            + sse_finish_reason("1", "tool_calls")
            + sse_done(),
            _recovered_reply(finish_reason="stop"),
        )
        await _drive_result(plugin, ba_retry_upstream.forward, _make_client_response())
        assert ba_retry_upstream.calls == 2
        _assert_retry_names_tool_call(ba_retry_upstream, "other_b")

    @pytest.mark.parametrize(
        "exclusions",
        [
            pytest.param(
                [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": 2},
                    {"tool_name_regex": "^task$", "tool_args_regex": "status", "max_dup_exclusion_count": 4},
                ],
                id="smaller-first",
            ),
            pytest.param(
                [
                    {"tool_name_regex": "^task$", "tool_args_regex": "status", "max_dup_exclusion_count": 4},
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": 2},
                ],
                id="larger-first",
            ),
        ],
    )
    async def test_multi_match_bounded_uses_largest_limit_independent_of_order(
        self, exclusions: list[dict]
    ) -> None:
        """When multiple bounded rules match, the largest count wins regardless of order."""
        plugin = OpenAIGuardRail(
            {"dedup_tool_calls": True, "tool_call_dedup_exclusions": exclusions}
        )
        args = {"action": "status"}
        pass_upstream = _Upstream(_build_repeated_tool_call_reply("task", args, 4))
        await _drive_result(plugin, pass_upstream.forward, _make_client_response())
        assert pass_upstream.calls == 1

        retry_upstream = _Upstream(
            _build_repeated_tool_call_reply("task", args, 5),
            _recovered_reply(finish_reason="stop"),
        )
        await _drive_result(plugin, retry_upstream.forward, _make_client_response())
        assert retry_upstream.calls == 2

    @pytest.mark.parametrize(
        "exclusions",
        [
            pytest.param(
                [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": 2},
                    {"tool_name_regex": "^task$", "tool_args_regex": "status"},
                ],
                id="bounded-first",
            ),
            pytest.param(
                [
                    {"tool_name_regex": "^task$", "tool_args_regex": "status"},
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": 2},
                ],
                id="unlimited-first",
            ),
        ],
    )
    async def test_multi_match_unlimited_wins_independent_of_order(
        self, exclusions: list[dict]
    ) -> None:
        """When an unlimited rule and a bounded rule both match, unlimited wins."""
        plugin = OpenAIGuardRail(
            {"dedup_tool_calls": True, "tool_call_dedup_exclusions": exclusions}
        )
        upstream = _Upstream(
            _build_repeated_tool_call_reply("task", {"action": "status"}, 5)
        )
        await _drive_result(plugin, upstream.forward, _make_client_response())
        assert upstream.calls == 1

    async def test_retry_exhaustion_telemetry_and_immediate_retrigger_on_next_request(
        self,
    ) -> None:
        """Exhausted retries pass through, increment telemetry, and re-trigger on next turn."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "max_retry_attempt": 1,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": 2}
                ],
            }
        )
        published_ui: list[tuple[str, str]] = []
        plugin.init_ui(lambda title, html: published_ui.append((title, html)))
        args_dict = {"action": "status"}
        args_json = json.dumps(args_dict)

        history_two = _build_tool_call_history(
            [
                _HistoricalToolCall("task", args_json, "h0"),
                _HistoricalToolCall("task", args_json, "h1"),
            ]
        )
        exhaust_upstream = _Upstream(
            _build_repeated_tool_call_reply("task", args_dict, 1, "attempt0"),
            _build_repeated_tool_call_reply("task", args_dict, 1, "attempt1"),
        )
        client = _make_client_response()
        await _drive_result(
            plugin, exhaust_upstream.forward, client, _request(history_two)
        )
        assert exhaust_upstream.calls == 2
        assert extract_sse_tool_call_name(_written(client)) == "task"
        assert published_ui
        assert "Duplicate Tool Call" in published_ui[-1][1]
        assert ">1<" in published_ui[-1][1]

        history_three = _build_tool_call_history(
            [
                _HistoricalToolCall("task", args_json, "h0"),
                _HistoricalToolCall("task", args_json, "h1"),
                _HistoricalToolCall("task", args_json, "h2"),
            ]
        )
        next_upstream = _Upstream(
            _build_repeated_tool_call_reply("task", args_dict, 1, "next0"),
            _recovered_reply(finish_reason="stop"),
        )
        await _drive_result(
            plugin, next_upstream.forward, _make_client_response(), _request(history_three)
        )
        assert next_upstream.calls == 2
        _assert_retry_names_tool_call(next_upstream, "task")

    @pytest.mark.parametrize(
        "breaker_name",
        [
            pytest.param("write_file", id="non-excluded-call"),
            pytest.param("read_file", id="unlimited-excluded-call"),
        ],
    )
    async def test_streak_resets_after_different_tool_call(
        self, breaker_name: str
    ) -> None:
        """Emitting any different tool call resets the bounded streak to full allowance."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": 2},
                    {"tool_name_regex": "^read_file$"},
                ],
            }
        )
        task_args = {"action": "status"}
        task_json = json.dumps(task_args)
        history_after_break = _build_tool_call_history(
            [
                _HistoricalToolCall("task", task_json, "h0"),
                _HistoricalToolCall("task", task_json, "h1"),
                _HistoricalToolCall(breaker_name, '{"path": "a.txt"}', "h2"),
            ]
        )
        pass_upstream = _Upstream(
            _build_repeated_tool_call_reply("task", task_args, 2, "live")
        )
        await _drive_result(
            plugin,
            pass_upstream.forward,
            _make_client_response(),
            _request(history_after_break),
        )
        assert pass_upstream.calls == 1

        retry_upstream = _Upstream(
            _build_repeated_tool_call_reply("task", task_args, 3, "live"),
            _recovered_reply(finish_reason="stop"),
        )
        await _drive_result(
            plugin,
            retry_upstream.forward,
            _make_client_response(),
            _request(history_after_break),
        )
        assert retry_upstream.calls == 2

    async def test_streak_resets_on_new_user_turn(self) -> None:
        """A new user message resets prior duplicate streaks."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": 2}
                ],
            }
        )
        args_dict = {"action": "status"}
        args_json = json.dumps(args_dict)
        history = _build_tool_call_history(
            [
                _HistoricalToolCall("task", args_json, "h0"),
                _HistoricalToolCall("task", args_json, "h1"),
            ]
        ) + [_user_message("check again")]
        upstream = _Upstream(_build_repeated_tool_call_reply("task", args_dict, 2, "live"))
        await _drive_result(
            plugin, upstream.forward, _make_client_response(), _request(history)
        )
        assert upstream.calls == 1

    async def test_packed_chunk_retry_discards_uncommitted_next_call(self) -> None:
        """A packed chunk opening a next call does not leak across retry to break a streak."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "max_retry_attempt": 2,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": 2}
                ],
            }
        )
        task_args = '{"action": "status"}'
        history = _build_tool_call_history(
            [
                _HistoricalToolCall("task", task_args, "h0"),
                _HistoricalToolCall("task", task_args, "h1"),
            ]
        )
        call_open = _chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "tcA3",
                        "type": "function",
                        "function": {"name": "task", "arguments": task_args[:-1]},
                    }
                ]
            }
        )
        packed = _chunk(
            {
                "tool_calls": [
                    {"index": 0, "function": {"arguments": task_args[-1]}},
                    {
                        "index": 1,
                        "id": "tcLeak",
                        "type": "function",
                        "function": {"name": "other_tool", "arguments": '{"k": "v"}'},
                    },
                ]
            }
        )
        attempt_one = call_open + packed + sse_done()
        attempt_two = _build_repeated_tool_call_reply(
            "task", {"action": "status"}, 1, "tcRetry"
        )
        attempt_three = CHAT_WIRE.reply("3", ("content", "recovered"))
        upstream = _Upstream(attempt_one, attempt_two, attempt_three)

        written, _ = await _drive_wire(
            plugin, CHAT_WIRE, upstream, CHAT_WIRE.request(history)
        )
        assert upstream.calls == 3
        assert extract_sse_field(written) == "recovered"
        assert "other_tool" not in upstream.bodies[1].decode()

    @pytest.mark.parametrize("stream", [True, False], ids=["stream", "non-stream"])
    async def test_api_parity_bounded_exclusion_and_reset(
        self, wire: Wire, stream: bool
    ) -> None:
        """Bounded exclusion passes at N, retries at N + 1, and resets after recovery on both APIs."""
        plugin = OpenAIGuardRail(
            {
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": 2}
                ],
            }
        )
        args_dict = {"action": "status"}
        args_json = json.dumps(args_dict)

        at_limit_history = _build_tool_call_history(
            [_HistoricalToolCall("task", args_json, "h0")]
        )
        at_limit_upstream = _Upstream(
            wire.reply("1", ("tool_call", "live1", "task", args_dict))
        )
        await _drive_wire(
            plugin, wire, at_limit_upstream, wire.request(at_limit_history, stream=stream)
        )
        assert at_limit_upstream.calls == 1

        over_limit_history = _build_tool_call_history(
            [
                _HistoricalToolCall("task", args_json, "h0"),
                _HistoricalToolCall("task", args_json, "h1"),
            ]
        )
        over_limit_upstream = _Upstream(
            wire.reply("1", ("tool_call", "live2", "task", args_dict)),
            wire.reply("2", ("content", "recovered")),
        )
        written, _ = await _drive_wire(
            plugin,
            wire,
            over_limit_upstream,
            wire.request(over_limit_history, stream=stream),
        )
        assert over_limit_upstream.calls == 2
        if stream:
            assert wire.content_of(written) == "recovered"
        else:
            assert "recovered" in json.dumps(json.loads(written))

        reset_history = _build_tool_call_history(
            [
                _HistoricalToolCall("task", args_json, "h0"),
                _HistoricalToolCall("task", args_json, "h1"),
                _HistoricalToolCall("write_file", '{"path": "x"}', "h2"),
            ]
        )
        reset_upstream = _Upstream(
            wire.reply(
                "3",
                ("tool_call", "live3", "task", args_dict),
                ("tool_call", "live4", "task", args_dict),
            )
        )
        await _drive_wire(
            plugin, wire, reset_upstream, wire.request(reset_history, stream=stream)
        )
        assert reset_upstream.calls == 1

    async def test_break_loops_stays_independent_and_preserves_history_continuity(
        self,
    ) -> None:
        """break_loops still catches loops on excluded calls and across history boundaries."""
        plugin = OpenAIGuardRail(
            {
                "break_loops": True,
                "min_loop_distance": 50,
                "dedup_tool_calls": True,
                "tool_call_dedup_exclusions": [
                    {"tool_name_regex": "^task$", "max_dup_exclusion_count": 5}
                ],
            }
        )
        large_args = {"action": "status", "detail": "long_payload_" * 6}
        loop_upstream = _Upstream(
            _build_repeated_tool_call_reply("task", large_args, 2),
            _recovered_reply(finish_reason="stop"),
        )
        await _drive_result(plugin, loop_upstream.forward, _make_client_response())
        assert loop_upstream.calls == 2
        assert "repetition loop" in _forwarded_system_message(loop_upstream)

        suffix = "repeated_history_suffix_block_1234567890_" * 2
        history = [
            _user_message(),
            _assistant_tool_call("task", '{"action": "status"}', tc_id="h0"),
            _tool_result("ok", "h0"),
            _assistant_message("prefix_content_" + suffix),
        ]
        continuity_upstream = _Upstream(
            sse_content("1", suffix) + sse_finish_reason("1", "stop") + sse_done(),
            _recovered_reply(finish_reason="stop"),
        )
        await _drive_result(
            plugin,
            continuity_upstream.forward,
            _make_client_response(),
            _request(history),
        )
        assert continuity_upstream.calls == 2
        assert "repetition loop" in _forwarded_system_message(continuity_upstream)


# ── Same work on every API ──


# What a looping attempt sends of its second block before the loop is caught.
_LOOP_PARTIAL = LOOP_BLOCK[:66]
# What the second looping attempt sends, with the first retry pair in its history.
_SECOND_LOOP_PARTIAL = LOOP_BLOCK[:63]
# Assistant history text that the next reply repeats.
_HISTORY_TEXT = "history_block_content_" * 3


def _without_done(reply: bytes) -> bytes:
    """Drop the chat [DONE] sentinel from a reply, leaving what a client receives."""
    return reply.replace(sse_done(), b"")


async def _drive_wire(
    plugin: OpenAIGuardRail, wire: Wire, upstream: _Upstream, body: bytes
) -> tuple[bytes, MagicMock]:
    """Run one request of the wire's API through the guard rail."""
    client = _make_client_response()
    await _drive_result(plugin, upstream.forward, client, body, wire.path)
    return _written(client), client


def _first_turn(wire: Wire, stream: Optional[bool] = True) -> bytes:
    """The first request on the given wire."""
    return wire.request([_user_message()], stream)


class TestApiParityBasics:
    """The guard rail streams the same way on every API."""

    async def test_forces_stream(self, wire: Wire) -> None:
        """A request that did not ask to stream is sent on as a stream with its new length."""
        upstream = _Upstream(wire.reply("1", ("content", "hi")))
        await _drive_wire(OpenAIGuardRail({}), wire, upstream, _first_turn(wire, stream=False))
        assert _forwarded_body(upstream)["stream"] is True
        assert int(upstream.headers[-1]["Content-Length"]) == len(upstream.bodies[-1])

    async def test_responses_stream_is_forced_without_stream_options(self) -> None:
        """A forced Responses stream gets no stream options."""
        upstream = _Upstream(RESPONSES_WIRE.reply("1", ("content", "hi")))
        await _drive_wire(OpenAIGuardRail({}), RESPONSES_WIRE, upstream, _first_turn(RESPONSES_WIRE, stream=False))
        assert "stream_options" not in _forwarded_body(upstream)

    async def test_single_attempt_reaches_client_unchanged(self, wire: Wire) -> None:
        """A reply that passes every check reaches the client as it was sent."""
        reply = wire.reply("1", ("reasoning", "think"), ("content", "hello"), ("tool_call", "tc1", "read", {"p": 1}))
        written, client = await _drive_wire(
            OpenAIGuardRail({"break_loops": True, "dedup_tool_calls": True, "force_final_output": True}),
            wire, _Upstream(reply), _first_turn(wire),
        )
        assert written == _without_done(reply)
        assert client.write_eof.await_count == 1

    async def test_path_with_query_is_read_as_its_api(self, wire: Wire) -> None:
        """A request path with a query is checked in the format of its own API."""
        reply = wire.reply("1", ("reasoning", "think"), ("content", "hello"))
        upstream = _Upstream(reply)
        client = _make_client_response()
        await _drive_result(
            OpenAIGuardRail({"force_final_output": True}), upstream.forward, client,
            _first_turn(wire), wire.path + "?api-version=1",
        )
        assert upstream.calls == 1
        assert _written(client) == _without_done(reply)


class TestApiParityChecks:
    """Each check retries the reply on every API."""

    async def test_loop_is_retried(self, wire: Wire) -> None:
        """A looping reply is cut, retried, and the client gets the loop once."""
        upstream = _Upstream(
            wire.reply("1", ("content", LOOP_BLOCK), ("content", LOOP_BLOCK), ("content", LOOP_BLOCK), finish=None),
            wire.reply("2", ("content", "recovered")),
        )
        written, _ = await _drive_wire(OpenAIGuardRail({"break_loops": True}), wire, upstream, _first_turn(wire))
        assert upstream.calls == 2
        assert wire.content_of(written).endswith("recovered")
        assert wire.content_of(written).count(LOOP_BLOCK) == 1
        assert "repetition loop" in wire.system_texts(upstream.bodies[-1])[-1]

    async def test_duplicate_tool_call_is_retried(self, wire: Wire) -> None:
        """A repeated tool call is retried with a note that names the tool."""
        upstream = _Upstream(
            wire.reply("1", ("tool_call", "tc1", "read_file", {"path": "a"}), ("tool_call", "tc2", "read_file", {"path": "a"})),
            wire.reply("2", ("content", "recovered")),
        )
        await _drive_wire(OpenAIGuardRail({"dedup_tool_calls": True}), wire, upstream, _first_turn(wire))
        assert upstream.calls == 2
        system_text = wire.system_texts(upstream.bodies[-1])[-1]
        assert "repeating the same tool call" in system_text
        assert "read_file" in system_text

    async def test_invalid_tool_call_is_retried(self, wire: Wire) -> None:
        """A tool call with broken JSON arguments is retried."""
        upstream = _Upstream(
            wire.reply("1", ("tool_call", "tc1", "write_file", '{"path": ')),
            wire.reply("2", ("content", "recovered")),
        )
        await _drive_wire(OpenAIGuardRail({"validate_tool_calls": True}), wire, upstream, _first_turn(wire))
        assert upstream.calls == 2
        assert "invalid JSON arguments" in wire.system_texts(upstream.bodies[-1])[-1]

    @pytest.mark.parametrize("finish", ["stop", None], ids=["stop", "eof"])
    async def test_missing_final_output_is_retried(self, wire: Wire, finish: Optional[str]) -> None:
        """A reply with only reasoning is retried until it gives text."""
        upstream = _Upstream(
            wire.reply("1", ("reasoning", THINKING_ONLY), finish=finish),
            wire.reply("2", ("content", "final_answer")),
        )
        written, _ = await _drive_wire(OpenAIGuardRail({"force_final_output": True}), wire, upstream, _first_turn(wire))
        assert upstream.calls == 2
        assert wire.content_of(written) == "final_answer"
        assert "did not contain any text output" in wire.system_texts(upstream.bodies[-1])[-1]

    async def test_retry_body_holds_the_original_input_and_one_pair(self, wire: Wire) -> None:
        """Each retry sends the first input plus one partial reply and one note."""
        loop = wire.reply("1", ("content", LOOP_BLOCK), ("content", LOOP_BLOCK), ("content", LOOP_BLOCK), finish=None)
        upstream = _Upstream(loop, loop, wire.reply("3", ("content", "recovered")))
        body = wire.request([_user_message("first ask")])
        await _drive_wire(OpenAIGuardRail({"break_loops": True}), wire, upstream, body)
        assert upstream.calls == 3
        third = wire.history(upstream.bodies[2])
        assert [m["role"] for m in third] == ["user", "assistant", "system"]
        assert third[0]["content"] == "first ask"
        assert wire.history(upstream.bodies[1])[:1] == third[:1]
        assert third[1]["content"] == _SECOND_LOOP_PARTIAL

    async def test_history_primes_the_loop_detector(self, wire: Wire) -> None:
        """Assistant text in the history counts toward a loop in the new reply."""
        upstream = _Upstream(
            wire.reply("1", ("content", _HISTORY_TEXT), finish=None),
            wire.reply("2", ("content", "recovered")),
        )
        body = wire.request([_user_message(), _assistant_message(_HISTORY_TEXT)])
        await _drive_wire(OpenAIGuardRail({"break_loops": True}), wire, upstream, body)
        assert upstream.calls == 2

    async def test_responses_string_history_primes_the_loop_detector(self) -> None:
        """Assistant text given as a plain string in Responses input counts toward a loop."""
        upstream = _Upstream(
            RESPONSES_WIRE.reply("1", ("content", _HISTORY_TEXT), finish=None),
            RESPONSES_WIRE.reply("2", ("content", "recovered")),
        )
        body = responses_request([{"role": "user", "content": "do something"}, {"role": "assistant", "content": _HISTORY_TEXT}])
        await _drive_wire(OpenAIGuardRail({"break_loops": True}), RESPONSES_WIRE, upstream, body)
        assert upstream.calls == 2

    async def test_history_tool_call_primes_the_duplicate_detector(self, wire: Wire) -> None:
        """A tool call in the history counts as a repeat for the new reply."""
        upstream = _Upstream(
            wire.reply("1", ("tool_call", "tc2", "read_file", {"path": "a"})),
            wire.reply("2", ("content", "recovered")),
        )
        body = wire.request([_user_message(), _assistant_tool_call("read_file", '{"path": "a"}'), _tool_result("r", "tc1")])
        await _drive_wire(OpenAIGuardRail({"dedup_tool_calls": True}), wire, upstream, body)
        assert upstream.calls == 2

    async def test_generation_error_is_retried(self, wire: Wire) -> None:
        """A reply that fails while generating is retried."""
        failing = wire.attempt("1")
        upstream = _Upstream(failing.start() + failing.failure(), wire.reply("2", ("content", "recovered")))
        await _drive_wire(OpenAIGuardRail({"force_final_output": True}), wire, upstream, _first_turn(wire))
        assert upstream.calls == 2


async def _non_streaming_retry(wire: Wire) -> tuple[dict, MagicMock]:
    """Run a non-streaming request whose first attempt loops, and read the one reply."""
    upstream = _Upstream(
        wire.reply("1", ("content", LOOP_BLOCK), ("content", LOOP_BLOCK), ("content", LOOP_BLOCK), finish=None),
        wire.reply("2", ("content", "recovered")),
    )
    written, client = await _drive_wire(OpenAIGuardRail({"break_loops": True}), wire, upstream, _first_turn(wire, stream=False))
    return json.loads(written), client


class TestApiParityOutput:
    """A retried reply reaches the client as one reply on every API."""

    async def test_non_streaming_chat_retry_gets_one_reply(self) -> None:
        """A retried chat request that did not ask to stream gets one JSON reply with all the text."""
        reply, client = await _non_streaming_retry(CHAT_WIRE)
        assert client.headers["Content-Type"] == "application/json"
        assert reply["choices"][0]["message"]["content"] == LOOP_BLOCK + _LOOP_PARTIAL + "recovered"

    async def test_non_streaming_responses_retry_gets_one_reply(self) -> None:
        """A retried Responses request that did not ask to stream gets one reply holding every item."""
        reply, client = await _non_streaming_retry(RESPONSES_WIRE)
        assert client.headers["Content-Type"] == "application/json"
        assert reply["object"] == "response"
        assert [(item["status"], item["content"][0]["text"]) for item in reply["output"]] == [
            ("completed", LOOP_BLOCK), ("incomplete", _LOOP_PARTIAL), ("completed", "recovered"),
        ]

    async def test_retried_responses_stream_is_one_valid_stream(self) -> None:
        """A retried Responses stream reaches the client as one numbered stream."""
        wire = RESPONSES_WIRE
        upstream = _Upstream(
            wire.reply("1", ("reasoning", "plan"), ("content", LOOP_BLOCK), ("content", LOOP_BLOCK), ("content", LOOP_BLOCK), finish=None),
            wire.reply("2", ("content", "recovered")),
        )
        written, _ = await _drive_wire(OpenAIGuardRail({"break_loops": True}), wire, upstream, _first_turn(wire))
        payloads = parse_sse_payloads(written)
        assert [p["type"] for p in payloads].count("response.created") == 1
        assert [p["sequence_number"] for p in payloads] == list(range(len(payloads)))
        added = [p["output_index"] for p in payloads if p["type"] == "response.output_item.added"]
        assert added == list(range(len(added)))
        terminal = payloads[-1]["response"]
        assert terminal["id"] == "resp_1"
        assert [(item["type"], item["status"]) for item in terminal["output"]] == [
            ("reasoning", "completed"), ("message", "completed"), ("message", "incomplete"), ("message", "completed"),
        ]

    async def test_spliced_usage_is_the_last_attempts(self) -> None:
        """A retried Responses stream reports the usage of the last attempt."""
        wire = RESPONSES_WIRE
        retried = wire.attempt("2")
        upstream = _Upstream(
            wire.reply("1", ("content", LOOP_BLOCK), ("content", LOOP_BLOCK), ("content", LOOP_BLOCK), finish=None),
            retried.start() + retried.content("recovered") + retried.finish("stop", (7, 8, 15)),
        )
        written, _ = await _drive_wire(OpenAIGuardRail({"break_loops": True}), wire, upstream, _first_turn(wire))
        assert parse_sse_payloads(written)[-1]["response"]["usage"] == {"input_tokens": 7, "output_tokens": 8, "total_tokens": 15}


# The assistant turn the guard rail puts back for a call the client left out.
_INSERTED_TURN = {
    "role": "assistant", "reasoning_content": "plan the read",
    "tool_calls": [{"id": "call1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}}],
}


class TestApiParityResumption:
    """Saved turns go back into the next request on every API."""

    async def _first_turn_with_call(
        self, plugin: OpenAIGuardRail, wire: Wire, call_id: str, terminal_ids: Optional[dict[str, str]] = None
    ) -> None:
        """Run a first turn that ends with one call."""
        attempt = wire.attempt("1", terminal_ids)
        reply = attempt.start() + attempt.reasoning("plan the read") + attempt.tool_call(call_id, "read_file", {"path": "a"}) + attempt.finish("stop")
        upstream = _Upstream(reply)
        await _drive_wire(plugin, wire, upstream, _first_turn(wire))
        assert upstream.calls == 1

    @pytest.mark.parametrize(
        "wire, expected_turn",
        [
            pytest.param(CHAT_WIRE, {**_INSERTED_TURN, "content": ""}, id="chat"),
            pytest.param(RESPONSES_WIRE, _INSERTED_TURN, id="responses"),
        ],
    )
    async def test_missing_turn_is_inserted(self, wire: Wire, expected_turn: dict) -> None:
        """A tool result whose call turn the client left out gets that turn put back."""
        plugin = OpenAIGuardRail({})
        await self._first_turn_with_call(plugin, wire, "call_1")
        upstream = _Upstream(wire.reply("2", ("content", "done")))
        await _drive_wire(plugin, wire, upstream, wire.request([_user_message(), _tool_result("file", "call_1")]))
        assert wire.assistant_turns(upstream.bodies[-1]) == [expected_turn]

    async def test_reasoning_is_restored(self, wire: Wire) -> None:
        """Reasoning the client left out of a call turn is put back."""
        plugin = OpenAIGuardRail({})
        await self._first_turn_with_call(plugin, wire, "call_1")
        upstream = _Upstream(wire.reply("2", ("content", "done")))
        history = [_user_message(), _assistant_tool_call("read_file", '{"path": "a"}', tc_id="call_1"), _tool_result("file", "call_1")]
        await _drive_wire(plugin, wire, upstream, wire.request(history))
        turns = wire.assistant_turns(upstream.bodies[-1])
        assert len(turns) == 1
        assert turns[0]["reasoning_content"] == "plan the read"
        assert turns[0]["tool_calls"][0]["id"] == "call_1"

    async def test_terminal_ids_insert_the_turn_under_the_clients_id(self) -> None:
        """A missing turn is put back under the client's normalized call id."""
        wire = RESPONSES_WIRE
        plugin = OpenAIGuardRail({})
        await self._first_turn_with_call(plugin, wire, "call_1", {"call_1": "chatcmpl-tool-9"})
        upstream = _Upstream(wire.reply("2", ("content", "done")))
        await _drive_wire(plugin, wire, upstream, wire.request([_user_message(), _tool_result("file", "chatcmpl-tool-9")]))
        items = json.loads(upstream.bodies[-1])["input"]
        assert items[1:] == [
            {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "plan the read"}]},
            {"type": "function_call", "call_id": "chatcmpltool9", "name": "read_file", "arguments": '{"path": "a"}'},
            {"type": "function_call_output", "call_id": "chatcmpl-tool-9", "output": "file"},
        ]

    async def test_terminal_ids_restore_reasoning_without_a_duplicate_turn(self) -> None:
        """Reasoning is put back on the turn the client sent under the final call id."""
        wire = RESPONSES_WIRE
        plugin = OpenAIGuardRail({})
        await self._first_turn_with_call(plugin, wire, "call_1", {"call_1": "chatcmpl-tool-9"})
        upstream = _Upstream(wire.reply("2", ("content", "done")))
        history = [_user_message(), _assistant_tool_call("read_file", '{"path": "a"}', tc_id="chatcmpl-tool-9"), _tool_result("file", "chatcmpl-tool-9")]
        await _drive_wire(plugin, wire, upstream, wire.request(history))
        turns = wire.assistant_turns(upstream.bodies[-1])
        assert len(turns) == 1
        assert turns[0]["reasoning_content"] == "plan the read"
        assert turns[0]["tool_calls"][0]["id"] == "chatcmpl-tool-9"

    async def test_call_completed_before_a_retry_is_resumed(self, wire: Wire) -> None:
        """A call sent before a retry is put back with the call from the retry."""
        plugin = OpenAIGuardRail({"dedup_tool_calls": True})
        upstream = _Upstream(
            wire.reply("1", ("tool_call", "callA", "read_file", {"path": "a"}), ("tool_call", "callB", "read_file", {"path": "a"})),
            wire.reply("2", ("tool_call", "callC", "write_file", {"path": "b"})),
        )
        await _drive_wire(plugin, wire, upstream, _first_turn(wire))
        assert upstream.calls == 2
        follow_up = _Upstream(wire.reply("3", ("content", "done")))
        await _drive_wire(plugin, wire, follow_up, wire.request([_user_message(), _tool_result("ra", "callA"), _tool_result("rc", "callC")]))
        history = wire.history(follow_up.bodies[-1])
        assert [m["role"] for m in history] == ["user", "assistant", "tool", "assistant", "tool"]
        assert [m["tool_calls"][0]["id"] for m in history if m["role"] == "assistant"] == ["callA", "callC"]


# Each row holds the pieces, the chat label sent alone, the chat label packed into the last chunk,
# the Responses terminal status, which is None for a failed generation, and the upstream calls expected.
_FINISH_TABLE = [
    pytest.param([("tool_call", "tc1", "run", {"a": 1})], "tool_calls", "tool_calls", "completed", 1, id="stop-call-auto"),
    pytest.param([("tool_call", "tc1", "run", {"a": 1})], "tool_calls", "stop", "completed", 1, id="stop-call-named"),
    pytest.param([("tool_call", "tc1", "run", {"a": 1})], "stop", "stop", "completed", 1, id="stop-alone-with-call"),
    pytest.param([("content", "say"), ("tool_call", "tc1", "run", {"a": 1})], "tool_calls", "stop", "completed", 1, id="stop-call-named-content"),
    pytest.param([("tool_call", "tc1", "run", {"a": 1})], "length", "tool_calls", "incomplete", 1, id="length-call"),
    pytest.param([("reasoning", "thinking")], "length", "length", "incomplete", 1, id="length-reasoning-only"),
    pytest.param([("content", "partial")], "length", "length", "incomplete", 1, id="length-content"),
    pytest.param([("reasoning", "thinking")], "stop", "stop", "completed", 2, id="stop-nothing"),
    pytest.param([("content", "answer")], "stop", "stop", "completed", 1, id="stop-content"),
    pytest.param([], None, None, None, 2, id="error-nothing"),
    pytest.param([("content", "answer")], None, None, None, 1, id="error-after-content"),
]


def _pack_finish(reply: bytes, reason: str) -> bytes:
    """Move a finish reason into the last chunk."""
    events = [event for event in reply.split(b"\n\n") if event]
    last = json.loads(events[-1][len(b"data: "):])
    last["choices"][0]["finish_reason"] = reason
    events[-1] = b"data: " + json.dumps(last).encode()
    return b"\n\n".join(events) + b"\n\n" + sse_done()


def _finish_reply(shape: str, pieces: list[tuple], alone: Optional[str], packed: Optional[str], status: Optional[str]) -> bytes:
    """A reply on the given wire shape that ends with the given finish."""
    if shape == "responses":
        attempt = RESPONSES_WIRE.attempt("1")
        reply = attempt.start() + attempt.pieces(pieces)
        return reply + (attempt.stream.completed(status) if status else attempt.failure())
    reply = CHAT_WIRE.attempt("1").pieces(pieces)
    if alone is None:
        return reply + CHAT_WIRE.attempt("1").failure()
    if shape == "chat_packed" and pieces:
        return _pack_finish(reply, packed)
    return reply + sse_finish_reason("1", alone) + sse_done()


class TestFinalOutputDecision:
    """The final-output check decides on what was generated, the same on every wire shape."""

    @pytest.mark.parametrize("shape", ["responses", "chat_alone", "chat_packed"])
    @pytest.mark.parametrize("pieces, alone, packed, status, calls", _FINISH_TABLE)
    async def test_decision_table(
        self, shape: str, pieces: list[tuple], alone: Optional[str], packed: Optional[str], status: Optional[str], calls: int
    ) -> None:
        """Each finish shape is retried or kept the same way on every wire shape."""
        wire = RESPONSES_WIRE if shape == "responses" else CHAT_WIRE
        upstream = _Upstream(_finish_reply(shape, pieces, alone, packed, status), wire.reply("2", ("content", "final")))
        await _drive_wire(OpenAIGuardRail({"force_final_output": True}), wire, upstream, _first_turn(wire))
        assert upstream.calls == calls

    @pytest.mark.parametrize("shape", ["chat_alone", "chat_packed"])
    async def test_tool_calls_without_a_call_is_retried(self, shape: str) -> None:
        """A tool calls finish with no call and no text is retried."""
        reply = _finish_reply(shape, [("reasoning", "thinking")], "tool_calls", "tool_calls", "completed")
        upstream = _Upstream(reply, CHAT_WIRE.reply("2", ("content", "final")))
        await _drive_wire(OpenAIGuardRail({"force_final_output": True}), CHAT_WIRE, upstream, _first_turn(CHAT_WIRE))
        assert upstream.calls == 2


# ── Every piece of a chat chunk ──


def _chunk(delta: dict, finish_reason: Optional[str] = None, chat_id: str = "1") -> bytes:
    """One chat chunk with the given delta and finish reason."""
    choice: dict = {"index": 0, "delta": delta}
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    return sse_event({"id": chat_id, "choices": [choice]})


def _writes(client: MagicMock) -> list[bytes]:
    """The bytes written to the client, in order."""
    return [call[0][0] for call in client.write.call_args_list]


def _events_of(reply: bytes) -> list[bytes]:
    """The events of a reply."""
    return [event + b"\n\n" for event in reply.split(b"\n\n") if event]


class TestChatChunkPieces:
    """A chat chunk with many pieces is checked piece by piece."""

    async def test_packed_stop_with_reasoning_only_relays_the_chunk_then_retries(self) -> None:
        """A stop packed with reasoning is sent on, then the reply is retried."""
        attempt_one = sse_reasoning("1", "thin") + _chunk({"reasoning": "king"}, "stop") + sse_done()
        attempt_two = CHAT_WIRE.reply("2", ("content", "final"))
        upstream = _Upstream(attempt_one, attempt_two)
        written, _ = await _drive_wire(OpenAIGuardRail({"force_final_output": True}), CHAT_WIRE, upstream, _first_turn(CHAT_WIRE))
        assert upstream.calls == 2
        assert written == _without_done(attempt_one) + _without_done(attempt_two)

    @pytest.mark.parametrize("text_field", ["content", "reasoning"])
    @pytest.mark.parametrize("failure", ["duplicate", "invalid"])
    async def test_text_packed_with_a_failing_calls_opening(self, text_field: str, failure: str) -> None:
        """Text packed with the opening of a failing call reaches the client before the retry."""
        call_a = sse_tool_call("tcA", "read_file", {"path": "a"})
        packed = _chunk({text_field: "ok", "tool_calls": [{"index": 1, "id": "tcB", "type": "function", "function": {"name": "read_file"}}]})
        b_args = '{"path": "a"}' if failure == "duplicate" else '{"path": '
        b_rest = b"".join(_chunk({"tool_calls": [{"index": 1, "function": {"arguments": b_args[i:i + 3]}}]}) for i in range(0, len(b_args), 3))
        attempt_one = call_a + packed + b_rest + sse_finish_reason("1", "stop") + sse_done()
        attempt_two = CHAT_WIRE.reply("2", ("content", "final"))
        upstream = _Upstream(attempt_one, attempt_two)
        config = {"dedup_tool_calls": True} if failure == "duplicate" else {"validate_tool_calls": True}
        written, client = await _drive_wire(OpenAIGuardRail(config), CHAT_WIRE, upstream, _first_turn(CHAT_WIRE))
        assert upstream.calls == 2
        assert written == call_a + packed + _without_done(attempt_two)
        packed_index = len(_events_of(call_a))
        assert b"".join(_writes(client)[: packed_index + 1]) == call_a + packed

    async def test_reasoning_and_content_packed_reach_the_saved_turn(self) -> None:
        """Reasoning and content packed in one chunk are both saved for the turn."""
        plugin = OpenAIGuardRail({})
        reply = _chunk({"reasoning": "why", "content": "say"}) + sse_tool_call("call_1", "read_file", {"p": 1}) + sse_finish_reason("1", "stop") + sse_done()
        await _drive_wire(plugin, CHAT_WIRE, _Upstream(reply), _first_turn(CHAT_WIRE))
        upstream = _Upstream(CHAT_WIRE.reply("2", ("content", "done")))
        await _drive_wire(plugin, CHAT_WIRE, upstream, CHAT_WIRE.request([_user_message(), _tool_result("r", "call_1")]))
        turn = CHAT_WIRE.assistant_turns(upstream.bodies[-1])[0]
        assert turn["reasoning_content"] == "why"
        assert turn["content"] == "say"

    async def test_loop_in_a_reasoning_tail_withholds_the_chunk(self) -> None:
        """The second copy of the block arrives as the reasoning tail packed before content."""
        reasoning = sse_reasoning("1", LOOP_BLOCK)
        packed = _chunk({"reasoning": LOOP_BLOCK, "content": "x"})
        upstream = _Upstream(reasoning + packed + sse_done(), CHAT_WIRE.reply("2", ("content", "recovered")))
        written, _ = await _drive_wire(OpenAIGuardRail({"break_loops": True}), CHAT_WIRE, upstream, _first_turn(CHAT_WIRE))
        assert upstream.calls == 2
        assert packed not in written

    async def test_two_fragments_in_one_delta_are_one_valid_call(self) -> None:
        """Two argument parts in one chunk make one valid call."""
        plugin = OpenAIGuardRail({"validate_tool_calls": True})
        opening = _chunk({"tool_calls": [
            {"index": 0, "id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":'}},
            {"index": 0, "function": {"arguments": ' "a"}'}},
        ]})
        upstream = _Upstream(opening + sse_finish_reason("1", "stop") + sse_done())
        await _drive_wire(plugin, CHAT_WIRE, upstream, _first_turn(CHAT_WIRE))
        assert upstream.calls == 1
        follow_up = _Upstream(CHAT_WIRE.reply("2", ("content", "done")))
        await _drive_wire(plugin, CHAT_WIRE, follow_up, CHAT_WIRE.request([_user_message(), _tool_result("r", "call_1")]))
        saved = CHAT_WIRE.assistant_turns(follow_up.bodies[-1])[0]["tool_calls"][0]["function"]
        assert saved == {"name": "read_file", "arguments": '{"path": "a"}'}

    async def test_loop_completed_by_content_withholds_a_chunk_whose_reasoning_passed(self) -> None:
        """A chunk whose content ends a loop is held back even when its reasoning passed."""
        first = _chunk({"reasoning": "r", "content": LOOP_BLOCK})
        second = _chunk({"reasoning": "r", "content": LOOP_BLOCK})
        attempt_two = CHAT_WIRE.reply("2", ("content", "recovered"))
        upstream = _Upstream(first + second + sse_done(), attempt_two)
        written, _ = await _drive_wire(OpenAIGuardRail({"break_loops": True}), CHAT_WIRE, upstream, _first_turn(CHAT_WIRE))
        assert upstream.calls == 2
        assert written == first + _without_done(attempt_two)

    async def test_two_choices_read_all_text_before_finish(self) -> None:
        """Text in a second choice counts before the finish of the first."""
        chunk = sse_event({"id": "1", "choices": [
            {"index": 0, "delta": {"reasoning": "r"}, "finish_reason": "stop"},
            {"index": 1, "delta": {"content": "answer"}, "finish_reason": "stop"},
        ]})
        upstream = _Upstream(chunk + sse_done(), CHAT_WIRE.reply("2", ("content", "final")))
        await _drive_wire(OpenAIGuardRail({"force_final_output": True}), CHAT_WIRE, upstream, _first_turn(CHAT_WIRE))
        assert upstream.calls == 1

    async def test_failing_call_end_packed_with_next_opening_is_withheld(self) -> None:
        """A chunk that ends a failing call is held back with the next opening."""
        call_x = sse_tool_call("tcX", "read_file", {"path": "a"})
        a_args = '{"path": "a"}'
        a_open = _chunk({"tool_calls": [{"index": 1, "id": "tcA", "type": "function", "function": {"name": "read_file", "arguments": a_args[:-1]}}]})
        packed = _chunk({"tool_calls": [
            {"index": 1, "function": {"arguments": a_args[-1]}},
            {"index": 2, "id": "tcB", "type": "function", "function": {"name": "other"}},
        ]})
        attempt_two = CHAT_WIRE.reply("2", ("content", "final"))
        upstream = _Upstream(call_x + a_open + packed + sse_done(), attempt_two)
        written, _ = await _drive_wire(OpenAIGuardRail({"dedup_tool_calls": True}), CHAT_WIRE, upstream, _first_turn(CHAT_WIRE))
        assert upstream.calls == 2
        assert written == call_x + _without_done(attempt_two)

    async def test_valid_call_end_packed_with_failing_next_opening_is_sent_with_its_call(self) -> None:
        """A chunk that ends a good call is sent even when the next call it opens fails."""
        a_args = '{"path": "a"}'
        a_open = _chunk({"tool_calls": [{"index": 0, "id": "tcA", "type": "function", "function": {"name": "read_file", "arguments": a_args[:-1]}}]})
        packed = _chunk({"tool_calls": [
            {"index": 0, "function": {"arguments": a_args[-1]}},
            {"index": 1, "id": "tcB", "type": "function", "function": {"name": "read_file"}},
        ]})
        b_rest = _chunk({"tool_calls": [{"index": 1, "function": {"arguments": a_args}}]})
        attempt_two = CHAT_WIRE.reply("2", ("content", "final"))
        upstream = _Upstream(a_open + packed + b_rest + sse_finish_reason("1", "stop") + sse_done(), attempt_two)
        written, client = await _drive_wire(OpenAIGuardRail({"dedup_tool_calls": True}), CHAT_WIRE, upstream, _first_turn(CHAT_WIRE))
        assert upstream.calls == 2
        assert written == a_open + packed + _without_done(attempt_two)
        assert b"".join(_writes(client)[:2]) == a_open + packed

    async def test_content_packed_with_a_valid_calls_opening_sends_packed_chunk_first(self) -> None:
        """Content packed with a good call opening is sent first, then the rest of the call."""
        packed = _chunk({"content": "ok", "tool_calls": [{"index": 0, "id": "tcB", "type": "function", "function": {"name": "read_file"}}]})
        b_rest = _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"p": 1}'}}]})
        finish = sse_finish_reason("1", "stop")
        upstream = _Upstream(packed + b_rest + finish + sse_done())
        written, client = await _drive_wire(OpenAIGuardRail({"dedup_tool_calls": True}), CHAT_WIRE, upstream, _first_turn(CHAT_WIRE))
        assert written == packed + b_rest + finish
        assert _writes(client)[:3] == [packed, b"", b_rest + finish]


# The guard rail set up the way the production config runs it.
_PRODUCTION_GUARD_CONFIG = {
    "break_loops": True,
    "min_loop_distance": 150,
    "force_final_output": True,
    "dedup_tool_calls": True,
    "validate_tool_calls": True,
}
_ANSWER_BUDGET_S = 1.0
_CHILD_START_TIMEOUT_S = 60.0

# A made up long agent run. After one user turn the model spends some
# opening turns searching the web and reading background tasks, mostly two
# calls a turn. Then it re-reads one task result a turn, and before each call
# writes nearly the same plan to finish, with a numbered list of the same
# evidence task ids and short notes.
_LONG_RUN_SEED = 7
_OPENING_TURNS = 42
# Every eighth opening turn makes one call, the others make two.
_OPENING_TURNS_PER_ONE_CALL_TURN = 8
# The opening turn where the model writes out a long plan.
_OPENING_LONG_TURN = 30
_OPENING_LONG_TURN_SENTENCES = 50
_OPENING_SENTENCE_COUNTS = (1, 1, 1, 1, 1, 1, 2, 3, 4, 8)
_OPENING_TOOLS = ("task", "web_fetch", "google_search", "github", "brave_search")
_OPENING_TOOL_WEIGHTS = (36, 27, 9, 6, 1)
_FETCH_PROMPT_MIN_SENTENCES = 2
_FETCH_PROMPT_MAX_SENTENCES = 5
_CLOSING_TURNS = 150
# Closing turns that mention a version change, written with an arrow.
_VERSION_NOTE_TURNS = (33, 133)
_EVIDENCE_TASKS = 14
_LISTED_EVIDENCE_TASKS = 13
_OPENING_ONLY_TASKS = 22
# Values repeat to make some of them more likely.
_TASK_RESULT_MAX_CHARS = (500,) * 8 + (25000,) * 6 + (600,) * 5 + (5000,) * 3 + (
    400, 800, 50000, 1000, 3000, 1500, 2000, 900, 4000, 700,
)
_TASK_RESULT_OFFSETS = (0,) * 30 + (1500, 3000, 5000)
_CLOSING_TURN_WITHOUT_LIST_CHANCE = 0.15
_SAYS_WHICH_IDS_TO_CITE_CHANCE = 0.7
_SAYS_NUMBERS_WERE_CHECKED_CHANCE = 0.4
_TWO_LINE_LIST_END_CHANCE = 0.5
_SAME_LIST_ORDER_CHANCE = 0.45
_DROP_LATE_ENTRY_CHANCE = 0.3
# The entries near the end of the list, one of which is sometimes left out.
_LATE_ENTRIES = 3
_SWAP_NEIGHBOURS_CHANCE = 0.5
_ADD_UNLISTED_TASK_CHANCE = 0.02
_SAME_NOTE_CHANCE = 0.6
_EVIDENCE_DETAILS_PER_TASK = 5
_OPENING_SHORT_SENTENCES = (
    "Let me pull both of those task outputs now.",
    "Let me check both task results.",
    "Let me fetch the second source too.",
    "Time to look up the reported scores.",
    "Both tasks are started, let me read them.",
    "I will open that whole page next.",
)
_OPENING_PLAN_SENTENCES = (
    "The question asks for scores reported by a paper and by a blog post.",
    "Results tables come first, after that the benchmark part of the blog.",
    "The search results point to the paper page and its PDF.",
    "The blog post may only show the numbers in a chart.",
    "I need the exact percentages, not rounded ones.",
    "The repo might hold the benchmark code and the raw scores.",
    "I will start background tasks for each page and read them later.",
)
_LONG_PLAN_SENTENCES = _OPENING_PLAN_SENTENCES + (
    "Some pages failed to load, so I will try the PDF — it usually has the tables.",
)
# Each of these makes one sentence from one pick in every slot.
_SAYS_DATA_IS_IN = (
    ("I have now gathered", "I now have", "I've collected", "Now I have", "I have verified", "I have read",
     "I've gathered", "I have checked", "At this point I have", "By now I have", "I finally have"),
    ("comprehensive", "extensive", "detailed", "all the key", "enough", "the exact", "complete", "solid",
     "thorough", "consistent", "reliable", "plenty of"),
    ("data from the two main sources.", "numbers from both sources.",
     "hard numbers from the paper and the blog.", "results from every key task.",
     "figures for both frameworks.", "benchmark numbers from all sources.", "task results I need.",
     "evidence for each claim.", "scores across all reported models.",
     "material from the paper, blog and repo."),
)
_SAYS_ANSWER_COMES_NEXT = (
    ("Let me", "Now let me", "Next I will", "I will now", "Time to", "I should", "It is time to"),
    ("compile", "write", "compose", "put together", "build", "assemble", "prepare", "finish", "draft",
     "produce"),
    ("the final JSON deliverable", "my final JSON response", "the final answer", "my final response",
     "a final JSON answer", "our deliverable JSON"),
    (".", "now.", "with the evidence task IDs.", "with the summary.", "using these results.",
     "in the requested format."),
)
_SAYS_WHICH_IDS_TO_CITE = (
    ("I'll", "I will", "Let me", "I want to", "I plan to", "I should"),
    ("include", "cite", "select", "list", "keep", "reference", "mention"),
    ("key", "the most relevant", "my most important", "all evidence", "verified"),
    ("task IDs that contain unique numbers.", "task IDs holding the relevant data.",
     "task IDs whose results I have read.", "task IDs with the strongest numbers.",
     "task IDs that back each claim.", "task IDs from the results above."),
)
_SAYS_NUMBERS_WERE_CHECKED = (
    ("I have verified", "I double checked", "I confirmed", "I cross checked", "I compared", "I reread"),
    ("headline numbers", "every percentage", "all table values", "key quantitative data", "model scores"),
    ("against full text.", "in more than one result.", "with original tables.",
     "from multiple task results."),
)
_SAYS_LIST_HEADER = (
    ("The", "The key", "The final", "My"),
    ("task IDs", "evidence task IDs", "task IDs with unique numbers"),
    ("I will cite:", "to include:", "I want to include are:", "for the answer:", "are:"),
)
_SAYS_LIST_IS_DONE = (
    ("Let me write", "Now I will write", "I will now write", "Let me give", "Now let me provide"),
    ("the final JSON", "the final JSON deliverable", "the final answer", "the final JSON response"),
    ("now.", "citing these IDs.", "with these IDs and a short summary.", "with a full summary.",
     "with these IDs and a thorough summary."),
)
_EVIDENCE_SOURCES = ("Alpha paper", "Beta blog post", "Alpha paper PDF", "Beta docs")
_EVIDENCE_PARTS = (
    "full results tables", "abstract page", "section 4 details", "venue confirmation",
    "benchmark chart image", "method code", "release notes", "exact quotes", "summary table",
    "appendix B", "results page", "cost table", "model list", "FAQ page",
)
_EVIDENCE_DETAILS = (
    "{p}% absolute gain, {n} fewer turns",
    "Tables {n}, {m}, {k}",
    "headline claim of {p}%",
    "{p}%, {q}%, {r}% figures",
    "for {n} models",
    "through version {n}.{m}",
    "no numbers in the text",
    "{p}% on the hard split",
    "{a} vs {b} comparison",
    "{a} at {p}% and {b} at {q}%",
    "{a} set results",
    "{a}-{n} scores",
    "exact quotes from page {n}",
    "dataset size {n}k samples",
    "cost per run ${n}.{m}",
    "latency {n}ms median",
    "ablation over {n} prompts",
    "{n} of {m} tasks solved",
    "step count drops {p}%",
    "error bars of {q}%",
    "plot axis labels only",
    "GPU hours {n}{m}",
    "pass@1 {p}.{n}%",
    "win rate {p}% over {a}",
    "released {a} {n}",
    "authors list and venue",
    "leaderboard snapshot of {n} entries",
    "{a} baseline at {q}%",
)
_NAME_SYLLABLES = (
    "ka", "lo", "mi", "ter", "va", "sun", "dro", "pel", "qui", "zan", "ro", "bex", "tu", "nor", "fi", "gal",
)


def _made_up_task_ids(rng: random.Random, count: int) -> list[str]:
    """Made up background task ids."""
    return [str(uuid.UUID(int=rng.getrandbits(128), version=4)) for _ in range(count)]


def _compose_sentence(rng: random.Random, slots: tuple[tuple[str, ...], ...]) -> str:
    """One sentence made of a random pick from every slot."""
    return " ".join(rng.choice(words) for words in slots).replace(" .", ".")


def _made_up_name(rng: random.Random) -> str:
    """A made up product or dataset name."""
    return "".join(rng.choice(_NAME_SYLLABLES) for _ in range(rng.randint(2, 3))).capitalize()


def _ways_to_describe_evidence(rng: random.Random, evidence_index: int) -> tuple[str, ...]:
    """The notes the model may write next to one evidence task in its list."""
    source = _EVIDENCE_SOURCES[evidence_index % len(_EVIDENCE_SOURCES)]
    part = _EVIDENCE_PARTS[evidence_index]
    detail_values = {key: rng.randint(2, 99) for key in "pqrnmk"}
    detail_values |= {"a": _made_up_name(rng), "b": _made_up_name(rng)}
    templates = rng.sample(_EVIDENCE_DETAILS, _EVIDENCE_DETAILS_PER_TASK)
    details = [template.format(**detail_values) for template in templates]
    detail_suffixes = [""] + [f" ({detail})" for detail in details]
    neighbour_pairs = zip(details, details[1:])
    detail_suffixes += [f" ({detail}, {next_detail})" for detail, next_detail in neighbour_pairs]
    prefixes = ("", f"{source} ", f"{source} ", f"{_made_up_name(rng)} ")
    return tuple(f"{prefix}{part}{suffix}" for prefix in prefixes for suffix in detail_suffixes)


def _task_result_call(rng: random.Random, task_ids: list[str]) -> tuple[str, str]:
    """A call that reads part of a background task's result."""
    return "task", json.dumps({
        "action": "result",
        "task_id": rng.choice(task_ids),
        "wait": False,
        "wait_timeout": None,
        "offset": rng.choice(_TASK_RESULT_OFFSETS),
        "max_char": rng.choice(_TASK_RESULT_MAX_CHARS),
        "tail": None,
    }, separators=(",", ":"))


def _opening_call(rng: random.Random, turn: int, task_ids: list[str]) -> tuple[str, str]:
    """A call the model makes while it still gathers sources."""
    name = rng.choices(_OPENING_TOOLS, _OPENING_TOOL_WEIGHTS)[0]
    topic = f"{rng.choice(_EVIDENCE_SOURCES)} {rng.choice(_EVIDENCE_PARTS)}"
    if name == "task":
        return _task_result_call(rng, task_ids)
    if name == "web_fetch":
        prompt_length = rng.randint(_FETCH_PROMPT_MIN_SENTENCES, _FETCH_PROMPT_MAX_SENTENCES)
        return name, json.dumps({
            "url": f"https://example.com/{topic.replace(' ', '-').lower()}/{turn}",
            "prompt": " ".join(rng.sample(_OPENING_PLAN_SENTENCES, prompt_length)),
        })
    if name == "github":
        return name, json.dumps({
            "action": "search_code", "repo": "example/agent-bench", "query": f"{topic} benchmark",
            "number": None, "path": None, "ref": None, "limit": 10, "state": None,
        })
    return name, json.dumps({"query": f"{topic} benchmark results", "freshness": "year"})


def _ends_with_a_repeat(items: list) -> bool:
    """Whether the last few items repeat the few items right before them."""
    return any(items[-2 * n : -n] == items[-n:] for n in range(1, len(items) // 2 + 1))


def _add_call_without_repeat(
    calls_so_far: list[tuple[str, str]], make_call: Callable[[], tuple[str, str]]
) -> tuple[str, str]:
    """Make a call that does not leave the run's calls ending with a repeat, and add it to them."""
    call = make_call()
    while _ends_with_a_repeat(calls_so_far + [call]):
        call = make_call()
    calls_so_far.append(call)
    return call


def _long_plan(rng: random.Random) -> str:
    """A long plan that never repeats itself back to back."""
    sentences: list[str] = []
    while len(sentences) < _OPENING_LONG_TURN_SENTENCES:
        sentences.append(rng.choice(_LONG_PLAN_SENTENCES))
        if _ends_with_a_repeat(sentences):
            sentences.pop()
    return " ".join(sentences)


def _opening_reasoning(rng: random.Random, turn: int) -> str:
    """A short note, or on one turn a long plan, written while gathering sources."""
    if turn == _OPENING_LONG_TURN:
        return _long_plan(rng)
    count = rng.choice(_OPENING_SENTENCE_COUNTS)
    if count == 1:
        return rng.choice(_OPENING_SHORT_SENTENCES)
    return " ".join(rng.sample(_OPENING_PLAN_SENTENCES, min(count, len(_OPENING_PLAN_SENTENCES))))


def _plan_to_finish(rng: random.Random, has_version_note: bool) -> str:
    """A few sentences saying the data is in and the final answer comes next."""
    sentences = [
        _compose_sentence(rng, _SAYS_DATA_IS_IN),
        _compose_sentence(rng, _SAYS_ANSWER_COMES_NEXT),
    ]
    if rng.random() < _SAYS_WHICH_IDS_TO_CITE_CHANCE:
        sentences.append(_compose_sentence(rng, _SAYS_WHICH_IDS_TO_CITE))
    if rng.random() < _SAYS_NUMBERS_WERE_CHECKED_CHANCE:
        sentences.insert(1, _compose_sentence(rng, _SAYS_NUMBERS_WERE_CHECKED))
    if has_version_note:
        sentences.append(f"The numbers moved from version {rng.randint(1, 9)} → {rng.randint(10, 19)}.")
    return " ".join(sentences)


class _EvidenceList:
    """The numbered evidence list the model rewrites, nearly the same, every closing turn."""

    def __init__(self, rng: random.Random, task_ids: list[str]) -> None:
        self._rng = rng
        self._task_ids = task_ids
        self._ways_to_describe = [_ways_to_describe_evidence(rng, i) for i in range(len(task_ids))]
        self._listed_tasks = list(range(_LISTED_EVIDENCE_TASKS))
        self._note_for_task = {task: notes[0] for task, notes in enumerate(self._ways_to_describe)}

    def next_version(self) -> str:
        """The next version of the list, as numbered lines."""
        rng = self._rng
        if rng.random() >= _SAME_LIST_ORDER_CHANCE:
            listed = list(range(_LISTED_EVIDENCE_TASKS))
            if rng.random() < _DROP_LATE_ENTRY_CHANCE:
                listed.pop(rng.randrange(_LISTED_EVIDENCE_TASKS - _LATE_ENTRIES, _LISTED_EVIDENCE_TASKS))
            if rng.random() < _SWAP_NEIGHBOURS_CHANCE:
                i = rng.randrange(len(listed) - 1)
                listed[i], listed[i + 1] = listed[i + 1], listed[i]
            if rng.random() < _ADD_UNLISTED_TASK_CHANCE:
                listed.append(_EVIDENCE_TASKS - 1)
            self._listed_tasks = listed
        lines = []
        for number, task in enumerate(self._listed_tasks, 1):
            if rng.random() >= _SAME_NOTE_CHANCE:
                self._note_for_task[task] = rng.choice(self._ways_to_describe[task])
            lines.append(f"{number}. `{self._task_ids[task]}` - {self._note_for_task[task]}")
        return "\n".join(lines)


def _closing_reasoning(rng: random.Random, evidence: _EvidenceList, has_version_note: bool) -> str:
    """A plan to finish, usually with the evidence list the answer will cite."""
    plan = _plan_to_finish(rng, has_version_note)
    if rng.random() < _CLOSING_TURN_WITHOUT_LIST_CHANCE:
        return plan
    list_end = _compose_sentence(rng, _SAYS_LIST_IS_DONE)
    if rng.random() < _TWO_LINE_LIST_END_CHANCE:
        list_end = f"{_compose_sentence(rng, _SAYS_DATA_IS_IN)}\n{list_end}"
    header = _compose_sentence(rng, _SAYS_LIST_HEADER)
    return f"{plan}\n\n{header}\n{evidence.next_version()}\n\n{list_end}"


def _turn_messages(reasoning: str, calls: list[tuple[str, str]], first_call_number: int) -> list[dict]:
    """The assistant message that thinks and makes the calls, then one tool result per call."""
    tool_calls = [
        {
            "id": f"call_{number:024x}",
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }
        for number, (name, arguments) in enumerate(calls, first_call_number)
    ]
    results = [_tool_result(f"Result of {call['function']['name']}.", call["id"]) for call in tool_calls]
    return [{"role": "assistant", "reasoning_content": reasoning, "tool_calls": tool_calls}, *results]


def _long_agent_run_messages() -> list[dict]:
    """The history of a long made up agent run that keeps re-reading its task results.

    Returns:
        A system and a user message, then assistant tool call turns, each
        followed by one tool result per call.
    """
    rng = random.Random(_LONG_RUN_SEED)
    evidence_ids = _made_up_task_ids(rng, _EVIDENCE_TASKS)
    all_ids = evidence_ids + _made_up_task_ids(rng, _OPENING_ONLY_TASKS)
    evidence = _EvidenceList(rng, evidence_ids)
    messages: list[dict] = [
        {"role": "system", "content": "You are a research agent. Use the tools to answer."},
        _user_message("Compare the published benchmark numbers of two agent frameworks."),
    ]
    calls_so_far: list[tuple[str, str]] = []
    for turn in range(_OPENING_TURNS):
        reasoning = _opening_reasoning(rng, turn)
        first_call_number = len(calls_so_far) + 1
        is_one_call_turn = (turn + 1) % _OPENING_TURNS_PER_ONE_CALL_TURN == 0
        calls = []
        for _ in range(1 if is_one_call_turn else 2):
            call = _add_call_without_repeat(calls_so_far, lambda: _opening_call(rng, turn, all_ids))
            calls.append(call)
        messages += _turn_messages(reasoning, calls, first_call_number)
    for closing_turn in range(_CLOSING_TURNS):
        reasoning = _closing_reasoning(rng, evidence, closing_turn in _VERSION_NOTE_TURNS)
        first_call_number = len(calls_so_far) + 1
        call = _add_call_without_repeat(calls_so_far, lambda: _task_result_call(rng, evidence_ids))
        messages += _turn_messages(reasoning, [call], first_call_number)
    return messages


def _answer_in_child(body: bytes, conn: Connection) -> None:
    """Answer one request through a production like guard rail and send back how long it took.

    Args:
        body: The request the client sends.
        conn: Where to say the guard rail is set up, then send the seconds the
            answer took and how many times the upstream was called.
    """
    plugin = OpenAIGuardRail(_PRODUCTION_GUARD_CONFIG)
    upstream = _Upstream(_final_answer_reply())
    client = _make_client_response()
    conn.send("ready")
    start = time.perf_counter()
    written = asyncio.run(_drive(plugin, upstream.forward, client, body))
    elapsed = time.perf_counter() - start
    assert extract_sse_field(written) == "final_answer"
    assert parse_sse_payloads(written)[-1]["choices"][0]["finish_reason"] == "stop"
    conn.send((elapsed, upstream.calls))


class TestLongHistoryLatency:
    def test_long_agent_run_is_answered_within_budget(self) -> None:
        """Answer a long history of task polls within one second."""
        messages = _long_agent_run_messages()
        body = _request(messages)
        call_count = sum(len(m.get("tool_calls") or []) for m in messages)
        reasoning_chars = sum(len(m.get("reasoning_content") or "") for m in messages)
        size = (
            f"{len(messages)} messages, {call_count} tool calls, "
            f"{reasoning_chars} reasoning chars, {len(body)} request bytes"
        )
        context = multiprocessing.get_context("spawn")
        reader, writer = context.Pipe(duplex=False)
        child = context.Process(target=_answer_in_child, args=(body, writer), daemon=True)
        child.start()
        writer.close()
        try:
            assert reader.poll(_CHILD_START_TIMEOUT_S), "the child process never got ready"
            assert reader.recv() == "ready"
            is_answered = reader.poll(_ANSWER_BUDGET_S)
            assert is_answered, (
                f"the guard rail took over {_ANSWER_BUDGET_S}s to answer a request "
                f"with {size}, so it was killed"
            )
            elapsed, upstream_calls = reader.recv()
        finally:
            child.kill()
            child.join()
        assert upstream_calls == 1
        assert elapsed <= _ANSWER_BUDGET_S, f"the guard rail took {elapsed:.2f}s on a request with {size}"


_UNICODE_BOUNDARY_CODE_POINTS = 10
_UNICODE_LARGER_MIN_DISTANCE = 15
_SMALL_LOOP_BLOCK_SIZE = 5
_FIRST_CHAR_TRIGGER_BLOCK_SIZE = 50
_FIRST_CHAR_TRIGGER_PREFIX_COUNT = 99


class TestLoopDetectorBoundaryBehavior:
    @pytest.mark.parametrize(
        "config",
        [
            pytest.param({"min_loop_distance": 0}, id="zero"),
            pytest.param({"min_loop_distance": -1}, id="negative"),
            pytest.param({"min_loop_distance": True}, id="bool-true"),
            pytest.param({"min_loop_distance": False}, id="bool-false"),
            pytest.param({"min_loop_distance": "50"}, id="string"),
            pytest.param({"min_loop_distance": 1.5}, id="float"),
            pytest.param({"min_loop_distance": None}, id="none"),
        ],
    )
    def test_invalid_min_loop_distance_raises_config_error(self, config: dict) -> None:
        """Invalid min_loop_distance values fail fast with ConfigError at startup."""
        with pytest.raises(ConfigError, match="OpenAIGuardRail: min_loop_distance"):
            OpenAIGuardRail(config)

    async def test_unicode_min_loop_distance_counts_code_points_not_utf8_bytes(self) -> None:
        """Multi-byte Unicode repeats are measured in code points rather than UTF-8 bytes."""
        # Each arrow is 3 UTF-8 bytes, so 10 arrows are 30 bytes but only 10 code points.
        arrow_block = "→" * _UNICODE_BOUNDARY_CODE_POINTS
        stream = sse_content("1", arrow_block) + sse_content("1", arrow_block) + sse_done()

        no_loop_plugin = OpenAIGuardRail(
            {"break_loops": True, "min_loop_distance": _UNICODE_LARGER_MIN_DISTANCE}
        )
        no_loop_upstream = _Upstream(stream)
        await _drive_result(no_loop_plugin, no_loop_upstream.forward, _make_client_response())
        assert no_loop_upstream.calls == 1

        loop_plugin = OpenAIGuardRail(
            {"break_loops": True, "min_loop_distance": _UNICODE_BOUNDARY_CODE_POINTS}
        )
        loop_upstream = _Upstream(stream, _recovered_reply())
        await _drive_result(loop_plugin, loop_upstream.forward, _make_client_response())
        assert loop_upstream.calls == 2

    async def test_unpaired_surrogate_in_history_and_stream_does_not_crash(self) -> None:
        """Unpaired UTF-16 surrogates in history and streamed chunks do not raise encoding errors."""
        plugin = OpenAIGuardRail(
            {"break_loops": True, "min_loop_distance": _UNICODE_BOUNDARY_CODE_POINTS}
        )
        history_text = "prefix_\ud800_history_"
        repeated_block = "loop_\ud800_unit_"
        upstream = _Upstream(
            sse_content("1", repeated_block) + sse_content("1", repeated_block) + sse_done(),
            _recovered_reply(),
        )
        written = await _drive(
            plugin,
            upstream.forward,
            _make_client_response(),
            _request([_assistant_message(history_text)]),
        )
        assert upstream.calls == 2
        assert extract_sse_field(written).endswith("recovered")

    @pytest.mark.parametrize("min_distance", [1, _SMALL_LOOP_BLOCK_SIZE])
    async def test_small_min_loop_distance_detects_short_repeats(
        self, min_distance: int
    ) -> None:
        """Small min_loop_distance values detect repeats at the exact configured length."""
        plugin = OpenAIGuardRail({"break_loops": True, "min_loop_distance": min_distance})
        block = "abcde"[:min_distance]
        upstream = _Upstream(
            sse_content("1", block) + sse_content("1", block) + sse_done(),
            _recovered_reply(),
        )
        await _drive_result(plugin, upstream.forward, _make_client_response())
        assert upstream.calls == 2

    async def test_first_char_loop_trigger_rolls_back_cleanly_on_retry(self) -> None:
        """A single-character chunk that closes a loop rolls back cleanly before retry continues."""
        plugin = OpenAIGuardRail(
            {"break_loops": True, "min_loop_distance": _FIRST_CHAR_TRIGGER_BLOCK_SIZE}
        )
        upstream = _Upstream(
            sse_content("1", "a" * _FIRST_CHAR_TRIGGER_BLOCK_SIZE)
            + sse_content("1", "a" * (_FIRST_CHAR_TRIGGER_BLOCK_SIZE - 1))
            + sse_content("1", "a")
            + sse_done(),
            sse_content("2", "b") + sse_finish_reason("2", "stop") + sse_done(),
        )
        written = await _drive(plugin, upstream.forward, _make_client_response())
        assert upstream.calls == 2
        assert extract_sse_field(written) == "a" * _FIRST_CHAR_TRIGGER_PREFIX_COUNT + "b"


_TELEMETRY_LOOP_BLOCK = "repeat_block_" * 6
_LATE_USAGE = (70, 80, 150)


class TestGuardRailTelemetry:
    """OpenAIGuardRail records retries and guard-rail attributes on the entry span."""

    async def test_clean_intercepted_request_emits_zero_retries_and_client_stream_flag(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """A clean intercepted non-streaming request emits retries=0 and omits trigger_reasons."""
        plugin = OpenAIGuardRail({"break_loops": True, "max_retry_attempt": 2})
        upstream = _Upstream(CHAT_WIRE.reply("1", ("content", "clean answer")))
        with (
            start_span("gpu_proxy.request", kind=SpanKind.SERVER) as request_span,
            use_request_trace_context("llm", request_span) as request_context,
        ):
            await _drive_result(
                plugin,
                upstream.forward,
                _make_client_response(),
                _request([_user_message("hello")], stream=False),
            )
            assert request_context.is_client_stream is False

        finished = span_exporter.get_finished_spans()
        assert len(finished) == 1
        attrs = finished[0].attributes
        assert attrs["gpu_proxy.guard_rail.retries"] == 0
        assert attrs["gpu_proxy.guard_rail.loop_retries"] == 0
        assert attrs["gpu_proxy.guard_rail.dup_tool_call_retries"] == 0
        assert attrs["gpu_proxy.guard_rail.no_final_output_retries"] == 0
        assert attrs["gpu_proxy.guard_rail.invalid_tool_call_retries"] == 0
        assert attrs["gpu_proxy.guard_rail.resumption_hit"] is False
        assert attrs["gpu_proxy.guard_rail.exhausted"] is False
        assert "gpu_proxy.guard_rail.trigger_reasons" not in attrs

    async def test_retry_reason_is_recorded(self, span_exporter: InMemorySpanExporter) -> None:
        """A rejected answer adds its reason to the request."""
        plugin = OpenAIGuardRail({"break_loops": True, "max_retry_attempt": 2})
        upstream = _Upstream(
            sse_content("1", _TELEMETRY_LOOP_BLOCK) + sse_content("1", _TELEMETRY_LOOP_BLOCK) + sse_done(),
            CHAT_WIRE.reply("2", ("content", "recovered")),
        )
        with (
            start_span("gpu_proxy.request", kind=SpanKind.SERVER) as req_span,
            use_request_trace_context("llm", req_span) as request_context,
        ):
            await _drive_result(plugin, upstream.forward, _make_client_response())
            assert request_context.retry_reasons == ["loop_detection"]

        attrs = span_exporter.get_finished_spans()[0].attributes
        assert attrs["gpu_proxy.guard_rail.retries"] == 1
        assert attrs["gpu_proxy.guard_rail.loop_retries"] == 1
        assert attrs["gpu_proxy.guard_rail.trigger_reasons"] == "loop_detection"
        assert attrs["gpu_proxy.guard_rail.exhausted"] is False

    async def test_late_output_of_a_rejected_answer_is_ignored(
        self, span_exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A forward that outlives its cancellation cannot change the final answer."""
        _cap_asyncio_wait_timeout(monkeypatch, _CANCEL_DRAIN_SHORT_TIMEOUT_S)
        plugin = OpenAIGuardRail({"break_loops": True, "max_retry_attempt": 2})
        second_answer_started = asyncio.Event()
        late_output_written = asyncio.Event()

        async def forward(
            _headers: dict[str, str], _body: bytes, _path: str,
            web_request: web.Request, response: AbstractMutatingResponse,
        ) -> bool:
            request_context = get_request_trace_context()
            retry_count = request_context.retry_count
            request_context.record_call_start("llm", "target")
            request_context.record_call_status(retry_count, 200)
            await response.prepare(web_request)
            if retry_count == 0:
                await response.write(sse_content("1", _TELEMETRY_LOOP_BLOCK) + sse_content("1", _TELEMETRY_LOOP_BLOCK))
                try:
                    await second_answer_started.wait()
                except asyncio.CancelledError:
                    await second_answer_started.wait()
                await response.write(sse_event({"model": "stale", "choices": []}) + sse_usage(*_LATE_USAGE))
                request_context.record_call_end(retry_count, "stale error")
                late_output_written.set()
                return False
            second_answer_started.set()
            await late_output_written.wait()
            await response.write(CHAT_WIRE.reply("2", ("content", "recovered")))
            await response.write_eof()
            return True

        with (
            start_span("gpu_proxy.request", kind=SpanKind.SERVER) as req_span,
            use_request_trace_context("llm", req_span) as request_context,
        ):
            request_context.begin_llm_request(LLMRequest("gen_ai.chat", "chat", "requested", None))
            await _drive_result(plugin, forward, _make_client_response())

        attrs = span_exporter.get_finished_spans()[0].attributes
        assert attrs["gpu_proxy.llm.outcome"] == "succeeded"
        assert attrs["gen_ai.usage.is_reported"] is False
        assert attrs["gpu_proxy.llm.is_discarded_usage_estimated"] is True
        assert "gen_ai.response.model" not in attrs

    async def test_exhausted_retry_and_zero_max_retry_semantics(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """Exhausted is True when retries reach max_retry_attempt > 0, and False when max is 0."""
        loop_reply = (
            sse_content("1", _TELEMETRY_LOOP_BLOCK)
            + sse_content("1", _TELEMETRY_LOOP_BLOCK)
            + sse_done()
        )
        exhausted_plugin = OpenAIGuardRail({"break_loops": True, "max_retry_attempt": 1})
        exhausted_upstream = _Upstream(loop_reply, CHAT_WIRE.reply("2", ("content", "final")))
        with (
            start_span("gpu_proxy.request", kind=SpanKind.SERVER) as span_one,
            use_request_trace_context("llm", span_one),
        ):
            await _drive_result(
                exhausted_plugin, exhausted_upstream.forward, _make_client_response()
            )

        zero_max_plugin = OpenAIGuardRail({"break_loops": True, "max_retry_attempt": 0})
        zero_max_upstream = _Upstream(loop_reply)
        with (
            start_span("gpu_proxy.request", kind=SpanKind.SERVER) as span_two,
            use_request_trace_context("llm", span_two),
        ):
            await _drive_result(
                zero_max_plugin, zero_max_upstream.forward, _make_client_response()
            )

        first_attrs, second_attrs = [
            span.attributes for span in span_exporter.get_finished_spans()
        ]
        assert first_attrs["gpu_proxy.guard_rail.retries"] == 1
        assert first_attrs["gpu_proxy.guard_rail.exhausted"] is True
        assert second_attrs["gpu_proxy.guard_rail.retries"] == 0
        assert second_attrs["gpu_proxy.guard_rail.exhausted"] is False

    async def test_resumption_hit_reflects_whether_saved_state_mutated_request(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """resumption_hit is True when missing reasoning is restored from cached state."""
        plugin = OpenAIGuardRail({"break_loops": True, "max_retry_attempt": 1})
        first_upstream = _Upstream(
            sse_reasoning("1", "saved chain of thought")
            + sse_tool_call("call_abc", "search", {"q": "gpu"})
            + sse_finish_reason("1", "tool_calls")
            + sse_done()
        )
        with (
            start_span("gpu_proxy.request", kind=SpanKind.SERVER) as span_one,
            use_request_trace_context("llm", span_one),
        ):
            await _drive_result(
                plugin,
                first_upstream.forward,
                _make_client_response(),
                _request([_user_message("find gpu")]),
            )

        followup_history = [
            _user_message("find gpu"),
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "search", "arguments": '{"q": "gpu"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_abc", "content": "rtx"},
        ]
        second_upstream = _Upstream(CHAT_WIRE.reply("2", ("content", "done")))
        with (
            start_span("gpu_proxy.request", kind=SpanKind.SERVER) as span_two,
            use_request_trace_context("llm", span_two),
        ):
            await _drive_result(
                plugin,
                second_upstream.forward,
                _make_client_response(),
                _request(followup_history),
            )

        first_attrs, second_attrs = [
            span.attributes for span in span_exporter.get_finished_spans()
        ]
        assert first_attrs["gpu_proxy.guard_rail.resumption_hit"] is False
        assert second_attrs["gpu_proxy.guard_rail.resumption_hit"] is True

    async def test_malformed_json_body_does_not_raise_unbound_local_error(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """Malformed JSON raises JSONDecodeError."""
        plugin = OpenAIGuardRail({"break_loops": True})
        upstream = _Upstream(CHAT_WIRE.reply("1", ("content", "never reached")))
        with (
            start_span("gpu_proxy.request", kind=SpanKind.SERVER) as req_span,
            use_request_trace_context("llm", req_span),
        ):
            with pytest.raises(json.JSONDecodeError):
                await plugin.handle_overridden_request(
                    1,
                    {},
                    b"{malformed json",
                    "/v1/chat/completions",
                    _make_web_request(),
                    upstream.forward,
                    _make_client_response(),
                )
        assert [span.name for span in span_exporter.get_finished_spans()] == [
            "gpu_proxy.request"
        ]


_CANCEL_DRAIN_UNWIND_DELAY_S = 0.02
_CANCEL_DRAIN_SHORT_TIMEOUT_S = 0.05
_CANCEL_DRAIN_BOUND_LIMIT_S = 1.0
_CANCEL_DRAIN_HTTP_OK = 200
_CANCEL_DRAIN_SERVED_MODEL = "qwen3-32b-served"


def _cap_asyncio_wait_timeout(
    monkeypatch: pytest.MonkeyPatch,
    max_timeout_s: float,
) -> list[float]:
    """Limit finite timeouts passed to asyncio wait calls and record original values."""
    real_wait = asyncio.wait
    observed_timeouts: list[float] = []

    async def bounded_wait(
        fs: Iterable[asyncio.Task],
        *,
        timeout: float | None = None,
        return_when: str = asyncio.ALL_COMPLETED,
    ) -> tuple[set[asyncio.Task], set[asyncio.Task]]:
        if timeout is not None:
            observed_timeouts.append(timeout)
            timeout = min(timeout, max_timeout_s)
        return await real_wait(fs, timeout=timeout, return_when=return_when)

    monkeypatch.setattr(asyncio, "wait", bounded_wait)
    return observed_timeouts


def _make_notifying_client_response() -> tuple[MagicMock, asyncio.Event]:
    """Create a mock client response and an event set on the first write."""
    first_write = asyncio.Event()
    client_response = _make_client_response()

    async def mark_written(_chunk: bytes) -> None:
        first_write.set()

    client_response.write = AsyncMock(side_effect=mark_written)
    return client_response, first_write


@asynccontextmanager
async def _assert_no_unhandled_loop_exceptions() -> AsyncIterator[None]:
    """Fail if the event loop reports an unhandled task exception."""
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    unhandled_contexts: list[dict] = []

    def record_unhandled(
        _loop: asyncio.AbstractEventLoop, context: dict
    ) -> None:
        unhandled_contexts.append(context)

    loop.set_exception_handler(record_unhandled)
    try:
        yield
        gc.collect()
        await asyncio.sleep(0)
        gc.collect()
        await asyncio.sleep(0)
        assert unhandled_contexts == []
    finally:
        loop.set_exception_handler(previous_handler)


def _make_traced_streaming_forward(
    token_stats: OpenAITokenStats,
    hold_stream: asyncio.Event,
    forward_unwound: asyncio.Event,
) -> _ForwardFn:
    """Build a streaming forward that records token stats and waits to unwind."""

    async def streaming_forward(
        headers: dict[str, str],
        body: bytes,
        path: str,
        web_request: web.Request,
        response: AbstractMutatingResponse,
    ) -> bool:
        request_context = get_request_trace_context()
        await token_stats.on_request(1, dict(headers), body, path)
        request_context.record_call_start("llm", "target")
        try:
            request_context.record_call_status(0, _CANCEL_DRAIN_HTTP_OK)
            response.set_status(_CANCEL_DRAIN_HTTP_OK, "OK")
            await response.prepare(web_request)
            chunk = sse_event(
                {
                    "id": "c1",
                    "model": _CANCEL_DRAIN_SERVED_MODEL,
                    "choices": [{"delta": {"content": "hello"}}],
                }
            )
            mutated = await token_stats.on_response_chunk(
                1, dict(response.headers), chunk, path, _CANCEL_DRAIN_HTTP_OK, False
            )
            await response.write(mutated)
            await hold_stream.wait()
            return True
        finally:
            await asyncio.sleep(_CANCEL_DRAIN_UNWIND_DELAY_S)
            request_context.record_call_end(0, None)
            forward_unwound.set()

    return streaming_forward


class TestGuardRailCancellationDrain:
    """OpenAIGuardRail waits for cancelled forward tasks to unwind before returning."""

    async def test_client_cancellation_drains_forward_and_finalizes_gen_ai_span_first(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """Client cancel waits for forward cleanup so gen_ai ends before request span."""
        guard_rail = OpenAIGuardRail({})
        hold_stream = asyncio.Event()
        forward_unwound = asyncio.Event()
        client_response, first_chunk_relayed = _make_notifying_client_response()
        streaming_forward = _make_traced_streaming_forward(
            OpenAITokenStats({}), hold_stream, forward_unwound
        )

        async def run_request() -> None:
            with (
                start_span("gpu_proxy.request", kind=SpanKind.SERVER) as req_span,
                use_request_trace_context("llm", req_span) as req_context,
            ):
                try:
                    await _drive_result(
                        guard_rail,
                        streaming_forward,
                        client_response,
                        _request([_user_message("hello")]),
                    )
                finally:
                    assert forward_unwound.is_set()
                    assert req_context.response_model == _CANCEL_DRAIN_SERVED_MODEL

        request_task = asyncio.create_task(run_request())
        await asyncio.wait_for(
            first_chunk_relayed.wait(), timeout=_CANCEL_DRAIN_BOUND_LIMIT_S
        )
        request_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request_task

        finished = span_exporter.get_finished_spans()
        assert [span.name for span in finished] == ["gen_ai.chat", "gpu_proxy.request"]
        gen_span, req_span = finished
        assert gen_span.end_time > 0
        assert gen_span.end_time <= req_span.end_time
        assert gen_span.attributes["gen_ai.response.model"] == _CANCEL_DRAIN_SERVED_MODEL
        assert gen_span.attributes["gpu_proxy.llm.outcome"] == "cancelled_client"

    async def test_retry_drains_first_attempt_before_starting_second_attempt(
        self,
    ) -> None:
        """A guard rail retry finishes unwinding attempt zero before starting attempt one."""
        plugin = OpenAIGuardRail({"break_loops": True, "max_retry_attempt": 2})
        event_log: list[str] = []
        attempt_counter = 0
        hold_first_attempt = asyncio.Event()

        async def ordered_forward(
            _headers: dict[str, str],
            _body: bytes,
            _path: str,
            web_request: web.Request,
            response: AbstractMutatingResponse,
        ) -> bool:
            nonlocal attempt_counter
            attempt_index = attempt_counter
            attempt_counter += 1
            event_log.append(f"attempt_{attempt_index}_started")
            try:
                response.set_status(_CANCEL_DRAIN_HTTP_OK, "OK")
                await response.prepare(web_request)
                if attempt_index == 0:
                    await response.write(
                        sse_content("1", _TELEMETRY_LOOP_BLOCK)
                        + sse_content("1", _TELEMETRY_LOOP_BLOCK)
                    )
                    await hold_first_attempt.wait()
                else:
                    await response.write(CHAT_WIRE.reply("2", ("content", "recovered")))
                    await response.write_eof()
                return True
            finally:
                if attempt_index == 0:
                    await asyncio.sleep(_CANCEL_DRAIN_UNWIND_DELAY_S)
                event_log.append(f"attempt_{attempt_index}_unwound")

        written = await _drive(plugin, ordered_forward, _make_client_response())
        assert event_log == [
            "attempt_0_started",
            "attempt_0_unwound",
            "attempt_1_started",
            "attempt_1_unwound",
        ]
        assert extract_sse_field(written).endswith("recovered")

    async def test_retry_retrieves_prior_forward_task_exception(self) -> None:
        """Retrying after a failed forward clears its exception without loop warnings."""
        plugin = OpenAIGuardRail({"break_loops": True, "max_retry_attempt": 2})
        attempt_counter = 0
        failed_before_retry = False

        async def failing_then_recovering_forward(
            _headers: dict[str, str],
            _body: bytes,
            _path: str,
            web_request: web.Request,
            response: AbstractMutatingResponse,
        ) -> bool:
            nonlocal attempt_counter, failed_before_retry
            attempt_index = attempt_counter
            attempt_counter += 1
            response.set_status(_CANCEL_DRAIN_HTTP_OK, "OK")
            await response.prepare(web_request)
            if attempt_index == 0:
                await response.write(
                    sse_content("1", _TELEMETRY_LOOP_BLOCK)
                    + sse_content("1", _TELEMETRY_LOOP_BLOCK)
                )
                failed_before_retry = True
                raise RuntimeError("upstream failed before retry")
            await response.write(CHAT_WIRE.reply("2", ("content", "recovered")))
            await response.write_eof()
            return True

        async with _assert_no_unhandled_loop_exceptions():
            written = await _drive(
                plugin, failing_then_recovering_forward, _make_client_response()
            )
            assert failed_before_retry is True
            assert extract_sse_field(written).endswith("recovered")

    async def test_cancel_retrieves_forward_unwind_exception(self) -> None:
        """Cancelling a forward that fails during cleanup clears its exception without loop warnings."""
        plugin = OpenAIGuardRail({})
        hold_stream = asyncio.Event()
        client_response, first_chunk_relayed = _make_notifying_client_response()

        async def unwind_failing_forward(
            _headers: dict[str, str],
            _body: bytes,
            _path: str,
            web_request: web.Request,
            response: AbstractMutatingResponse,
        ) -> bool:
            response.set_status(_CANCEL_DRAIN_HTTP_OK, "OK")
            await response.prepare(web_request)
            await response.write(sse_content("1", "partial"))
            try:
                await hold_stream.wait()
            finally:
                raise RuntimeError("cleanup exploded")

        async with _assert_no_unhandled_loop_exceptions():
            request_task = asyncio.create_task(
                _drive_result(plugin, unwind_failing_forward, client_response)
            )
            await asyncio.wait_for(
                first_chunk_relayed.wait(), timeout=_CANCEL_DRAIN_BOUND_LIMIT_S
            )
            request_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request_task

    async def test_stalled_forward_cancellation_is_bounded_by_drain_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A forward task that ignores cancellation does not hang guard rail cleanup."""
        observed_timeouts = _cap_asyncio_wait_timeout(
            monkeypatch, _CANCEL_DRAIN_SHORT_TIMEOUT_S
        )
        plugin = OpenAIGuardRail({})
        release_stalled_forward = asyncio.Event()
        stalled_forward_finished = asyncio.Event()
        client_response, first_chunk_relayed = _make_notifying_client_response()

        async def stalled_forward(
            _headers: dict[str, str],
            _body: bytes,
            _path: str,
            web_request: web.Request,
            response: AbstractMutatingResponse,
        ) -> bool:
            try:
                response.set_status(_CANCEL_DRAIN_HTTP_OK, "OK")
                await response.prepare(web_request)
                await response.write(sse_content("1", "hello"))
                try:
                    await release_stalled_forward.wait()
                except asyncio.CancelledError:
                    await release_stalled_forward.wait()
                return True
            finally:
                stalled_forward_finished.set()

        request_task = asyncio.create_task(
            _drive_result(plugin, stalled_forward, client_response)
        )
        try:
            await asyncio.wait_for(
                first_chunk_relayed.wait(), timeout=_CANCEL_DRAIN_BOUND_LIMIT_S
            )
            started = time.monotonic()
            request_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request_task
            elapsed = time.monotonic() - started
            assert elapsed < _CANCEL_DRAIN_BOUND_LIMIT_S
            assert len(observed_timeouts) >= 1
            assert all(timeout > 0 for timeout in observed_timeouts)
        finally:
            release_stalled_forward.set()
            await asyncio.wait_for(
                stalled_forward_finished.wait(), timeout=_CANCEL_DRAIN_BOUND_LIMIT_S
            )
