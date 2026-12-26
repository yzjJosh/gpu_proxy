import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable, Iterable, NamedTuple, Self
from urllib.parse import urlparse

from app.config import ConfigError, ServiceConfig
from app.responses import AbstractMutatingResponse, CaptureResponse, disconnect_client

import aiohttp.web as web
import gpu_proxy_loop_detector
from app.plugins.base import PluginBase
from app.plugins.openai_api_formats.base import (
    ConversationAPIFormat,
    EditableMessageHistory,
    find_api_format_by_exact_path,
    standardize_json_arguments,
)
from app.plugins.openai_api_formats.chat_completions import ChatCompletionsAPIFormat
from app.plugins.openai_api_formats.output_reporter import OutputReporter
from app.plugins.openai_api_formats.responses import ResponsesAPIFormat
from app.plugins.utils import (
    SSEByteDecoder,
    ToolCallExclusion,
    parse_tool_call_exclusions,
)
from app.telemetry.tracing import get_request_trace_context, set_request_span_attributes

_TOOL_CALL_HASH_MIN_LENGTH = 32
_DEFAULT_MIN_LOOP_DISTANCE = 50
_DEDUP_EXCLUSION_EXTRA_KEYS: frozenset[str] = frozenset({"max_dup_exclusion_count"})
_RESUMPTION_LRU_SIZE = 50

_CHAT_API_FORMAT = ChatCompletionsAPIFormat()
_API_FORMATS: tuple[ConversationAPIFormat, ...] = (_CHAT_API_FORMAT, ResponsesAPIFormat())

__all__ = ["OpenAIGuardRail"]

_logger = logging.getLogger(__name__)

_RETRY_LOOP = 1
_RETRY_DUP_TOOL_CALL = 2
_RETRY_NO_FINAL_OUTPUT = 3
_RETRY_INVALID_TOOL_CALL = 4


class _Retry(Exception):
    __slots__ = ("message", "reason")

    def __init__(self, message: str, reason: int = _RETRY_LOOP) -> None:
        self.message = message
        self.reason = reason
        super().__init__(message)


class _Telemetry:
    __slots__ = (
        "generic_loop",
        "duplicate_tool_call",
        "no_final_output",
        "invalid_tool_call",
        "generic_loop_last",
        "duplicate_tool_call_last",
        "no_final_output_last",
        "invalid_tool_call_last",
    )

    def __init__(self) -> None:
        self.generic_loop = 0
        self.duplicate_tool_call = 0
        self.no_final_output = 0
        self.invalid_tool_call = 0
        self.generic_loop_last: float | None = None
        self.duplicate_tool_call_last: float | None = None
        self.no_final_output_last: float | None = None
        self.invalid_tool_call_last: float | None = None

    def record_generic_loop(self) -> None:
        self.generic_loop += 1
        self.generic_loop_last = time.time()

    def record_duplicate_tool_call(self) -> None:
        self.duplicate_tool_call += 1
        self.duplicate_tool_call_last = time.time()

    def record_no_final_output(self) -> None:
        self.no_final_output += 1
        self.no_final_output_last = time.time()

    def record_invalid_tool_call(self) -> None:
        self.invalid_tool_call += 1
        self.invalid_tool_call_last = time.time()

    @property
    def total(self) -> int:
        return (
            self.generic_loop
            + self.duplicate_tool_call
            + self.no_final_output
            + self.invalid_tool_call
        )


class _ResumptionState:
    """Accumulates deltas for the current turn. Saves reasoning, content, and tool calls."""

    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.current_message: dict = {"role": "assistant", "content": ""}
        self._tool_calls: list[dict] = []
        self._current_tool_id: str = ""
        self._current_tc: dict = {}
        self._aliases: dict[str, str] = {}

    def resolve_tool_call_id(self, tc_id: str) -> str:
        """Normalize a client tool call id and map a terminal id to its streamed id."""
        norm_id = _normalize_tc_id(tc_id)
        return self._aliases.get(norm_id, norm_id)

    def find_aliases(self, tc_ids: list[str]) -> list[str]:
        """Return the terminal ids that stand for the given streamed ids."""
        return [alias for alias, tc_id in self._aliases.items() if tc_id in tc_ids]

    def _record_aliases(self, delta: dict) -> None:
        for streamed_id, terminal_id in delta.get("tool_call_id_aliases") or []:
            streamed = _normalize_tc_id(streamed_id)
            terminal = _normalize_tc_id(terminal_id)
            if streamed and terminal and streamed != terminal:
                self._aliases[terminal] = streamed

    @property
    def tool_calls(self) -> dict[str, str]:
        return {
            tc.get("id") or "": ((tc.get("function") or {}).get("name") or "")
            + ((tc.get("function") or {}).get("arguments") or "")
            for tc in self._tool_calls
            + ([self._current_tc] if self._current_tool_id else [])
        }

    def _flush_tool_call(self) -> None:
        if self._current_tool_id:
            self._tool_calls.append(dict(self._current_tc))
            self._current_tool_id = ""
            self._current_tc = {}

    def feed(self, delta: dict) -> None:
        tp = delta.get("type", "")
        if tp == "content":
            self.current_message.setdefault("content", "")
            self.current_message["content"] += delta.get("text", "")
            self._flush_tool_call()
        elif tp == "reasoning":
            self.current_message.setdefault("reasoning_content", "")
            self.current_message["reasoning_content"] += delta.get("text", "")
            self._flush_tool_call()
        elif tp == "tool_call":
            tc_id = _normalize_tc_id(delta.get("tool_call_id", ""))
            func = delta.get("function")
            if tc_id and tc_id != self._current_tool_id and self._current_tool_id:
                self._flush_tool_call()
            if tc_id and tc_id != self._current_tool_id:
                self._current_tool_id = tc_id
                self._current_tc = {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                }
            if self._current_tool_id:
                if func:
                    if "name" in func:
                        self._current_tc["function"]["name"] += func["name"]
                    if "arguments" in func:
                        self._current_tc["function"]["arguments"] += func["arguments"]
        else:
            if tp == "finish_reason":
                self._record_aliases(delta)
            self._flush_tool_call()

    def finalize_turn(self) -> dict:
        """Finalize the current turn, building a complete message dict."""
        self._flush_tool_call()
        msg = dict(self.current_message)
        if self._tool_calls:
            msg["tool_calls"] = list(self._tool_calls)
        self.messages.append(msg)
        self.current_message = {"role": "assistant", "content": ""}
        self._tool_calls = []
        self._current_tool_id = ""
        self._current_tc = {}
        return msg


class _LRUOrderedDict:
    """LRU cache keyed by tool_call_id, valued by _ResumptionState.

    Counts capacity by distinct _ResumptionState objects. Multiple IDs may
    share the same state. The state is evicted as a whole (all its IDs removed).
    """

    def __init__(self) -> None:
        self._states: OrderedDict[_ResumptionState, list[str]] = OrderedDict()
        self._id_to_state: dict[str, _ResumptionState] = {}

    def __setitem__(self, tc_id: str, state: _ResumptionState) -> None:
        if tc_id in self._id_to_state:
            old = self._id_to_state[tc_id]
            if old is state:
                if state in self._states:
                    self._states.move_to_end(state)
                return
            else:
                self.pop(tc_id)
        self._id_to_state[tc_id] = state
        if state in self._states:
            self._states[state].append(tc_id)
            self._states.move_to_end(state)
        else:
            if len(self._states) >= _RESUMPTION_LRU_SIZE:
                self._evict_oldest()
            self._states[state] = [tc_id]

    def pop(self, tc_id: str) -> _ResumptionState | None:
        state = self._id_to_state.pop(tc_id, None)
        if state is not None:
            ids = self._states.pop(state, [])
            for k in ids:
                self._id_to_state.pop(k, None)
        return state

    def len(self) -> int:
        return len(self._states)

    def _evict_oldest(self) -> None:
        if not self._states:
            return
        oldest_state, ids = next(iter(self._states.items()))
        self._states.pop(oldest_state)
        for k in ids:
            self._id_to_state.pop(k, None)

    def __contains__(self, tc_id: str) -> bool:
        return tc_id in self._id_to_state


@dataclass(frozen=True, slots=True)
class _DedupExclusion:
    """One compiled duplicate tool call exclusion with an optional repeat cap."""

    pattern: ToolCallExclusion
    max_dup_exclusion_count: int | None


def _parse_min_loop_distance(config: dict) -> int:
    value = config.get("min_loop_distance", _DEFAULT_MIN_LOOP_DISTANCE)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigError(
            f"OpenAIGuardRail: min_loop_distance must be an integer >= 1, got {value!r}"
        )
    return value


def _parse_max_dup_exclusion_count(entry: dict, index: int) -> int | None:
    if "max_dup_exclusion_count" not in entry:
        return None
    value = entry["max_dup_exclusion_count"]
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigError(
            f"OpenAIGuardRail: tool_call_dedup_exclusions[{index}] "
            f"max_dup_exclusion_count must be an integer >= 1 or null, "
            f"got {value!r}"
        )
    return value


def _parse_dedup_exclusions(raw: list) -> list[_DedupExclusion]:
    patterns = parse_tool_call_exclusions(
        raw,
        "OpenAIGuardRail",
        "tool_call_dedup_exclusions",
        extra_allowed_keys=_DEDUP_EXCLUSION_EXTRA_KEYS,
    )
    return [
        _DedupExclusion(pattern, _parse_max_dup_exclusion_count(entry, index))
        for index, (pattern, entry) in enumerate(zip(patterns, raw))
    ]


def _resolve_dedup_limit(
    name: str,
    standardized_arguments: str,
    exclusions: list[_DedupExclusion],
) -> int | None:
    limit: int | None = None
    matched = False
    for entry in exclusions:
        if not entry.pattern.matches(name, standardized_arguments):
            continue
        matched = True
        if entry.max_dup_exclusion_count is None:
            return None
        if limit is None or entry.max_dup_exclusion_count > limit:
            limit = entry.max_dup_exclusion_count
    return limit if matched else 1


@dataclass(frozen=True, slots=True)
class _ToolCallHash:
    """Hashed representation of one completed tool call."""

    compact_digest: bytes
    extended_hash: str


class _ToolCallHasher:
    """Compute compact and optional extended hashes for completed tool calls."""

    @classmethod
    def hash_tool_call(
        cls,
        name: str,
        standardized_arguments: str,
        *,
        should_extend_hash: bool,
    ) -> _ToolCallHash | None:
        if not name and not standardized_arguments:
            return None
        payload = f"{name}\0{standardized_arguments}".encode()
        compact_digest = hashlib.sha256(payload).digest()
        if not should_extend_hash:
            return _ToolCallHash(compact_digest, "")
        target_length = max(
            len(name) + len(standardized_arguments),
            _TOOL_CALL_HASH_MIN_LENGTH,
        )
        extended_hash = cls._extend_hex_digest(compact_digest.hex(), target_length)
        return _ToolCallHash(compact_digest, extended_hash)

    @staticmethod
    def _extend_hex_digest(hex_digest: str, target_length: int) -> str:
        if len(hex_digest) >= target_length:
            return hex_digest[:target_length]
        result = hex_digest
        counter = 0
        while len(result) < target_length:
            result += hashlib.sha256(
                hex_digest.encode() + str(counter).encode()
            ).hexdigest()
            counter += 1
        return result[:target_length]


class _ToolCallDupDetector:
    """Track approved tool call digests and count trailing consecutive repeats."""

    def __init__(self) -> None:
        self._sequence: list[bytes] = []
        self._positions_by_digest: dict[bytes, list[int]] = {}

    def record(self, digest: bytes) -> None:
        index = len(self._sequence)
        self._sequence.append(digest)
        positions = self._positions_by_digest.get(digest)
        if positions is None:
            self._positions_by_digest[digest] = [index]
        else:
            positions.append(index)

    def count_trailing_repeats_with_next(self, next_digest: bytes) -> int:
        prior_positions = self._positions_by_digest.get(next_digest)
        if not prior_positions:
            return 1
        seq_len = len(self._sequence)
        best_repeats = 1
        for previous_index in reversed(prior_positions):
            block_len = seq_len - previous_index
            if (seq_len + 1) // block_len <= best_repeats:
                break
            repeats = self._count_block_repeats(next_digest, previous_index, block_len)
            if repeats > best_repeats:
                best_repeats = repeats
        return best_repeats

    def _count_block_repeats(
        self, next_digest: bytes, previous_index: int, block_len: int
    ) -> int:
        repeats = 1
        if block_len == 1:
            index = previous_index
            while index >= 0 and self._sequence[index] == next_digest:
                repeats += 1
                index -= 1
            return repeats
        prefix = self._sequence[previous_index + 1 :]
        start = previous_index + 1 - block_len
        while start >= 0:
            if (
                self._sequence[start + block_len - 1] == next_digest
                and self._sequence[start : start + block_len - 1] == prefix
            ):
                repeats += 1
                start -= block_len
            else:
                break
        return repeats


class _StreamLoopDetector:
    """Detect when streamed text enters a repetition loop."""

    def __init__(
        self,
        min_block_size: int = _DEFAULT_MIN_LOOP_DISTANCE,
        native_detector: gpu_proxy_loop_detector.StreamLoopDetector | None = None,
    ) -> None:
        """Create a loop detector.

        Args:
            min_block_size: Shortest block length that counts as a repeat.
            native_detector: Prebuilt detector instance to wrap.
        """
        self._native: gpu_proxy_loop_detector.StreamLoopDetector = (
            native_detector
            if native_detector is not None
            else gpu_proxy_loop_detector.StreamLoopDetector(min_block_size)
        )

    @classmethod
    def from_history(
        cls,
        history: str,
        min_block_size: int = _DEFAULT_MIN_LOOP_DISTANCE,
    ) -> Self:
        """Create a detector primed with the trailing part of history after any prior repeat.

        Args:
            history: Serialized assistant text from earlier turns.
            min_block_size: Shortest block length that counts as a repeat.

        Returns:
            A detector holding the trailing part of history after any prior repeat.
        """
        native = gpu_proxy_loop_detector.StreamLoopDetector.from_history(
            history, min_block_size
        )
        return cls(native_detector=native)

    def feed(self, delta: str) -> bool:
        """Append delta and return True when it closes a repetition loop.

        Args:
            delta: New text chunk from the stream.

        Returns:
            True if a repetition loop is detected, False otherwise.
        """
        return self._native.feed(delta)

    def pop_last(self) -> bool:
        """Undo the most recent feed call.

        Returns:
            True if a feed was undone, False if there was nothing to undo.
        """
        return self._native.pop_last()


def _is_sse_comment(raw_bytes: bytes) -> bool:
    """Return True when raw_bytes contains only SSE comment lines."""
    lines = [line for line in raw_bytes.splitlines() if line]
    return bool(lines) and all(line.startswith(b":") for line in lines)


async def _iter_openai_sse_events(
    chunks: AsyncIterator[bytes],
) -> AsyncIterator[tuple[dict | None, bytes]]:
    """Async iterator that wraps SSEByteDecoder with OpenAI-specific parsing.

    Yields (parsed_json | None, raw_bytes) for each complete SSE event.
    Handles [DONE] sentinel, JSON parsing, and invalid SSE passthrough.
    """
    decoder = SSEByteDecoder()

    def _process_event(data: str, raw_lines: list[bytes]) -> tuple | None:
        if data == "[DONE]":
            _logger.debug("[OpenAIGuardRail] [DONE] sentinel received, skipping")
            return None
        raw_event = b"".join(raw_lines) + b"\n"
        parsed_json = None
        if data:
            try:
                parsed_json = json.loads(data)
            except json.JSONDecodeError:
                _logger.debug(
                    "[OpenAIGuardRail] Invalid JSON in SSE data, treating as passthrough"
                )
        return (parsed_json, raw_event)

    async for chunk in chunks:
        events = decoder.feed(chunk)
        for _event_type, data, _event_id, raw_lines in events:
            result = _process_event(data, raw_lines)
            if result is not None:
                yield result

    events, leftover = decoder.close()
    for _event_type, data, _event_id, raw_lines in events:
        result = _process_event(data, raw_lines)
        if result is not None:
            yield result

    if leftover:
        _logger.debug("[OpenAIGuardRail] SSE decoder leftover: %d bytes", len(leftover))
        yield (None, leftover)


def _decode_request_body(body: bytes) -> dict | None:
    """Parse a request body as a JSON object, or None if it is not one."""
    try:
        data = json.loads(body)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    return data


def _encode_request_body(
    headers: dict[str, str], data: dict
) -> tuple[dict[str, str], bytes]:
    """Re-encode a request body, refreshing Content-Length to match."""
    modified_body = json.dumps(data).encode()
    modified_headers = dict(headers)
    modified_headers["Content-Length"] = str(len(modified_body))
    return modified_headers, modified_body


def _decode_editable_message_history(
    body: bytes, api_format: ConversationAPIFormat
) -> tuple[dict, EditableMessageHistory] | None:
    """Parse a request body and its editable message history, or None if absent."""
    data = _decode_request_body(body)
    if data is None:
        return None
    message_history = api_format.extract_message_history(data)
    if message_history is None:
        return None
    return data, message_history


def _read_request_history[V](data: dict[str, V], api_format: ConversationAPIFormat) -> list | V | None:
    """Read the message history a request carries, as chat messages when usable."""
    message_history = api_format.extract_message_history(data)
    if message_history is not None:
        return message_history.messages
    return api_format.get_raw_history_field(data)


def _normalize_tc_id(tc_id: str) -> str:
    """Normalize tool_call_id by stripping all non-alphanumeric characters.

    Upstream may send 'chatcmpl-tool-80e8d1086d9678d1' while client sends
    'chatcmpltool80e8d1086d9678d1'. Both normalize to 'chatcmpltool80e8d1086d9678d1'.
    """
    return "".join(c for c in tc_id if c.isalnum())


class _AsyncBytesStream:
    """Wrap raw bytes as an async iterable of chunks for SSE parsing."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._sent = False

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self

    async def __anext__(self) -> bytes:
        if self._sent:
            raise StopAsyncIteration
        self._sent = True
        return self._data


@dataclass(frozen=True, slots=True)
class _SerializedDelta:
    """One flushed stream item ready for guardrail checks."""

    serialized_text: str
    delta: dict
    raw_bytes: bytes
    is_tool_call: bool = False
    tool_call_digest: bytes | None = None
    standardized_arguments: str = ""


@dataclass(frozen=True, slots=True)
class _StandardizedToolCall:
    """One tool call with standardized arguments."""

    name: str
    arguments: str


def _extract_post_user_assistant_messages(messages: list[dict]) -> list[dict]:
    start = 0
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            start = i + 1
            break
    return [message for message in messages[start:] if message.get("role") == "assistant"]


def _iter_standardized_tool_calls(message: dict) -> Iterable[_StandardizedToolCall]:
    for tc in message.get("tool_calls") or []:
        func = tc.get("function") or {}
        name = func.get("name") or ""
        raw_arguments = func.get("arguments") or ""
        if not name and not raw_arguments:
            continue
        yield _StandardizedToolCall(name, standardize_json_arguments(raw_arguments))


class _DeltaSerializer:
    """Buffers tool calls, frames sections, and hashes completed tool calls."""

    def __init__(
        self,
        *,
        should_extend_hash: bool = True,
        should_hash_tool_calls: bool = True,
    ) -> None:
        self._should_extend_hash = should_extend_hash
        self._should_hash_tool_calls = should_hash_tool_calls
        self._last_separator: str | None = None
        self._current_tool_call_id: str = ""
        self._has_pending_tool_call: bool = False
        self._pending_tool_call_bytes: bytearray = bytearray()
        self._pending_tool_call_delta: dict = {"type": "tool_call"}
        self._results: deque[_SerializedDelta] = deque()
        self._on_data: Callable[[_SerializedDelta], None] | None = None

    def _accumulate_tool_call_delta(self, delta: dict) -> None:
        tc_id = delta.get("tool_call_id", "")
        text = delta.get("text", "")
        func = delta.get("function")
        if tc_id:
            self._pending_tool_call_delta.setdefault("tool_call_id", tc_id)
        self._pending_tool_call_delta.setdefault("text", "")
        self._pending_tool_call_delta["text"] += text
        if func:
            self._pending_tool_call_delta.setdefault(
                "function", {"name": "", "arguments": ""}
            )
            if "name" in func:
                self._pending_tool_call_delta["function"]["name"] += func["name"]
            if "arguments" in func:
                self._pending_tool_call_delta["function"]["arguments"] += func[
                    "arguments"
                ]

    def _append_hashed_tool_call(
        self,
        name: str,
        standardized_arguments: str,
        delta: dict,
        raw_bytes: bytes,
    ) -> None:
        hashed = _ToolCallHasher.hash_tool_call(
            name,
            standardized_arguments,
            should_extend_hash=self._should_extend_hash,
        )
        if hashed is None:
            return
        serialized_text = (
            "[tool_call]" + hashed.extended_hash if self._should_extend_hash else ""
        )
        self._results.append(
            _SerializedDelta(
                serialized_text,
                delta,
                raw_bytes,
                is_tool_call=True,
                tool_call_digest=hashed.compact_digest,
                standardized_arguments=standardized_arguments,
            )
        )
        self._last_separator = "[tool_call]"

    def _flush_pending_tool_call(self) -> None:
        if not self._has_pending_tool_call:
            return
        delta = self._pending_tool_call_delta
        raw_bytes = bytes(self._pending_tool_call_bytes)
        self._has_pending_tool_call = False
        self._pending_tool_call_bytes.clear()
        self._pending_tool_call_delta = {"type": "tool_call"}
        func = delta.get("function") or {}
        name = func.get("name") or ""
        raw_arguments = func.get("arguments") or ""
        if not name and not raw_arguments:
            if raw_bytes:
                self._results.append(_SerializedDelta("", {}, raw_bytes))
            return
        if not self._should_hash_tool_calls:
            self._results.append(
                _SerializedDelta("", delta, raw_bytes, is_tool_call=True)
            )
            return
        standardized_arguments = standardize_json_arguments(raw_arguments)
        self._append_hashed_tool_call(name, standardized_arguments, delta, raw_bytes)

    def feed(self, delta: dict, raw_bytes: bytes = b"") -> None:
        text = delta.get("text", "")
        tp = delta.get("type", "")
        if tp == "tool_call":
            incoming_id = delta.get("tool_call_id", "")
            if (
                self._has_pending_tool_call
                and incoming_id
                and incoming_id != self._current_tool_call_id
            ):
                self._flush_pending_tool_call()
            if incoming_id:
                self._current_tool_call_id = incoming_id
            self._has_pending_tool_call = True
            self._accumulate_tool_call_delta(delta)
            self._pending_tool_call_bytes.extend(raw_bytes)
        else:
            if self._has_pending_tool_call:
                self._flush_pending_tool_call()
                self._current_tool_call_id = ""
            if tp in ("content", "reasoning"):
                separator = f"[{tp}]"
                if self._last_separator != separator:
                    self._results.append(
                        _SerializedDelta(f"{separator}{text}", delta, raw_bytes)
                    )
                else:
                    self._results.append(_SerializedDelta(text, delta, raw_bytes))
                self._last_separator = separator
            else:
                self._results.append(_SerializedDelta(text, delta, raw_bytes))
        self._flush()

    def feed_complete_tool_call(
        self, name: str, standardized_arguments: str
    ) -> None:
        self._flush_pending_tool_call()
        self._current_tool_call_id = ""
        self._append_hashed_tool_call(
            name, standardized_arguments, {"type": "tool_call"}, b""
        )
        self._flush()

    def feed_passthrough(self, raw_bytes: bytes) -> None:
        if self._has_pending_tool_call:
            self._pending_tool_call_bytes.extend(raw_bytes)
            return
        self._results.append(_SerializedDelta("", {}, raw_bytes))
        self._flush()

    def discard_pending_tool_call(self) -> None:
        self._current_tool_call_id = ""
        self._has_pending_tool_call = False
        self._pending_tool_call_bytes.clear()
        self._pending_tool_call_delta = {"type": "tool_call"}
        self._results.clear()

    def poll(self) -> list[_SerializedDelta]:
        result: list[_SerializedDelta] = []
        size = len(self._results)
        for _i in range(size):
            result.append(self._results.popleft())
        return result

    def finalize(self) -> Self:
        self.feed({})
        return self

    def set_data_callback(self, callback: Callable[[_SerializedDelta], None]) -> None:
        self._on_data = callback
        self._flush()

    def _flush(self) -> None:
        if self._on_data:
            for item in self.poll():
                self._on_data(item)


class _Session:
    """Holds per-request state for the guard rail override path."""

    def __init__(
        self,
        is_stream: bool,
        max_retries: int,
        break_loops: bool,
        min_loop_distance: int,
        force_final_output: bool,
        dedup_tool_calls: bool,
        validate_tool_calls: bool,
        response: AbstractMutatingResponse,
        web_request: web.Request,
        api_format: ConversationAPIFormat,
        messages: list[dict] | None = None,
        resumption_state: _ResumptionState | None = None,
        dedup_exclusions: list[_DedupExclusion] | None = None,
    ) -> None:
        self.is_stream = is_stream
        self.api_format = api_format
        self._retry_stream_combiner = api_format.create_retry_stream_combiner()
        self.max_retries = max_retries
        self.break_loops = break_loops
        self.min_loop_distance = min_loop_distance
        self.force_final_output = force_final_output
        self.dedup_tool_calls = dedup_tool_calls
        self.validate_tool_calls = validate_tool_calls
        self.response = response
        self.web_request = web_request
        self.retries = 0
        self.approved_buffer = bytearray()
        self._resumption_state: _ResumptionState = (
            resumption_state if resumption_state is not None else _ResumptionState()
        )
        self._dedup_exclusions: list[_DedupExclusion] = dedup_exclusions or []
        self.is_ok = self.is_answer_cut_off = False
        self.prepared = False
        self._upstream_streaming = False
        self._has_finish_reason = False
        self._loop_detector = _StreamLoopDetector(min_block_size=self.min_loop_distance)
        self._tool_call_dup_detector = _ToolCallDupDetector()
        self._delta_serializer = _DeltaSerializer(
            should_extend_hash=self.break_loops,
            should_hash_tool_calls=self.break_loops or self.dedup_tool_calls,
        )
        if messages and (break_loops or dedup_tool_calls):
            self._prime_history(messages)
        self._delta_serializer.set_data_callback(self._on_serialized_data)

    def _prime_history(self, messages: list[dict]) -> None:
        assistant_messages = _extract_post_user_assistant_messages(messages)
        if self.break_loops:
            self._prime_history_with_serializer(assistant_messages)
        elif self.dedup_tool_calls:
            self._prime_tool_call_history_directly(assistant_messages)

    def _prime_history_with_serializer(self, assistant_messages: list[dict]) -> None:
        for message in assistant_messages:
            for key in ("reasoning_content", "content"):
                text = message.get(key)
                if text:
                    tp = "reasoning" if key == "reasoning_content" else "content"
                    self._delta_serializer.feed({"type": tp, "text": text})
            for tool_call in _iter_standardized_tool_calls(message):
                self._delta_serializer.feed_complete_tool_call(
                    tool_call.name, tool_call.arguments
                )
        items = self._delta_serializer.finalize().poll()
        chat_history = "".join(item.serialized_text for item in items)
        self._init_loop_history(chat_history)
        if self.dedup_tool_calls:
            for item in items:
                if item.tool_call_digest is not None:
                    self._tool_call_dup_detector.record(item.tool_call_digest)

    def _prime_tool_call_history_directly(
        self, assistant_messages: list[dict]
    ) -> None:
        for message in assistant_messages:
            for tool_call in _iter_standardized_tool_calls(message):
                hashed = _ToolCallHasher.hash_tool_call(
                    tool_call.name, tool_call.arguments, should_extend_hash=False
                )
                if hashed is not None:
                    self._tool_call_dup_detector.record(hashed.compact_digest)

    def _init_loop_history(self, chat_history: str) -> None:
        """Record the trailing part of history after any prior repeat in the loop detector.

        Args:
            chat_history: Serialized assistant text from earlier turns.
        """
        if not chat_history:
            return
        self._loop_detector = _StreamLoopDetector.from_history(
            chat_history, min_block_size=self.min_loop_distance
        )

    @staticmethod
    def _build_tool_call_hint(tc_text: str) -> str:
        truncated = (tc_text[:50] + "...") if tc_text and len(tc_text) > 50 else tc_text
        if truncated:
            return f" The tool call was: {truncated}."
        return ""

    def resumption_state(self) -> _ResumptionState:
        """Get the session-level resumption state."""
        return self._resumption_state

    def _validate_and_record_tool_call(self, item: _SerializedDelta) -> None:
        delta = item.delta
        tc_text = delta.get("text", "")
        tc_hint = self._build_tool_call_hint(tc_text)
        arguments = (delta.get("function") or {}).get("arguments") or ""
        name = (delta.get("function") or {}).get("name") or ""
        if self.validate_tool_calls and arguments:
            try:
                json.loads(arguments)
            except (json.JSONDecodeError, ValueError):
                raise _Retry(
                    "SYSTEM [EXTREMELY IMPORTANT DO NOT IGNORE]: Your last response "
                    "was interrupted because a tool call had invalid JSON arguments. "
                    f"Always use valid JSON for tool call arguments.{tc_hint}",
                    _RETRY_INVALID_TOOL_CALL,
                )
        if self.dedup_tool_calls and item.tool_call_digest is not None:
            limit = _resolve_dedup_limit(
                name, item.standardized_arguments, self._dedup_exclusions
            )
            if (
                limit is not None
                and self._tool_call_dup_detector.count_trailing_repeats_with_next(
                    item.tool_call_digest
                )
                > limit
            ):
                raise _Retry(
                    "SYSTEM [EXTREMELY IMPORTANT DO NOT IGNORE]: Your last response "
                    "was interrupted because you are repeating the same tool call you "
                    f"already made or duplicate the same tool call multiple times in your response.{tc_hint} "
                    "If you want to edit a file, the edit is probably already applied — read it to confirm first. "
                    "If you want to read a file, you already read it previously and the result is in your context — refer to it. "
                    "If you want to execute a command, the command is already executed — refer to your previous context for the result.",
                    _RETRY_DUP_TOOL_CALL,
                )
            self._tool_call_dup_detector.record(item.tool_call_digest)

    def _on_serialized_data(self, item: _SerializedDelta) -> None:
        """Handle serialized data."""
        serialized_str = item.serialized_text
        delta = item.delta
        raw_bytes = item.raw_bytes
        if self.retries < self.max_retries:
            loop_detected = False
            try:
                # Loop detection
                if self.break_loops and self._loop_detector.feed(serialized_str):
                    loop_detected = True
                    raise _Retry(
                        "SYSTEM [EXTREMELY IMPORTANT DO NOT IGNORE]: Your last response "
                        "was interrupted because it entered a repetition loop. Stop repeating "
                        "the same content and continue with new, different content to address "
                        "the user's request.",
                        _RETRY_LOOP,
                    )
                if item.is_tool_call:
                    self._validate_and_record_tool_call(item)
                # Finish reason check
                if self.force_final_output:
                    system_prompt_for_content_retry = (
                        "SYSTEM [EXTREMELY IMPORTANT DO NOT IGNORE]: Your last response "
                        "did not contain any text output. Generate a final response in the "
                        "content field to address the user's request."
                    )
                    if delta.get("type", "") == "finish_reason":
                        reason = delta.get("text", "")
                        if (
                            reason == "tool_calls"
                            and not self._resumption_state.tool_calls
                        ):
                            raise _Retry(
                                "SYSTEM [EXTREMELY IMPORTANT DO NOT IGNORE]: Your last response "
                                "has finish_reason set to tool_calls but didn't include any tool calls. "
                                "Either generate a proper tool call to address the user's request, or"
                                "generate a final response in the content field and finish with reason stop.",
                                _RETRY_NO_FINAL_OUTPUT,
                            )
                        elif (
                            reason == "stop"
                            and not self._resumption_state.current_message.get(
                                "content"
                            )
                            and not self._resumption_state.tool_calls
                        ):
                            raise _Retry(
                                system_prompt_for_content_retry,
                                _RETRY_NO_FINAL_OUTPUT,
                            )
                        else:
                            self._has_finish_reason = True
                    elif (
                        not self._upstream_streaming
                        and not delta
                        and not self._has_finish_reason
                        and not self._resumption_state.tool_calls
                        and not self._resumption_state.current_message.get("content")
                    ):
                        # Stream already finished and received EOF. Must has either tool_call or content. This check is needed in case finish_reason is missing.
                        raise _Retry(
                            system_prompt_for_content_retry,
                            _RETRY_NO_FINAL_OUTPUT,
                        )
            except:
                if loop_detected:
                    self._loop_detector.pop_last()
                raise

        self._resumption_state.feed(delta)
        self._approve(raw_bytes)

    def _approve(self, raw_bytes: bytes) -> None:
        self.approved_buffer.extend(self._retry_stream_combiner.feed_approved_bytes(raw_bytes))

    def on_retry(self) -> None:
        """Mark that the current attempt is being retried."""
        self._delta_serializer.discard_pending_tool_call()
        self._retry_stream_combiner.begin_retry()

    async def on_prepared(
        self, status_code: int, reason: str, hdrs: dict[str, str]
    ) -> None:
        if not self.prepared:
            await self._on_first_prepared(status_code, reason, hdrs)
        self._upstream_streaming = True

    async def _on_first_prepared(
        self, status_code: int, reason: str, hdrs: dict[str, str]
    ) -> None:
        if self.prepared:
            return
        self.prepared = True
        self.is_ok = status_code == 200
        self.response.set_status(status_code, reason)
        self.response.headers.update(hdrs)
        if self.is_ok and not self.is_stream:
            self.response.headers["Content-Type"] = "application/json"
        await self.response.prepare(self.web_request)

    async def on_delta(
        self, updates: list[dict], raw_bytes_owner_index: int | None, raw_bytes: bytes
    ) -> None:
        """Check the updates of one stream event and send what is approved.

        Args:
            updates: The updates of the event, in validation order.
            raw_bytes_owner_index: The index of the update that carries the event's bytes.
            raw_bytes: The event's bytes.
        """
        if not self.prepared:
            return

        if not self.is_ok or _is_sse_comment(raw_bytes):
            self._approve(raw_bytes)
        elif not updates:
            if self._upstream_streaming:
                self._delta_serializer.feed_passthrough(raw_bytes)
            else:
                self._delta_serializer.feed({}, raw_bytes)
        else:
            for index, update in enumerate(updates):
                self._delta_serializer.feed(update, raw_bytes if index == raw_bytes_owner_index else b"")

        # Immediately approved buffer in stream mode
        if self.is_stream:
            await self.response.write(bytes(self.approved_buffer))
            self.approved_buffer.clear()

    async def on_finish(self) -> None:
        self._upstream_streaming = False
        if self.prepared:
            # An empty event marks the end of the stream.
            await self.on_delta([], None, b"")

    async def flush(self) -> None:
        """Flush remaining approved buffer to the response and close."""
        if not self.prepared:
            return
        self.approved_buffer.extend(self._retry_stream_combiner.flush_closing_events())
        if self.approved_buffer:
            approved_bytes = bytes(self.approved_buffer)
            if self.is_stream:
                _logger.debug(
                    "[OpenAIGuardRail] Flushing %d streaming bytes", len(approved_bytes)
                )
                await self.response.write(approved_bytes)
            else:
                json_response = await self._assemble_non_streaming(approved_bytes)
                if json_response is not None:
                    _logger.debug(
                        "[OpenAIGuardRail] Assembled non-streaming JSON, %d bytes",
                        len(json_response),
                    )
                    await self.response.write(json_response)
                else:
                    _logger.debug(
                        "[OpenAIGuardRail] Non-streaming pass-through, %d bytes",
                        len(approved_bytes),
                    )
                    await self.response.write(approved_bytes)
        await self.response.write_eof()
        self._resumption_state.finalize_turn()

    async def _assemble_non_streaming(self, raw_bytes: bytes) -> bytes | None:
        """Assemble a complete OpenAI JSON response from accumulated SSE events."""
        events: list[dict] = []
        async for parsed_json, _ in _iter_openai_sse_events(
            _AsyncBytesStream(raw_bytes)
        ):
            if parsed_json is not None:
                events.append(parsed_json)
        if not events:
            _logger.debug(
                "[OpenAIGuardRail] No SSE events in non-streaming response, passing through raw bytes"
            )
            return None
        _logger.debug(
            "[OpenAIGuardRail] Assembling non-streaming response from %d events",
            len(events),
        )
        return self.api_format.assemble_non_streaming_response(events)


# The plugin manager loads this module with spec.loader.exec_module and finds the
# class by name from config, so no production file imports it.
# lint-skip: coding.exported-api-unused
class OpenAIGuardRail(PluginBase):
    """Intercept OpenAI completions responses, buffer, validate, and flush approved content.

    V1: validate_batch approves all content. Override validate_batch() for actual validation.
    """

    def __init__(
        self, config: dict, service_config: ServiceConfig | None = None
    ) -> None:
        super().__init__(config, service_config)
        self._resumption_state: _LRUOrderedDict = _LRUOrderedDict()
        self._telemetry: _Telemetry = _Telemetry()
        self._min_loop_distance: int = _parse_min_loop_distance(config)
        self._dedup_exclusions: list[_DedupExclusion] = _parse_dedup_exclusions(
            config.get("tool_call_dedup_exclusions", [])
        )
        self._ui_publish: Callable[[str, str], None] | None = None
        self._ui_refresh_task: asyncio.Task[None] | None = None

    def _pop_resumption_state(
        self, messages: list[dict] | None
    ) -> _ResumptionState | None:
        if not messages:
            return None
        for m in messages:
            if m.get("role") == "tool":
                tc_id = m.get("tool_call_id", "")
                norm_id = _normalize_tc_id(tc_id)
                if norm_id and norm_id in self._resumption_state:
                    state = self._resumption_state.pop(norm_id)
                    _logger.debug(
                        "[OpenAIGuardRail] Popped resumption state for tc_id=%s, messages=%d, current_tool_calls=%d, lru_size=%d",
                        tc_id,
                        len(state.messages),
                        len(state.tool_calls),
                        self._resumption_state.len(),
                    )
                    return state
        _logger.debug(
            "[OpenAIGuardRail] No resumption state found for request: %d tool_call_ids in request, lru_size=%d",
            sum(1 for m in messages if m.get("role") == "tool"),
            self._resumption_state.len(),
        )
        return None

    def _push_resumption_state(self, state: _ResumptionState) -> None:
        tc_ids = (
            [
                _normalize_tc_id(tc.get("id") or "")
                for tc in state.messages[-1].get("tool_calls") or []
            ]
            if state.messages
            else []
        )
        if tc_ids:
            for tc_id in tc_ids + state.find_aliases(tc_ids):
                self._resumption_state[tc_id] = state
            _logger.debug(
                "[OpenAIGuardRail] Saving resumption state for %d tool_calls, lru_size=%d",
                len(tc_ids),
                self._resumption_state.len(),
            )
        else:
            _logger.debug(
                "[OpenAIGuardRail] No tool_calls in resumption state, not saving"
            )

    def init_ui(self, publish: Callable[[str, str], None]) -> None:
        """Initialize the UI publish callback.

        Args:
            publish: A callable that accepts (title: str, html: str)
                and publishes the HTML fragment to the UI.
        """
        self._ui_publish = publish

    async def _ui_refresh_loop(self) -> None:
        while True:
            await asyncio.sleep(60)
            self._publish_ui()

    def _relative_time(self, ts: float | None) -> str:
        if ts is None:
            return "\u2014"
        diff = time.time() - ts
        if diff < 60:
            return "just now"
        elif diff < 3600:
            return f"{int(diff // 60)} min ago"
        elif diff < 86400:
            return f"{int(diff // 3600)} hr ago"
        else:
            return f"{int(diff // 86400)} days ago"

    def _publish_ui(self) -> None:
        if self._ui_publish is None:
            return
        if self._ui_refresh_task is None:
            self._ui_refresh_task = asyncio.create_task(self._ui_refresh_loop())
        html = ""
        if self.config.get("break_loops"):
            html += '<div style="background:#fff3cd;border-left:3px solid #ffc107;'
            html += (
                'padding:6px 10px;border-radius:0 4px 4px 0;width:120px;margin:4px;">'
            )
            html += '<div style="font-size:11px;color:#856404;font-weight:600;">Generic Loop</div>'
            html += f'<div style="font-size:18px;font-weight:700;color:#856404;">{self._telemetry.generic_loop}</div>'
            html += f'<div style="font-size:10px;color:#999;">Last: {self._relative_time(self._telemetry.generic_loop_last)}</div>'
            html += "</div>"
        if self.config.get("dedup_tool_calls"):
            html += '<div style="background:#f8d7da;border-left:3px solid #dc3545;'
            html += (
                'padding:6px 10px;border-radius:0 4px 4px 0;width:120px;margin:4px;">'
            )
            html += '<div style="font-size:11px;color:#721c24;font-weight:600;">Duplicate Tool Call</div>'
            html += f'<div style="font-size:18px;font-weight:700;color:#721c24;">{self._telemetry.duplicate_tool_call}</div>'
            html += f'<div style="font-size:10px;color:#999;">Last: {self._relative_time(self._telemetry.duplicate_tool_call_last)}</div>'
            html += "</div>"
        if self.config.get("force_final_output"):
            html += '<div style="background:#d1ecf1;border-left:3px solid #17a2b8;'
            html += (
                'padding:6px 10px;border-radius:0 4px 4px 0;width:120px;margin:4px;">'
            )
            html += '<div style="font-size:11px;color:#0c5460;font-weight:600;">No Final Output</div>'
            html += f'<div style="font-size:18px;font-weight:700;color:#0c5460;">{self._telemetry.no_final_output}</div>'
            html += f'<div style="font-size:10px;color:#999;">Last: {self._relative_time(self._telemetry.no_final_output_last)}</div>'
            html += "</div>"
        if self.config.get("validate_tool_calls"):
            html += '<div style="background:#f5c6cb;border-left:3px solid #e83e8c;'
            html += (
                'padding:6px 10px;border-radius:0 4px 4px 0;width:120px;margin:4px;">'
            )
            html += '<div style="font-size:11px;color:#721c24;font-weight:600;">Invalid Tool Call</div>'
            html += f'<div style="font-size:18px;font-weight:700;color:#721c24;">{self._telemetry.invalid_tool_call}</div>'
            html += f'<div style="font-size:10px;color:#999;">Last: {self._relative_time(self._telemetry.invalid_tool_call_last)}</div>'
            html += "</div>"
        if html:
            html += '<div style="background:#e2e3e5;border-left:3px solid #6c757d;'
            html += (
                'padding:6px 10px;border-radius:0 4px 4px 0;width:120px;margin:4px;">'
            )
            html += (
                '<div style="font-size:11px;color:#383d41;font-weight:600;">Total</div>'
            )
            html += f'<div style="font-size:18px;font-weight:700;color:#383d41;">{self._telemetry.total}</div>'
            html += '<div style="font-size:10px;color:#999;">Since start</div>'
            html += "</div>"
            self._ui_publish("Guardrail Telemetry", html)

    def name(self) -> str:
        """Return the plugin name from config, defaulting to 'openai_guard_rail'.

        Returns:
            The plugin identifier string.
        """
        return self.config.get("name", "openai_guard_rail")

    def overridden_paths(self) -> list[str]:
        """Return the list of API paths this plugin intercepts.

        Returns:
            List of path strings that trigger interception.
        """
        return [api_format.endpoint_path for api_format in _API_FORMATS]

    def _select_api_format(self, path: str) -> ConversationAPIFormat:
        """Pick the API format of an intercepted path, chat unless it is another known one."""
        return find_api_format_by_exact_path(_API_FORMATS, urlparse(path).path) or _CHAT_API_FORMAT

    def _is_streaming_request(self, body: bytes) -> bool:
        """Check if the original request asked for streaming."""
        try:
            return json.loads(body).get("stream", False) is True
        except Exception:
            return False

    def _force_stream(
        self, headers: dict[str, str], body: bytes, api_format: ConversationAPIFormat
    ) -> tuple[dict[str, str], bytes]:
        """Ask the upstream to stream its reply."""
        data = _decode_request_body(body)
        if data is None:
            return headers, body
        api_format.enable_streaming(data)
        return _encode_request_body(headers, data)

    def _append_msg(
        self,
        headers: dict[str, str],
        body: bytes,
        messages: list[dict],
        api_format: ConversationAPIFormat,
    ) -> tuple[dict[str, str], bytes]:
        """Append messages to request body for retry."""
        decoded = _decode_editable_message_history(body, api_format)
        if decoded is None:
            return headers, body
        data, message_history = decoded
        message_history.messages.extend(messages)
        message_history.apply_to_request()
        return _encode_request_body(headers, data)

    class _ResumedRequest(NamedTuple):
        headers: dict[str, str]
        body: bytes
        is_resumed: bool

    def _resume_states(
        self,
        headers: dict[str, str],
        body: bytes,
        resumption_state: _ResumptionState | None,
        api_format: ConversationAPIFormat,
    ) -> _ResumedRequest:
        """Recover reasoning and insert missing assistant messages from resumption state."""
        if not resumption_state or not resumption_state.messages:
            return self._ResumedRequest(headers, body, False)
        decoded = _decode_editable_message_history(body, api_format)
        if decoded is None:
            return self._ResumedRequest(headers, body, False)
        data, message_history = decoded
        msgs = message_history.messages
        _logger.debug(
            "[OpenAIGuardRail] _resume_states: %d msgs in request, %d saved messages in resumption state",
            len(msgs),
            len(resumption_state.messages),
        )
        is_resumed = False
        saved_by_tc = {}
        for saved in resumption_state.messages:
            for tc in saved.get("tool_calls") or []:
                tc_id = _normalize_tc_id(tc.get("id") or "")
                if tc_id:
                    saved_by_tc[tc_id] = saved
        _logger.debug(
            "[OpenAIGuardRail] _resume_states saved_by_tc keys: %s",
            list(saved_by_tc.keys()),
        )
        tc_ids_inserted = set()
        insertions = []
        existing_tc = set()
        client_ids: dict[str, str] = {}
        for i, m in enumerate(msgs):
            if m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    tc_id = resumption_state.resolve_tool_call_id(tc.get("id") or "")
                    if tc_id:
                        existing_tc.add(tc_id)
            if m.get("role") == "tool":
                tc_id = resumption_state.resolve_tool_call_id(m.get("tool_call_id", ""))
                client_ids.setdefault(tc_id, _normalize_tc_id(m.get("tool_call_id", "")))
                if (
                    tc_id
                    and tc_id in saved_by_tc
                    and tc_id not in tc_ids_inserted
                    and tc_id not in existing_tc
                ):
                    saved = saved_by_tc[tc_id]
                    insertions.append((i, saved))
                    tc_ids_inserted.add(tc_id)
                    _logger.debug(
                        "[OpenAIGuardRail] Inserting saved assistant message before tool msg[%d] for tc_id=%s",
                        i,
                        tc_id,
                    )
                    is_resumed = True
        if insertions:
            for idx, saved in reversed(insertions):
                msg_to_insert = {k: v for k, v in saved.items() if k != "tool_call_ids"}
                if "tool_calls" in msg_to_insert:
                    msg_to_insert["tool_calls"] = [
                        {**tc, "id": client_ids.get(tc.get("id") or "", tc.get("id"))}
                        for tc in msg_to_insert["tool_calls"]
                    ]
                msgs.insert(idx, msg_to_insert)
                _logger.debug("[OpenAIGuardRail] Inserted message: %s", msg_to_insert)
        j = len(resumption_state.messages) - 1
        for i in range(len(msgs) - 1, -1, -1):
            if j < 0:
                break
            if msgs[i].get("role") == "assistant":
                saved = resumption_state.messages[j]
                saved_tc_ids = set(
                    _normalize_tc_id(tc.get("id") or "")
                    for tc in saved.get("tool_calls") or []
                )
                msg_tc_ids = set(
                    resumption_state.resolve_tool_call_id(tc.get("id") or "")
                    for tc in msgs[i].get("tool_calls") or []
                )
                if saved_tc_ids and msg_tc_ids == saved_tc_ids:
                    saved_reasoning = saved.get("reasoning_content", "")
                    if saved_reasoning and not msgs[i].get("reasoning_content"):
                        _logger.debug(
                            "[OpenAIGuardRail] Resumed %d chars reasoning from resumption state",
                            len(saved_reasoning),
                        )
                        msgs[i]["reasoning_content"] = saved_reasoning
                        is_resumed = True
                    j -= 1
        if not is_resumed:
            return self._ResumedRequest(headers, body, False)
        message_history.apply_to_request()
        new_headers, new_body = _encode_request_body(headers, data)
        return self._ResumedRequest(new_headers, new_body, True)

    @staticmethod
    def _get_retry_reason_name(reason: int) -> str:
        return {
            _RETRY_LOOP: "loop_detection",
            _RETRY_DUP_TOOL_CALL: "dup_tool_call",
            _RETRY_NO_FINAL_OUTPUT: "no_final_output",
            _RETRY_INVALID_TOOL_CALL: "invalid_tool_call",
        }.get(reason, "unknown")

    def _create_session(
        self,
        is_streaming: bool,
        body: bytes,
        api_format: ConversationAPIFormat,
        resumption_state: _ResumptionState | None,
        response: AbstractMutatingResponse,
        web_request: web.Request,
    ) -> _Session:
        return _Session(
            is_streaming,
            self.config.get("max_retry_attempt", 2),
            self.config.get("break_loops", False),
            self._min_loop_distance,
            self.config.get("force_final_output", False),
            self.config.get("dedup_tool_calls", False),
            self.config.get("validate_tool_calls", False),
            response,
            web_request,
            api_format,
            _read_request_history(json.loads(body), api_format),
            resumption_state,
            self._dedup_exclusions,
        )

    def _record_retry_reason(self, reason: int) -> None:
        if reason == _RETRY_LOOP:
            self._telemetry.record_generic_loop()
        elif reason == _RETRY_DUP_TOOL_CALL:
            self._telemetry.record_duplicate_tool_call()
        elif reason == _RETRY_NO_FINAL_OUTPUT:
            self._telemetry.record_no_final_output()
        elif reason == _RETRY_INVALID_TOOL_CALL:
            self._telemetry.record_invalid_tool_call()
        self._publish_ui()

    @staticmethod
    def _record_guard_rail_attributes(max_retries: int, is_resumption_hit: bool) -> None:
        request_context = get_request_trace_context()
        if request_context is None:
            return
        reasons = request_context.retry_reasons
        guard_rail_attrs: dict[str, str | int | float] = {
            "gpu_proxy.guard_rail.retries": len(reasons),
            "gpu_proxy.guard_rail.loop_retries": reasons.count("loop_detection"),
            "gpu_proxy.guard_rail.dup_tool_call_retries": reasons.count("dup_tool_call"),
            "gpu_proxy.guard_rail.no_final_output_retries": reasons.count("no_final_output"),
            "gpu_proxy.guard_rail.invalid_tool_call_retries": reasons.count("invalid_tool_call"),
            "gpu_proxy.guard_rail.resumption_hit": is_resumption_hit,
            "gpu_proxy.guard_rail.exhausted": 0 < max_retries <= len(reasons),
        }
        if reasons:
            guard_rail_attrs["gpu_proxy.guard_rail.trigger_reasons"] = ",".join(
                dict.fromkeys(reasons)
            )
        set_request_span_attributes(guard_rail_attrs)

    @staticmethod
    def _attach_output_reporter(
        capture: CaptureResponse, api_format: ConversationAPIFormat
    ) -> None:
        """Report the raw answer to the request trace context as it arrives."""
        request_context = get_request_trace_context()
        if request_context is None:
            return
        reporter = OutputReporter(api_format, request_context)

        def claim_output(headers: dict[str, str], _status_code: int) -> dict[str, str]:
            reporter.claim_output()
            return headers

        async def report_chunk(
            _headers: dict[str, str], chunk: bytes, is_final: bool, _status_code: int
        ) -> bytes:
            reporter.report_chunk(chunk, is_final)
            return chunk

        capture.add_header_mutator(claim_output)
        capture.add_mutator(report_chunk)

    async def _run_retry_loop(
        self,
        headers: dict[str, str],
        body: bytes,
        path: str,
        web_request: web.Request,
        forward: Callable[
            [dict[str, str], bytes, str, web.Request, AbstractMutatingResponse],
            Awaitable[bool],
        ],
        session: _Session,
        api_format: ConversationAPIFormat,
    ) -> bool:
        result = False
        modified_headers, modified_body = headers, body
        while session.retries <= session.max_retries:
            try:
                result = await self._forward_request(
                    modified_headers, modified_body, path, web_request, forward, session
                )
                break
            except _Retry as e:
                self._record_retry_reason(e.reason)
                _logger.info("Loop detection retry triggered: %s", e.message)
                session.retries += 1
                session.on_retry()
                session.resumption_state().finalize_turn()
                modified_headers, modified_body = self._append_msg(
                    headers,
                    body,
                    [
                        session.resumption_state().messages[-1],
                        {"role": "system", "content": e.message},
                    ],
                    api_format,
                )
        return result

    async def handle_overridden_request(
        self,
        _request_id: int,
        headers: dict[str, str],
        body: bytes,
        path: str,
        web_request: web.Request,
        forward: Callable[
            [dict[str, str], bytes, str, web.Request, AbstractMutatingResponse],
            Awaitable[bool],
        ],
        response: AbstractMutatingResponse,
    ) -> bool:
        """Intercept completions, forward with forced stream, validate and relay response.

        Args:
            _request_id: Unique identifier for this client request.
            headers: Original request headers.
            body: Original request body bytes.
            path: Original request path.
            web_request: The aiohttp web.Request.
            forward: Callable to forward the modified request upstream.
            response: The StreamResponse to write the validated output to.

        Returns:
            True if upstream returned 200 with a whole body, False otherwise.
        """
        _logger.debug("[OpenAIGuardRail] Intercepting %s", path)
        api_format = self._select_api_format(path)
        is_streaming = self._is_streaming_request(body)
        request_context = get_request_trace_context()
        if request_context is not None and request_context.is_client_stream is None:
            request_context.is_client_stream = is_streaming

        resumption_state = self._pop_resumption_state(
            _read_request_history(json.loads(body), api_format)
        )
        resumed = self._resume_states(headers, body, resumption_state, api_format)
        headers, body = self._force_stream(resumed.headers, resumed.body, api_format)
        session = self._create_session(
            is_streaming, body, api_format, resumption_state, response, web_request
        )

        try:
            result = await self._run_retry_loop(
                headers, body, path, web_request, forward, session, api_format
            )
            if session.is_answer_cut_off:
                disconnect_client(web_request, response)
                return False
            await session.flush()
            if session.is_ok:
                self._push_resumption_state(session.resumption_state())
            return result
        finally:
            self._record_guard_rail_attributes(session.max_retries, resumed.is_resumed)

    async def _forward_request(
        self,
        headers: dict[str, str],
        body: bytes,
        path: str,
        web_request: web.Request,
        forward: Callable[
            [dict[str, str], bytes, str, web.Request, AbstractMutatingResponse],
            Awaitable[bool],
        ],
        session: _Session,
    ) -> bool:
        """Forward a request to the upstream service, capturing the response."""

        capture = CaptureResponse()
        self._attach_output_reporter(capture, session.api_format)
        request_context = get_request_trace_context()
        forward_task = asyncio.create_task(
            forward(headers, body, path, web_request, capture)
        )
        prep_task = asyncio.create_task(capture.wait_prepared())

        is_ok = False
        retry_reason_str = ""
        try:
            done, _pending = await asyncio.wait(
                [prep_task, forward_task],
                return_when=asyncio.FIRST_COMPLETED,
            )

            if forward_task in done and not capture.prepared:
                _logger.debug(
                    "[OpenAIGuardRail] Forward returned before prepare. Abort."
                )
                return await forward_task

            _logger.debug(
                "[OpenAIGuardRail] Upstream status=%s reason=%s",
                capture.status_code,
                capture.reason,
            )

            await session.on_prepared(
                capture.status_code, capture.reason, capture.headers
            )

            is_ok = capture.status_code == 200
            event_count = 0

            def _on_forward_done(_task: asyncio.Task) -> None:
                asyncio.create_task(capture.close())

            forward_task.add_done_callback(_on_forward_done)

            event_parser = session.api_format.create_stream_event_parser()
            async for parsed_json, raw_bytes in _iter_openai_sse_events(
                capture.iter_chunks()
            ):
                # A cut off body can end in the middle of an event.
                if capture.is_cut_off and parsed_json is None:
                    continue
                event_count += 1
                updates: list[dict] = []
                raw_bytes_owner_index: int | None = None
                if is_ok and parsed_json:
                    parsed_event = event_parser.parse_event(parsed_json)
                    updates = parsed_event.updates
                    raw_bytes_owner_index = parsed_event.raw_bytes_owner_index
                await session.on_delta(updates, raw_bytes_owner_index, raw_bytes)
            # A failed retry does not repair an answer that was cut off.
            session.is_answer_cut_off = capture.is_cut_off or (
                session.is_answer_cut_off and not is_ok
            )
            await session.on_finish()
            _logger.debug("[OpenAIGuardRail] Relay complete, events=%s", event_count)

            forward_task_res = await forward_task
            _logger.debug(
                "[OpenAIGuardRail] Forward task complete, result=%s", forward_task_res
            )
        except Exception as e:
            _logger.error("[OpenAIGuardRail] Relay error: %s", e, exc_info=True)
            if isinstance(e, _Retry):
                retry_reason_str = self._get_retry_reason_name(e.reason)
                if request_context is not None:
                    request_context.record_retry(retry_reason_str)
                raise
            if request_context is not None:
                request_context.record_processing_error(str(e))
        finally:
            prep_task.cancel()
            forward_task.cancel(retry_reason_str)
            await _drain_cancelled_tasks((prep_task, forward_task))
        return is_ok


_FORWARD_CANCEL_TIMEOUT_SECONDS = 5.0


async def _drain_cancelled_tasks(tasks: tuple[asyncio.Task, ...]) -> None:
    """Wait briefly for cancelled tasks to finish and clear their exceptions."""
    try:
        pending_tasks = [task for task in tasks if not task.done()]
        if pending_tasks:
            _done, still_pending = await asyncio.wait(
                pending_tasks, timeout=_FORWARD_CANCEL_TIMEOUT_SECONDS
            )
            if still_pending:
                _logger.warning(
                    "[OpenAIGuardRail] %s task(s) did not finish within %.1fs after cancellation",
                    len(still_pending),
                    _FORWARD_CANCEL_TIMEOUT_SECONDS,
                )
    finally:
        for task in tasks:
            if task.done() and not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    _logger.debug(
                        "[OpenAIGuardRail] Discarded background task exception during cleanup: %s",
                        exc,
                    )
