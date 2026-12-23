"""Track OpenAI token usage and tokens-per-second (TPS) in real time."""

import asyncio
import json
import logging
import time
import math
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from threading import BoundedSemaphore
from typing import Callable, NamedTuple, override

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from tiktoken import get_encoding

from app.config import ServiceConfig
from app.plugins.base import PluginBase
from app.plugins.openai_api_formats.base import (
    OpenAIAPIFormat,
    TokenUsage,
    find_api_format_by_path_prefix,
)
from app.plugins.openai_api_formats.chat_completions import ChatCompletionsAPIFormat
from app.plugins.openai_api_formats.legacy_completions import LegacyCompletionsAPIFormat
from app.plugins.openai_api_formats.responses import ResponsesAPIFormat
from app.plugins.utils import SSEByteDecoder, decode_json_object
from app.telemetry.setup import get_tracer
from app.telemetry.tracing import (
    AttemptTraceContext,
    RequestTraceContext,
    UpstreamDispatchObserver,
    get_attempt_trace_context,
    get_request_trace_context,
)

_logger = logging.getLogger(__name__)

__all__ = ["OpenAITokenStats"]

_PREFILLING = 0
_GENERATING = 1
_TRACER_NAME = "gpu_proxy"
_MILLIS_PER_SECOND = 1000.0
_MIN_DECODE_DURATION_SECONDS = 0.001
_HTTP_CLIENT_ERROR_MIN = 400
_HTTP_INTERNAL_SERVER_ERROR = 500
_UNKNOWN_MODEL = "unknown"
_MAX_PENDING_PROMPT_COUNTS = 8
_PROMPT_TOKEN_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prompt-tokens")
_PROMPT_TOKEN_SLOTS = BoundedSemaphore(_MAX_PENDING_PROMPT_COUNTS)


class _GenAISpanSpec(NamedTuple):
    span_name: str
    operation_name: str


class _LLMCallOutcome(NamedTuple):
    outcome: str
    abort_reason: str | None


class _UsageAttribution(NamedTuple):
    attributes: dict[str, str | int | float]
    estimated_output_tokens: int


_GEN_AI_SPAN_SPECS: dict[str, _GenAISpanSpec] = {
    "/v1/chat/completions": _GenAISpanSpec("gen_ai.chat", "chat"),
    "/v1/completions": _GenAISpanSpec("gen_ai.completions", "text_completion"),
    "/v1/responses": _GenAISpanSpec("gen_ai.responses", "responses"),
}
_API_FORMATS: tuple[OpenAIAPIFormat, ...] = (
    ChatCompletionsAPIFormat(),
    LegacyCompletionsAPIFormat(),
    ResponsesAPIFormat(),
)


class _RequestState:
    def __init__(
        self,
        api_format: OpenAIAPIFormat,
        request_model: str,
        is_client_stream: bool,
        entry_service: str,
        leaf_service: str,
    ) -> None:
        self.state: int = _PREFILLING
        self.state_change_timestamp: float = 0.0
        self.is_stream: bool = False
        self.buffer: bytearray = bytearray()
        self.sse_events: list[dict] = []
        self.decoder: SSEByteDecoder = SSEByteDecoder()
        self.prompt_token_count: Future[int] | None = None
        self.api_format: OpenAIAPIFormat = api_format
        self.request_model: str = request_model
        self.is_client_stream: bool = is_client_stream
        self.entry_service: str = entry_service
        self.leaf_service: str = leaf_service
        self.dispatch_monotonic: float | None = None
        self.first_token_monotonic: float | None = None
        self.generated_texts: list[str] = []
        self.reported_usage: TokenUsage | None = None
        self.response_model: str | None = None
        self.active_span: Span | None = None

    def reset_for_dispatch(self) -> None:
        self.state = _PREFILLING
        self.state_change_timestamp = time.time()
        self.buffer.clear()
        self.sse_events.clear()
        self.decoder = SSEByteDecoder()
        self.dispatch_monotonic = time.monotonic()
        self.first_token_monotonic = None
        self.generated_texts.clear()
        self.reported_usage = None
        self.response_model = None


def _read_prompt_token_count(prompt_token_count: Future[int] | None) -> int | None:
    """Read a finished prompt token count."""
    if prompt_token_count is None or not prompt_token_count.done() or prompt_token_count.cancelled():
        return None
    return prompt_token_count.result()


def _release_prompt_token_slot(_prompt_token_count: Future[int]) -> None:
    """Free a slot after a prompt count finishes."""
    _PROMPT_TOKEN_SLOTS.release()


def _classify_llm_outcome(
    status_code: int | None,
    error_message: str | None,
    is_cancelled: bool,
    attempt_context: AttemptTraceContext,
) -> _LLMCallOutcome:
    if is_cancelled:
        if attempt_context.abort_reason:
            return _LLMCallOutcome("aborted_guard_rail", attempt_context.abort_reason)
        return _LLMCallOutcome("cancelled_client", None)
    if (
        error_message is not None
        or status_code is None
        or status_code >= _HTTP_INTERNAL_SERVER_ERROR
    ):
        return _LLMCallOutcome("upstream_error", None)
    if _HTTP_CLIENT_ERROR_MIN <= status_code < _HTTP_INTERNAL_SERVER_ERROR:
        return _LLMCallOutcome("client_error", None)
    return _LLMCallOutcome("succeeded", None)


def _add_speed_attributes(
    attrs: dict[str, str | int | float],
    state: _RequestState,
    end_monotonic: float,
    usage: TokenUsage | None,
    estimated_output_tokens: int,
) -> None:
    estimated_input_tokens = _read_prompt_token_count(state.prompt_token_count)
    if estimated_input_tokens is not None:
        attrs["gpu_proxy.llm.estimated_input_tokens"] = estimated_input_tokens
    if state.first_token_monotonic is None or state.dispatch_monotonic is None:
        return
    ttft_s = state.first_token_monotonic - state.dispatch_monotonic
    attrs["gpu_proxy.llm.ttft_ms"] = max(0.0, ttft_s * _MILLIS_PER_SECOND)
    prefill_tokens = (
        usage.input_tokens
        if usage is not None and usage.input_tokens > 0
        else estimated_input_tokens or 0
    )
    if prefill_tokens > 0 and ttft_s > 0.0:
        attrs["gpu_proxy.llm.prefill_tps"] = prefill_tokens / ttft_s
    decode_tokens = (
        usage.output_tokens
        if usage is not None and usage.output_tokens > 0
        else estimated_output_tokens
    )
    decode_s = end_monotonic - state.first_token_monotonic
    if decode_tokens > 0 and decode_s > _MIN_DECODE_DURATION_SECONDS:
        attrs["gpu_proxy.llm.gen_tps"] = decode_tokens / decode_s


class _UpstreamSpanObserver(UpstreamDispatchObserver):
    def __init__(
        self,
        state: _RequestState,
        request_context: RequestTraceContext | None,
        attempt_context: AttemptTraceContext,
        count_tokens: Callable[[str], int],
    ) -> None:
        self._state = state
        self._request_context = request_context
        self._attempt_context = attempt_context
        self._count_tokens = count_tokens

    @override
    def on_upstream_start(self, upstream_role: str) -> None:
        self._state.reset_for_dispatch()
        span_spec = _GEN_AI_SPAN_SPECS[self._state.api_format.endpoint_path]
        parent_context = None
        if (
            self._request_context is not None
            and self._request_context.request_span.get_span_context().is_valid
        ):
            parent_context = trace.set_span_in_context(self._request_context.request_span)
        initial_attrs: dict[str, str | int | float] = {
            "gen_ai.provider.name": "openai",
            "gen_ai.request.model": self._state.request_model,
            "llm.caller": self._state.entry_service,
            "gpu_proxy.service": self._state.entry_service,
            "gpu_proxy.leaf_service": self._state.leaf_service,
            "gpu_proxy.llm.upstream_role": upstream_role,
            "gpu_proxy.llm.attempt_index": self._attempt_context.attempt_index,
            "gpu_proxy.llm.is_stream": self._state.is_client_stream,
        }
        self._state.active_span = get_tracer(_TRACER_NAME).start_span(
            span_spec.span_name,
            context=parent_context,
            kind=SpanKind.CLIENT,
            attributes=initial_attrs,
        )

    def _build_usage_attribution(self, usage: TokenUsage | None) -> _UsageAttribution:
        if usage is not None:
            attrs: dict[str, str | int | float] = {
                "gen_ai.usage.input_tokens": usage.input_tokens,
                "gen_ai.usage.output_tokens": usage.output_tokens,
                "gen_ai.usage.total_tokens": usage.total_tokens,
            }
            if usage.reasoning_tokens is not None:
                attrs["gen_ai.usage.reasoning.output_tokens"] = usage.reasoning_tokens
            return _UsageAttribution(attributes=attrs, estimated_output_tokens=0)
        estimated_output_tokens = (
            self._count_tokens("".join(self._state.generated_texts))
            if self._state.generated_texts
            else 0
        )
        return _UsageAttribution(
            attributes={"gpu_proxy.llm.estimated_output_tokens": estimated_output_tokens},
            estimated_output_tokens=estimated_output_tokens,
        )

    def _propagate_resolved_model(self) -> None:
        if self._request_context is None:
            return
        resolved_model = self._state.response_model or (
            self._state.request_model
            if self._state.request_model != _UNKNOWN_MODEL
            else None
        )
        if resolved_model:
            self._request_context.record_model(
                self._attempt_context.attempt_index, resolved_model
            )

    @override
    def on_upstream_end(
        self,
        status_code: int | None,
        error_message: str | None,
        is_cancelled: bool,
    ) -> None:
        span = self._state.active_span
        if span is None:
            return
        self._state.active_span = None
        end_monotonic = time.monotonic()
        span_spec = _GEN_AI_SPAN_SPECS[self._state.api_format.endpoint_path]
        call_outcome = _classify_llm_outcome(
            status_code, error_message, is_cancelled, self._attempt_context
        )
        usage = self._state.reported_usage
        is_usage_reported = usage is not None
        attrs: dict[str, str | int | float] = {
            "gpu_proxy.llm.outcome": call_outcome.outcome,
            "gen_ai.usage.is_reported": is_usage_reported,
        }
        if call_outcome.outcome in ("succeeded", "upstream_error") or is_usage_reported:
            attrs["gen_ai.operation.name"] = span_spec.operation_name
        if call_outcome.abort_reason is not None:
            attrs["gpu_proxy.llm.abort_reason"] = call_outcome.abort_reason
        if status_code is not None:
            attrs["http.response.status_code"] = status_code
        if self._state.response_model:
            attrs["gen_ai.response.model"] = self._state.response_model

        usage_attribution = self._build_usage_attribution(usage)
        attrs.update(usage_attribution.attributes)
        _add_speed_attributes(
            attrs,
            self._state,
            end_monotonic,
            usage,
            usage_attribution.estimated_output_tokens,
        )
        if span.is_recording():
            for key, value in attrs.items():
                span.set_attribute(key, value)
            if call_outcome.outcome == "upstream_error":
                span.set_status(Status(StatusCode.ERROR, error_message or "upstream error"))

        self._propagate_resolved_model()
        span.end()


class OpenAITokenStats(PluginBase):
    """Track cumulative token usage from OpenAI API responses.

    Publishes two rows via the UI publish callback:
    - Tokens/s: current TPS (from last-second token count) + peak TPS
    - Stats: total / input / output tokens (hidden until non-zero)
    """

    def __init__(
        self, config: dict, service_config: ServiceConfig | None = None
    ) -> None:
        super().__init__(config, service_config)
        self._publish: Callable[[str, str], None] | None = None
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_tokens = 0
        self._gen_tps_peak = 0
        self._gen_tps_current = 0
        self._gen_tps_chars = ""
        self._prefill_stats_last_min = deque()
        self._prefill_stats_last_s: list[tuple[Future[int], int]] = []
        self._prefill_tps_last_min = 0
        self._prefill_tps_peak = 0
        self._tps_task: asyncio.Task[None] | None = None
        try:
            self._tps_task = asyncio.create_task(self._tps_loop())
        except RuntimeError:
            pass
        self._requests: dict[int, _RequestState] = {}
        self._encoding = get_encoding("cl100k_base")

    def _count_tokens(self, text: str) -> int:
        return len(self._encoding.encode(text, allowed_special="all"))

    def _count_prompt_tokens(
        self, request_id: int, api_format: OpenAIAPIFormat, request_body: dict
    ) -> int:
        """Count the tokens in a request prompt."""
        try:
            return self._count_tokens(api_format.extract_prompt_text(request_body))
        except Exception:
            _logger.exception("Failed to count prompt tokens for request %d", request_id)
            return 0

    def _submit_prompt_token_count(
        self, request_id: int, api_format: OpenAIAPIFormat, request_body: dict
    ) -> Future[int] | None:
        """Queue a prompt count if there is room."""
        if not _PROMPT_TOKEN_SLOTS.acquire(blocking=False):
            return None
        try:
            prompt_token_count = _PROMPT_TOKEN_WORKER.submit(
                self._count_prompt_tokens, request_id, api_format, request_body
            )
        except RuntimeError:
            _PROMPT_TOKEN_SLOTS.release()
            _logger.exception("Failed to queue prompt token count for request %d", request_id)
            return None
        prompt_token_count.add_done_callback(_release_prompt_token_slot)
        return prompt_token_count

    def __del__(self) -> None:
        try:
            if self._tps_task is not None:
                self._tps_task.cancel()
        except RuntimeError:
            pass

    def name(self) -> str:
        return self.config.get("name", "openai_token_stats")

    def init_ui(self, publish: Callable[[str, str], None]) -> None:
        self._publish = publish

    async def on_request(
        self, request_id: int, headers: dict[str, str], body: bytes, path: str
    ) -> tuple[dict[str, str], bytes, str]:
        headers, body, path = await super().on_request(request_id, headers, body, path)

        api_format = find_api_format_by_path_prefix(_API_FORMATS, path)
        if api_format is None:
            return headers, body, path

        if not body:
            return headers, body, path

        parsed = decode_json_object(body)
        if parsed is None:
            return headers, body, path

        raw_model = parsed.get("model")
        request_model = (
            raw_model
            if isinstance(raw_model, str) and raw_model
            else _UNKNOWN_MODEL
        )
        request_context = get_request_trace_context()
        is_body_stream = bool(parsed.get("stream", False))
        if request_context is not None and request_context.is_client_stream is not None:
            is_client_stream = request_context.is_client_stream
        else:
            is_client_stream = is_body_stream
            if request_context is not None:
                request_context.is_client_stream = is_client_stream
        leaf_service = (
            self.service_config.name
            if self.service_config is not None
            else _UNKNOWN_MODEL
        )
        entry_service = (
            request_context.entry_service if request_context is not None else leaf_service
        )

        state = _RequestState(
            api_format,
            request_model=request_model,
            is_client_stream=is_client_stream,
            entry_service=entry_service,
            leaf_service=leaf_service,
        )
        state.is_stream = is_body_stream
        state.state_change_timestamp = time.time()
        self._requests[request_id] = state
        attempt_context = get_attempt_trace_context()
        if attempt_context is not None:
            attempt_context.add_upstream_observer(
                _UpstreamSpanObserver(
                    state, request_context, attempt_context, self._count_tokens
                )
            )
        self._publish_stats()

        api_format.enable_streaming(parsed)
        new_body = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
        headers["Content-Length"] = str(len(new_body))
        state.prompt_token_count = self._submit_prompt_token_count(request_id, api_format, parsed)
        return headers, new_body, path

    @override
    def on_response_headers(
        self, request_id: int, headers: dict[str, str], status_code: int
    ) -> dict[str, str]:
        """Set the content type for clients that want a full reply."""
        state = self._requests.get(request_id)
        if state is not None and not state.is_stream and status_code == 200:
            headers = {
                key: value for key, value in headers.items()
                if key.lower() != "content-type"
            }
            headers["Content-Type"] = "application/json"
        return headers

    def _extract_usage(
        self, api_format: OpenAIAPIFormat, parsed_json: dict
    ) -> TokenUsage | None:
        usage = api_format.extract_token_usage(parsed_json)
        if usage is not None:
            self._input_tokens += usage.input_tokens
            self._output_tokens += usage.output_tokens
            self._total_tokens += usage.total_tokens
            self._publish_stats()
        return usage
    
    def _update_gen_tps(self) -> None:
        """Update the generating TPS stats."""
        tps_text = self._gen_tps_chars
        self._gen_tps_chars = ""
        self._gen_tps_current = self._count_tokens(tps_text)
        if self._gen_tps_current > self._gen_tps_peak:
            self._gen_tps_peak = self._gen_tps_current
    
    def _update_prefill_tps(self) -> None:
        """Update the prefill TPS stats."""
        self._prefill_stats_last_min.append(self._prefill_stats_last_s)
        self._prefill_stats_last_s = []
        if len(self._prefill_stats_last_min) > 60:
            self._prefill_stats_last_min.popleft()
        # Compute average tps in last min
        n = len(self._prefill_stats_last_min)
        deltas = [0] * n
        for i, stats in enumerate(reversed(self._prefill_stats_last_min)):
            for prompt_token_count, prefilling_s in stats:
                request_toks = _read_prompt_token_count(prompt_token_count)
                if request_toks is None:
                    continue
                prefill_tps = request_toks / prefilling_s
                deltas[i] += prefill_tps
                end = i + prefilling_s
                if end < n:
                    deltas[end] -= prefill_tps
        cur_tokens = 0
        total_toks = 0
        total_s = 0
        for delta in deltas:
            cur_tokens += delta
            total_toks += cur_tokens
            if cur_tokens > 0:
                total_s += 1
        self._prefill_tps_last_min = int(total_toks / total_s) if total_s > 0 else 0
        self._prefill_tps_peak = max(self._prefill_tps_peak, self._prefill_tps_last_min)
        
    def update_tps_and_publish(self) -> None:
        """Flush accumulated TPS characters and publish stats immediately."""
        self._update_gen_tps()
        self._update_prefill_tps()
        self._publish_stats()

    @staticmethod
    def _fmt(n: int) -> str:
        """Format a number to a human-readable compact string (e.g., 1.2K, 3.4M)."""
        if n >= 1_000_000:
            return f"{n / 1_000_000:.1f}M"
        if n >= 1_000:
            return f"{n / 1_000:.1f}K"
        return str(n)

    def _publish_stats(self) -> None:
        if self._publish is None:
            return
        sublabel_style = "display:inline-block;font-size:0.7rem;font-weight:600;padding:2px 6px;border-radius:3px;margin-right:4px;background:#e8e8e8;color:#555;text-transform:uppercase;letter-spacing:0.04em"
        chip_style = "display:inline-block;font-size:0.8rem;font-weight:700;padding:4px 10px;border-radius:12px;margin:0 2px"
        states: list[_RequestState] = list(self._requests.values())
        prefill_count = sum(1 for s in states if s.state == _PREFILLING)
        generate_count = sum(1 for s in states if s.state == _GENERATING)
        stages_row = (
            f'<div style="display:flex;align-items:center;gap:8px">'
            f'<span style="{sublabel_style}">Stages</span>'
            f'<span style="{chip_style};background:#f3e8fd;color:#6b21a8">{prefill_count} prefilling</span>'
            f'<span style="{chip_style};background:#e0f2fe;color:#0369a1">{generate_count} generating</span>'
            f"</div>"
        )
        stats_row = ""
        if self._total_tokens or self._input_tokens or self._output_tokens:
            stats_row = (
                f'<div style="display:flex;align-items:center;gap:8px">'
                f'<span style="{sublabel_style}">Stats</span>'
                f'<span style="{chip_style};background:#e8f0fe;color:#004494">{self._fmt(self._total_tokens)} total</span>'
                f'<span style="{chip_style};background:#e6f4ea;color:#107c10">{self._fmt(self._input_tokens)} in</span>'
                f'<span style="{chip_style};background:#fef3e0;color:#b8860b">{self._fmt(self._output_tokens)} out</span>'
                f"</div>"
            )
        html = (
            f'<div style="display:flex;flex-direction:column;width:100%;gap:8px">'
            f"{stages_row}"
            f'<div style="display:flex;align-items:center;gap:8px">'
            f'<span style="{sublabel_style}">Prefilling</span>'
            f'<span style="{chip_style};background:#fefce8;color:#a16207">{self._prefill_tps_last_min} t/s last min</span>'
            f'<span style="{chip_style};background:#fef9c3;color:#854d0e">{self._prefill_tps_peak} t/s peak</span>'
            f"</div>"
            f'<div style="display:flex;align-items:center;gap:8px">'
            f'<span style="{sublabel_style}">Generating</span>'
            f'<span style="{chip_style};background:#fff3e0;color:#c2410c">{self._gen_tps_current} t/s current</span>'
            f'<span style="{chip_style};background:#fce4ec;color:#c62828">{self._gen_tps_peak} t/s peak</span>'
            f"</div>"
            f"{stats_row}"
            f"</div>"
        )
        self._publish("Token Usage", html)

    def on_cancelled(self, request_id: int) -> None:
        super().on_cancelled(request_id)
        self._requests.pop(request_id, None)
        self._publish_stats()

    async def _tps_loop(self) -> None:
        while True:
            await asyncio.sleep(1)
            self.update_tps_and_publish()

    async def on_response_chunk(
        self,
        request_id: int,
        response_headers: dict[str, str],
        chunk: bytes,
        path: str,
        status_code: int,
        is_final: bool,
    ) -> bytes:
        chunk = await super().on_response_chunk(
            request_id, response_headers, chunk, path, status_code, is_final
        )
        if find_api_format_by_path_prefix(_API_FORMATS, path) is None:
            return chunk

        state: _RequestState | None = self._requests.get(request_id)
        if state is None:
            return chunk

        events = state.decoder.feed(chunk)
        if is_final:
            events += state.decoder.close()[0]
        has_delta = False
        for _event_type, data, _event_id, _raw_lines in events:
            if data == "[DONE]":
                continue
            try:
                parsed_json = json.loads(data)
                state.sse_events.append(parsed_json)
                response_model = state.api_format.extract_response_model(parsed_json)
                if response_model:
                    state.response_model = response_model
                for generated_text in state.api_format.extract_generated_texts(parsed_json):
                    self._gen_tps_chars += generated_text
                    has_delta = len(generated_text) > 0
                    if generated_text:
                        if state.first_token_monotonic is None:
                            state.first_token_monotonic = time.monotonic()
                        state.generated_texts.append(generated_text)
                usage = self._extract_usage(state.api_format, parsed_json)
                if usage is not None:
                    state.reported_usage = usage
            except json.JSONDecodeError:
                continue
        
        if state.state == _PREFILLING and has_delta:
            prefilling_s = max(1, int(math.ceil(time.time() - state.state_change_timestamp)))
            if state.prompt_token_count is not None:
                self._prefill_stats_last_s.append((state.prompt_token_count, prefilling_s))
            state.state = _GENERATING
            state.state_change_timestamp = time.time()
            self._publish_stats()

        if not state.is_stream:
            state.buffer.extend(chunk)

        if not is_final:
            return chunk if state.is_stream else b""

        # Handle final chunk
        del self._requests[request_id]
        self._publish_stats()
        if state.is_stream:
            return chunk
        else:
            result = state.api_format.assemble_non_streaming_response(state.sse_events)
            if result is not None:
                return result
            return bytes(state.buffer)
