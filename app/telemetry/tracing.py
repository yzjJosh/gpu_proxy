"""Span creation, W3C context extraction, and request trace contexts."""

from __future__ import annotations

import asyncio
import logging
import time
import traceback
from collections.abc import Iterator, Mapping
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from opentelemetry import context, trace
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.propagators.composite import CompositePropagator
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from app.telemetry.setup import get_tracer, is_enabled

if TYPE_CHECKING:
    from app.plugins.openai_api_formats.base import TokenUsage

__all__ = [
    "LLMRequest",
    "RequestTraceContext",
    "get_request_trace_context",
    "record_exception",
    "set_current_span_attributes",
    "set_request_span_attributes",
    "start_span",
    "use_extracted_trace_context",
    "use_request_trace_context",
]

_logger = logging.getLogger("telemetry")

_TRACER_NAME = "gpu_proxy"
_HTTP_OK = 200
_HTTP_BAD_REQUEST = 400
_HTTP_INTERNAL_SERVER_ERROR = 500
_MILLIS_PER_SECOND = 1000.0
_NANOS_PER_SECOND = 1_000_000_000
_MIN_DECODE_DURATION_SECONDS = 0.001
_TRACE_HEADER_NAMES = frozenset({"traceparent", "tracestate", "baggage"})
_PROPAGATOR = CompositePropagator([TraceContextTextMapPropagator(), W3CBaggagePropagator()])


class _LLMOutcome(NamedTuple):
    name: str
    error_message: str | None


class LLMRequest(NamedTuple):
    """What a client asked a language model to do."""

    span_name: str
    operation_name: str
    model: str | None
    pending_prompt_token_count: Future[int | None] | None

    def read_prompt_token_count(self) -> int | None:
        """Return the prompt token count, or None when it is not ready."""
        count = self.pending_prompt_token_count
        if count is None or not count.done() or count.cancelled():
            return None
        return count.result()


@dataclass
class RequestTraceContext:
    """State of one client request, sent as spans when the request ends.

    Updates that take a retry count are dropped when the guard rail has
    retried since the caller read that count.
    """

    entry_service: str
    request_span: Span
    is_client_stream: bool | None = None
    leaf_service: str | None = None
    service_state_at_entry: str | None = None
    effective_remaining_vram_mib: int | None = None
    queue_wait_ms: float | None = None
    has_fallback_triggered: bool = False
    route_target: str | None = None
    gate_decision: str | None = None
    gate_reason: str | None = None
    http_status_code: int | None = None
    is_cancelled: bool = False
    unhandled_error: Exception | None = None
    span_attributes: dict[str, str | int | float] = field(default_factory=dict)

    llm_request: LLMRequest | None = None
    retry_reasons: list[str] = field(default_factory=list)
    discarded_input_tokens: int = 0
    discarded_output_tokens: int = 0
    discarded_requests_without_usage: list[LLMRequest] = field(default_factory=list)

    # Facts about the current answer. Times are monotonic seconds.
    prefill_started_at: float | None = field(default=None, init=False)
    first_token_at: float | None = field(default=None, init=False)
    answer_ended_at: float | None = field(default=None, init=False)
    upstream_role: str | None = field(default=None, init=False)
    upstream_status: int | None = field(default=None, init=False)
    answer_error: str | None = field(default=None, init=False)
    has_output_reader: bool = field(default=False, init=False)
    output_token_count: int = field(default=0, init=False)
    usage: TokenUsage | None = field(default=None, init=False)
    response_model: str | None = field(default=None, init=False)

    @property
    def retry_count(self) -> int:
        """How many answers the guard rail has rejected."""
        return len(self.retry_reasons)

    def record_admission(
        self,
        leaf_service: str,
        *,
        service_state_at_entry: str | None = None,
        effective_remaining_vram_mib: int | None = None,
    ) -> None:
        """Record the leaf service and initial admission snapshot.

        Args:
            leaf_service: Name of the leaf service handling the request.
            service_state_at_entry: Local service state when first admitted.
            effective_remaining_vram_mib: Remaining GPU budget when first admitted.
        """
        self.leaf_service = leaf_service
        if self.service_state_at_entry is None and service_state_at_entry is not None:
            self.service_state_at_entry = service_state_at_entry
        if (
            self.effective_remaining_vram_mib is None
            and effective_remaining_vram_mib is not None
        ):
            self.effective_remaining_vram_mib = effective_remaining_vram_mib

    def record_queue_wait(self, wait_ms: float) -> None:
        """Add milliseconds spent waiting in the VRAM queue.

        Args:
            wait_ms: Elapsed queue wait duration in milliseconds.
        """
        clamped = max(0.0, wait_ms)
        self.queue_wait_ms = (self.queue_wait_ms or 0.0) + clamped

    def record_routing(
        self,
        *,
        route_target: str | None = None,
        gate_decision: str | None = None,
        gate_reason: str | None = None,
        retry_count: int | None = None,
    ) -> None:
        """Update the routing outcome.

        Args:
            route_target: Final upstream route, target, backup, or error.
            gate_decision: Gate outcome, target, backup, bypass, or cancelled.
            gate_reason: Reason for the gate decision.
            retry_count: Retry count when the upstream call started.
        """
        if retry_count is not None and retry_count != self.retry_count:
            return
        if route_target is not None:
            self.route_target = route_target
        if gate_decision is not None:
            self.gate_decision = gate_decision
        if gate_reason is not None:
            self.gate_reason = gate_reason

    def record_call_start(self, service_name: str, upstream_role: str) -> None:
        """Record that the proxy is sending the request upstream now.

        Args:
            service_name: Service whose endpoint is called.
            upstream_role: Role of the endpoint, target or backup.
        """
        self.leaf_service = service_name
        self.upstream_role = upstream_role
        self.prefill_started_at = time.monotonic()

    def record_call_status(self, retry_count: int, status_code: int) -> None:
        """Record the upstream HTTP status.

        Args:
            retry_count: Retry count when the upstream call started.
            status_code: HTTP status code received from upstream.
        """
        if retry_count == self.retry_count:
            self.upstream_status = status_code

    def record_call_end(self, retry_count: int, error_message: str | None) -> None:
        """Record that the upstream call is over.

        Args:
            retry_count: Retry count when the upstream call started.
            error_message: What went wrong, or None.
        """
        if retry_count != self.retry_count:
            return
        self.answer_ended_at = time.monotonic()
        if error_message is not None:
            self.answer_error = error_message

    def record_fallback(self, llm_request: LLMRequest | None) -> None:
        """Forget the failed target call before the backup is tried.

        Args:
            llm_request: The LLM request as it was before the target was tried.
        """
        self.has_fallback_triggered = True
        self.llm_request = llm_request
        self._clear_answer()

    def begin_llm_request(self, llm_request: LLMRequest) -> None:
        """Mark this request as an LLM request.

        Args:
            llm_request: What the client asked for.
        """
        self.llm_request = llm_request

    def claim_output(self, retry_count: int) -> bool:
        """Ask to be the only one reporting the current answer's output.

        Args:
            retry_count: Retry count when the caller's answer started.

        Returns:
            True when the caller should report the output.
        """
        if (
            self.llm_request is None
            or self.has_output_reader
            or retry_count != self.retry_count
        ):
            return False
        self.has_output_reader = True
        return True

    def record_output(
        self,
        retry_count: int,
        token_count: int,
        usage: TokenUsage | None,
        response_model: str | None,
    ) -> None:
        """Add output of the current answer.

        Args:
            retry_count: Retry count when the caller's answer started.
            token_count: Estimated tokens in the new output.
            usage: Token usage reported by the model server, if any.
            response_model: Model name reported by the model server, if any.
        """
        if retry_count != self.retry_count:
            return
        if token_count and self.first_token_at is None:
            self.first_token_at = time.monotonic()
        self.output_token_count += token_count
        self.usage = usage or self.usage
        self.response_model = response_model or self.response_model

    def record_retry(self, reason: str) -> None:
        """Move the current answer into the discarded totals.

        Args:
            reason: Why the guard rail rejected the answer.
        """
        self.retry_reasons.append(reason)
        if self.usage is not None:
            self.discarded_input_tokens += self.usage.input_tokens
            self.discarded_output_tokens += self.usage.output_tokens
        elif self.llm_request is not None and self.upstream_status == _HTTP_OK:
            self.discarded_requests_without_usage.append(self.llm_request)
            self.discarded_output_tokens += self.output_token_count
        self.route_target = None
        self.gate_decision = None
        self.gate_reason = None
        self._clear_answer()

    def record_processing_error(self, error_message: str) -> None:
        """Record that a plugin failed while handling the current answer.

        Args:
            error_message: What went wrong.
        """
        self.answer_error = error_message

    def _clear_answer(self) -> None:
        self.prefill_started_at = None
        self.first_token_at = None
        self.answer_ended_at = None
        self.upstream_role = None
        self.upstream_status = None
        self.answer_error = None
        self.has_output_reader = False
        self.output_token_count = 0
        self.usage = None
        self.response_model = None


def _classify_llm_outcome(request_context: RequestTraceContext) -> _LLMOutcome:
    status_code = request_context.upstream_status
    if request_context.is_cancelled:
        return _LLMOutcome("cancelled_client", None)
    if request_context.unhandled_error is not None:
        return _LLMOutcome("upstream_error", str(request_context.unhandled_error))
    if request_context.prefill_started_at is None:
        return _LLMOutcome("upstream_error", "no upstream call was made")
    if request_context.answer_error is not None:
        return _LLMOutcome("upstream_error", request_context.answer_error)
    if status_code is None or status_code >= _HTTP_INTERNAL_SERVER_ERROR:
        return _LLMOutcome("upstream_error", f"upstream status {status_code}")
    if status_code >= _HTTP_BAD_REQUEST:
        if request_context.retry_count:
            return _LLMOutcome("upstream_error", f"retry got HTTP {status_code}")
        return _LLMOutcome("client_error", None)
    return _LLMOutcome("succeeded", None)


def _build_token_attributes(
    request_context: RequestTraceContext, prompt_estimate: int | None, ended_at: float
) -> dict[str, str | float | None]:
    usage = request_context.usage
    input_tokens, output_tokens = prompt_estimate, request_context.output_token_count
    attrs: dict[str, str | float | None] = {
        "gen_ai.usage.is_reported": usage is not None,
        "gpu_proxy.llm.estimated_input_tokens": prompt_estimate,
    }
    if usage is None:
        attrs["gpu_proxy.llm.estimated_output_tokens"] = output_tokens
    else:
        input_tokens = usage.input_tokens or input_tokens
        output_tokens = usage.output_tokens or output_tokens
        attrs |= {
            "gen_ai.usage.input_tokens": usage.input_tokens,
            "gen_ai.usage.output_tokens": usage.output_tokens,
            "gen_ai.usage.total_tokens": usage.total_tokens,
            "gen_ai.usage.reasoning.output_tokens": usage.reasoning_tokens,
        }
    started_at, first_token_at = request_context.prefill_started_at, request_context.first_token_at
    if started_at is None or first_token_at is None:
        return attrs
    prefill_s = first_token_at - started_at
    decode_s = ended_at - first_token_at
    attrs["gpu_proxy.llm.ttft_ms"] = prefill_s * _MILLIS_PER_SECOND
    if input_tokens and prefill_s > 0:
        attrs["gpu_proxy.llm.prefill_tps"] = input_tokens / prefill_s
    if output_tokens and decode_s > _MIN_DECODE_DURATION_SECONDS:
        attrs["gpu_proxy.llm.gen_tps"] = output_tokens / decode_s
    return attrs


def _build_discarded_attributes(
    request_context: RequestTraceContext,
) -> dict[str, int | None]:
    attrs: dict[str, int | None] = {
        "gpu_proxy.llm.discarded_attempts": request_context.retry_count
    }
    if not request_context.retry_count:
        return attrs
    estimates = [
        llm_request.read_prompt_token_count()
        for llm_request in request_context.discarded_requests_without_usage
    ]
    input_tokens = None
    if None not in estimates:
        input_tokens = request_context.discarded_input_tokens + sum(estimates)
    return attrs | {
        "gpu_proxy.llm.discarded_input_tokens": input_tokens,
        "gpu_proxy.llm.discarded_output_tokens": request_context.discarded_output_tokens,
        "gpu_proxy.llm.is_discarded_usage_estimated": bool(estimates),
    }


def _set_present_attributes(
    span: Span, attributes: Mapping[str, str | float | None]
) -> None:
    for key, value in attributes.items():
        if value is not None:
            span.set_attribute(key, value)


def _send_llm_span(request_context: RequestTraceContext) -> None:
    llm_request = request_context.llm_request
    if llm_request is None or not request_context.request_span.is_recording():
        return
    now = time.monotonic()
    now_ns = time.time_ns()
    started_at = request_context.prefill_started_at
    ended_at = request_context.answer_ended_at or now
    outcome = _classify_llm_outcome(request_context)
    is_counted_as_call = started_at is not None and (
        outcome.name in ("succeeded", "upstream_error") or request_context.usage is not None
    )

    def convert_to_wall_clock_ns(monotonic_s: float) -> int:
        return now_ns - int((now - monotonic_s) * _NANOS_PER_SECOND)

    span = get_tracer(_TRACER_NAME).start_span(
        llm_request.span_name,
        context=trace.set_span_in_context(request_context.request_span),
        kind=SpanKind.CLIENT,
        start_time=convert_to_wall_clock_ns(now if started_at is None else started_at),
    )
    _set_present_attributes(
        span,
        {
            "gen_ai.provider.name": "openai",
            "gen_ai.operation.name": llm_request.operation_name if is_counted_as_call else None,
            "gen_ai.request.model": llm_request.model or "unknown",
            "gen_ai.response.model": request_context.response_model,
            "llm.caller": request_context.entry_service,
            "gpu_proxy.service": request_context.entry_service,
            "gpu_proxy.leaf_service": request_context.leaf_service or request_context.entry_service,
            "gpu_proxy.llm.upstream_role": request_context.upstream_role,
            "gpu_proxy.llm.attempt_index": request_context.retry_count,
            "gpu_proxy.llm.is_stream": request_context.is_client_stream,
            "gpu_proxy.llm.outcome": outcome.name,
            "http.response.status_code": request_context.upstream_status,
            **_build_token_attributes(
                request_context, llm_request.read_prompt_token_count(), ended_at
            ),
            **_build_discarded_attributes(request_context),
        },
    )
    if outcome.name == "upstream_error":
        span.set_status(Status(StatusCode.ERROR, outcome.error_message))
    span.end(end_time=convert_to_wall_clock_ns(ended_at))


def _fill_request_span(request_context: RequestTraceContext) -> None:
    span = request_context.request_span
    if not span.is_recording():
        return
    status_code = request_context.http_status_code
    llm_request = request_context.llm_request
    _set_present_attributes(span, request_context.span_attributes)
    _set_present_attributes(
        span,
        {
            "gpu_proxy.is_cancelled": request_context.is_cancelled,
            "gpu_proxy.leaf_service": request_context.leaf_service or request_context.entry_service,
            "gpu_proxy.fallback_triggered": request_context.has_fallback_triggered,
            "http.response.status_code": status_code,
            "gpu_proxy.route_target": request_context.route_target,
            "gpu_proxy.gate_decision": request_context.gate_decision,
            "gpu_proxy.gate_reason": request_context.gate_reason,
            "gpu_proxy.queue_wait_ms": request_context.queue_wait_ms,
            "gpu_proxy.service_state_at_entry": request_context.service_state_at_entry,
            "gpu_proxy.effective_remaining_vram_mib": request_context.effective_remaining_vram_mib,
            "gpu_proxy.llm.model": (
                request_context.response_model or llm_request.model if llm_request else None
            ),
        },
    )
    is_server_error = status_code is not None and status_code >= _HTTP_INTERNAL_SERVER_ERROR
    if (
        request_context.unhandled_error is None
        and not request_context.is_cancelled
        and (is_server_error or request_context.route_target == "error")
    ):
        span.set_status(Status(StatusCode.ERROR))


_request_context_var: ContextVar[RequestTraceContext | None] = ContextVar(
    "gpu_proxy_request_trace_context", default=None
)


def _get_active_recording_span() -> Span | None:
    if not is_enabled():
        return None
    span = trace.get_current_span()
    if not span.is_recording():
        return None
    return span


@contextmanager
def use_extracted_trace_context(headers: Mapping[str, str] | None) -> Iterator[None]:
    """Attach W3C trace and baggage headers to the active context.

    Args:
        headers: Incoming HTTP header mapping, or None.
    """
    if not headers or not is_enabled():
        yield
        return
    normalized_headers = {key.lower(): value for key, value in headers.items()}
    if not any(header_name in normalized_headers for header_name in _TRACE_HEADER_NAMES):
        yield
        return
    extracted_context = _PROPAGATOR.extract(normalized_headers)
    token = context.attach(extracted_context)
    try:
        yield
    finally:
        context.detach(token)


@contextmanager
def use_request_trace_context(
    entry_service: str, request_span: Span
) -> Iterator[RequestTraceContext]:
    """Bind a request trace context, and send its state when the block ends.

    Args:
        entry_service: Name of the entry service receiving the request.
        request_span: Entry request span for this request.

    Yields:
        The bound request trace context.
    """
    request_context = RequestTraceContext(entry_service=entry_service, request_span=request_span)
    token = _request_context_var.set(request_context)
    try:
        yield request_context
    except asyncio.CancelledError:
        request_context.is_cancelled = True
        raise
    except Exception as error:
        request_context.unhandled_error = error
        raise
    finally:
        _request_context_var.reset(token)
        for send in (_send_llm_span, _fill_request_span):
            try:
                send(request_context)
            except Exception:
                _logger.warning("Failed to send request telemetry", exc_info=True)


def get_request_trace_context() -> RequestTraceContext | None:
    """Return the active request trace context, or None when unbound."""
    return _request_context_var.get()


def set_request_span_attributes(attributes: Mapping[str, str | int | float]) -> None:
    """Add attributes to the entry request span.

    Args:
        attributes: Attribute key and scalar value pairs to attach.
    """
    request_context = _request_context_var.get()
    if request_context is not None:
        request_context.span_attributes.update(attributes)


@contextmanager
def start_span(
    name: str,
    *,
    attributes: Mapping[str, str | int | float] | None = None,
    kind: SpanKind = SpanKind.INTERNAL,
) -> Iterator[Span]:
    """Start a span as the current span for the duration of the block.

    Args:
        name: Span name.
        attributes: Optional initial scalar attributes.
        kind: OpenTelemetry span kind.

    Yields:
        The started span.
    """
    tracer = get_tracer(_TRACER_NAME)
    with tracer.start_as_current_span(name, kind=kind, attributes=attributes) as span:
        yield span


def set_current_span_attributes(attributes: Mapping[str, str | int | float]) -> None:
    """Attach attributes to the currently active span when recording.

    Args:
        attributes: Attribute key and scalar value pairs to attach.
    """
    span = _get_active_recording_span()
    if span is None:
        return
    for key, value in attributes.items():
        span.set_attribute(key, value)


def record_exception(error: BaseException) -> None:
    """Record an exception on the current span and set its status to error.

    Args:
        error: Exception to attach to the active span.
    """
    span = _get_active_recording_span()
    if span is None:
        return
    span.record_exception(error)
    description = traceback.format_exception_only(type(error), error)[-1].strip()
    span.set_status(Status(StatusCode.ERROR, description))
