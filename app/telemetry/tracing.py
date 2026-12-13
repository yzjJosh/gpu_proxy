"""Span creation, W3C context extraction, and request trace contexts."""

from __future__ import annotations

import abc
import logging
import traceback
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Protocol

from opentelemetry import context, trace
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.propagators.composite import CompositePropagator
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from app.telemetry.setup import get_tracer, is_enabled

__all__ = [
    "AttemptTraceContext",
    "RequestTraceContext",
    "UpstreamDispatchObserver",
    "get_attempt_trace_context",
    "get_request_trace_context",
    "record_exception",
    "set_current_span_attributes",
    "set_request_span_attributes",
    "start_span",
    "use_attempt_trace_context",
    "use_extracted_trace_context",
    "use_request_trace_context",
]

_logger = logging.getLogger("telemetry")

_TRACER_NAME = "gpu_proxy"
_TRACE_HEADER_NAMES = frozenset({"traceparent", "tracestate", "baggage"})
_PROPAGATOR = CompositePropagator([TraceContextTextMapPropagator(), W3CBaggagePropagator()])


class UpstreamDispatchObserver(Protocol):
    """Callback interface notified around each upstream HTTP dispatch."""

    @abc.abstractmethod
    def on_upstream_start(self, upstream_role: str) -> None:
        """Handle the start of an upstream HTTP call.

        Args:
            upstream_role: Role of the upstream endpoint, target or backup.
        """
        ...

    @abc.abstractmethod
    def on_upstream_end(
        self,
        status_code: int | None,
        error_message: str | None,
        is_cancelled: bool,
    ) -> None:
        """Handle the completion of an upstream HTTP call.

        Args:
            status_code: HTTP status code received from upstream, or None.
            error_message: Failure description when upstream errored, or None.
            is_cancelled: True when the call ended via cancellation.
        """
        ...


@dataclass
class RequestTraceContext:
    """Shared request-wide routing and admission facts across internal hops."""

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
    resolved_model: str | None = None
    final_attempt_index: int = -1
    explicit_status_code: int | None = None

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

    def _advance_attempt(self, attempt_index: int) -> None:
        if attempt_index > self.final_attempt_index:
            self.final_attempt_index = attempt_index
            self.route_target = None
            self.gate_decision = None
            self.gate_reason = None

    def record_routing(
        self,
        attempt_index: int,
        *,
        route_target: str | None = None,
        gate_decision: str | None = None,
        gate_reason: str | None = None,
        has_fallback_triggered: bool = False,
    ) -> None:
        """Update routing outcome for the latest attempt.

        Args:
            attempt_index: Zero-based attempt number for this update.
            route_target: Final upstream route, target, backup, or error.
            gate_decision: Gate outcome, target, backup, bypass, or cancelled.
            gate_reason: Reason for the gate decision.
            has_fallback_triggered: True when target failed over to backup.
        """
        if has_fallback_triggered:
            self.has_fallback_triggered = True
        if attempt_index < self.final_attempt_index:
            return
        self._advance_attempt(attempt_index)
        if route_target is not None:
            self.route_target = route_target
        if gate_decision is not None:
            self.gate_decision = gate_decision
        if gate_reason is not None:
            self.gate_reason = gate_reason

    def record_model(self, attempt_index: int, model: str) -> None:
        """Record the resolved model name for the latest attempt.

        Args:
            attempt_index: Zero-based attempt number for this update.
            model: Model identifier observed on the LLM call.
        """
        if not model or attempt_index < self.final_attempt_index:
            return
        self._advance_attempt(attempt_index)
        self.resolved_model = model


@dataclass
class AttemptTraceContext:
    """Isolated per-attempt tracing state and upstream dispatch observers."""

    attempt_index: int = 0
    abort_reason: str | None = None
    _observers: list[UpstreamDispatchObserver] = field(default_factory=list)

    def add_upstream_observer(self, observer: UpstreamDispatchObserver) -> None:
        """Register an observer for upstream HTTP dispatch events.

        Args:
            observer: Observer notified on upstream start and end.
        """
        self._observers.append(observer)

    def notify_upstream_start(self, upstream_role: str) -> None:
        """Notify registered observers that an upstream HTTP call is starting.

        Args:
            upstream_role: Role of the upstream endpoint, target or backup.
        """
        for observer in list(self._observers):
            try:
                observer.on_upstream_start(upstream_role)
            except Exception as exc:
                _logger.warning("Upstream start observer failed: %s", exc)

    def notify_upstream_end(
        self,
        status_code: int | None,
        error_message: str | None,
        is_cancelled: bool,
    ) -> None:
        """Notify registered observers that an upstream HTTP call has finished.

        Args:
            status_code: HTTP status code received from upstream, or None.
            error_message: Failure description when upstream errored, or None.
            is_cancelled: True when the call ended via cancellation.
        """
        for observer in reversed(list(self._observers)):
            try:
                observer.on_upstream_end(status_code, error_message, is_cancelled)
            except Exception as exc:
                _logger.warning("Upstream end observer failed: %s", exc)


_request_context_var: ContextVar[RequestTraceContext | None] = ContextVar(
    "gpu_proxy_request_trace_context", default=None
)
_attempt_context_var: ContextVar[AttemptTraceContext | None] = ContextVar(
    "gpu_proxy_attempt_trace_context", default=None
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
    """Bind a request trace context for the duration of the block.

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
    finally:
        _request_context_var.reset(token)


def get_request_trace_context() -> RequestTraceContext | None:
    """Return the active request trace context, or None when unbound."""
    return _request_context_var.get()


def set_request_span_attributes(attributes: Mapping[str, str | int | float]) -> None:
    """Attach attributes directly to the active entry request span.

    Args:
        attributes: Attribute key and scalar value pairs to attach.
    """
    if not is_enabled():
        return
    request_context = _request_context_var.get()
    if request_context is None or not request_context.request_span.is_recording():
        return
    for key, value in attributes.items():
        request_context.request_span.set_attribute(key, value)


@contextmanager
def use_attempt_trace_context(attempt_index: int = 0) -> Iterator[AttemptTraceContext]:
    """Bind a fresh attempt trace context for the duration of the block.

    Args:
        attempt_index: Zero-based attempt number.

    Yields:
        The bound attempt trace context.
    """
    attempt_context = AttemptTraceContext(attempt_index=attempt_index)
    token = _attempt_context_var.set(attempt_context)
    try:
        yield attempt_context
    finally:
        _attempt_context_var.reset(token)


def get_attempt_trace_context() -> AttemptTraceContext | None:
    """Return the active attempt trace context, or None when unbound."""
    return _attempt_context_var.get()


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
