"""Tests for W3C trace extraction, request and attempt contexts, and span helpers."""

from __future__ import annotations

import asyncio
from typing import override

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from app.telemetry.setup import shutdown_telemetry
from app.telemetry.tracing import (
    UpstreamDispatchObserver,
    get_attempt_trace_context,
    get_request_trace_context,
    record_exception,
    set_current_span_attributes,
    set_request_span_attributes,
    start_span,
    use_attempt_trace_context,
    use_extracted_trace_context,
    use_request_trace_context,
)
from tests.app.conftest import format_parent_span_id_hex

_SAMPLE_TRACE_ID_HEX = "4bf92f3577b34da6a3ce929d0e0e4736"
_SAMPLE_PARENT_SPAN_ID_HEX = "00f067aa0ba902b7"
_SAMPLE_TRACEPARENT = f"00-{_SAMPLE_TRACE_ID_HEX}-{_SAMPLE_PARENT_SPAN_ID_HEX}-01"
_INITIAL_REMAINING_VRAM_MIB = 16384
_LATER_REMAINING_VRAM_MIB = 8192
_FIRST_QUEUE_WAIT_MS = 12.5
_SECOND_QUEUE_WAIT_MS = 7.5
_NEGATIVE_QUEUE_WAIT_MS = -5.0
_HTTP_OK = 200
_HTTP_BAD_GATEWAY = 502


class _RecordingObserver(UpstreamDispatchObserver):
    """Test observer that appends start and end notifications to a shared log."""

    def __init__(self, label: str, log: list[str], *, should_raise: bool = False) -> None:
        self._label = label
        self._log = log
        self._should_raise = should_raise

    @override
    def on_upstream_start(self, upstream_role: str) -> None:
        self._log.append(f"start:{self._label}:{upstream_role}")
        if self._should_raise:
            raise RuntimeError("start observer boom")

    @override
    def on_upstream_end(
        self,
        status_code: int | None,
        error_message: str | None,
        is_cancelled: bool,
    ) -> None:
        self._log.append(f"end:{self._label}:{status_code}:{error_message}:{is_cancelled}")
        if self._should_raise:
            raise RuntimeError("end observer boom")


class TestDisabledTracingNoOp:
    """Tracing helpers act as safe no-ops when telemetry is disabled."""

    async def test_helpers_are_noop_when_telemetry_is_disabled(self) -> None:
        """Span creation, context extraction, and attribute setters do nothing when disabled."""
        await shutdown_telemetry()
        with use_extracted_trace_context({"traceparent": _SAMPLE_TRACEPARENT}):
            with start_span(
                "noop.span", attributes={"sample.key": "value"}, kind=SpanKind.SERVER
            ) as span:
                assert span.is_recording() is False
                set_current_span_attributes({"current.attr": 1})
                record_exception(ValueError("ignored"))
                with use_request_trace_context("llm", span):
                    set_request_span_attributes({"request.attr": 2})
        assert get_request_trace_context() is None
        assert get_attempt_trace_context() is None


class TestW3CTraceExtraction:
    """W3C traceparent and tracestate headers link incoming spans to caller traces."""

    async def test_extracts_traceparent_and_tracestate_case_insensitively(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """Incoming mixed-case W3C headers set parent trace id, span id, and tracestate."""
        headers = {
            "Traceparent": _SAMPLE_TRACEPARENT,
            "TraceState": "vendor=opaque123",
        }
        with use_extracted_trace_context(headers):
            with start_span("gpu_proxy.request", kind=SpanKind.SERVER):
                pass

        finished = span_exporter.get_finished_spans()
        assert len(finished) == 1
        span = finished[0]
        assert format(span.context.trace_id, "032x") == _SAMPLE_TRACE_ID_HEX
        assert format_parent_span_id_hex(span) == _SAMPLE_PARENT_SPAN_ID_HEX
        assert span.context.trace_state.get("vendor") == "opaque123"

    async def test_missing_or_unrelated_headers_create_root_span(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """Requests without W3C trace headers start a root span with no parent."""
        with use_extracted_trace_context({"Host": "llm.local"}):
            with start_span("gpu_proxy.request", kind=SpanKind.SERVER):
                pass
        with use_extracted_trace_context(None):
            with start_span("gpu_proxy.second", kind=SpanKind.SERVER):
                pass

        finished = span_exporter.get_finished_spans()
        assert [span.name for span in finished] == ["gpu_proxy.request", "gpu_proxy.second"]
        assert finished[0].parent is None
        assert finished[1].parent is None


class TestRequestAndAttemptContexts:
    """RequestTraceContext and AttemptTraceContext isolate cross-hop and per-attempt state."""

    async def test_request_context_admission_queue_wait_and_high_water_mark_guards(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """Admission keeps initial snapshot, queue wait accumulates, and stale attempts do not overwrite."""
        with (
            start_span("gpu_proxy.request") as span,
            use_request_trace_context("llm-thinking", span) as request_context,
        ):
            assert get_request_trace_context() is request_context
            assert request_context.queue_wait_ms is None

            request_context.record_admission(
                "llm",
                service_state_at_entry="warm",
                effective_remaining_vram_mib=_INITIAL_REMAINING_VRAM_MIB,
            )
            request_context.record_admission(
                "llm-raw",
                service_state_at_entry="hot",
                effective_remaining_vram_mib=_LATER_REMAINING_VRAM_MIB,
            )
            assert request_context.leaf_service == "llm-raw"
            assert request_context.service_state_at_entry == "warm"
            assert (
                request_context.effective_remaining_vram_mib
                == _INITIAL_REMAINING_VRAM_MIB
            )

            request_context.record_queue_wait(_FIRST_QUEUE_WAIT_MS)
            request_context.record_queue_wait(_NEGATIVE_QUEUE_WAIT_MS)
            request_context.record_queue_wait(_SECOND_QUEUE_WAIT_MS)
            assert (
                request_context.queue_wait_ms
                == _FIRST_QUEUE_WAIT_MS + _SECOND_QUEUE_WAIT_MS
            )

            request_context.record_routing(
                0,
                route_target="target",
                gate_decision="target",
                gate_reason="hot_service_pass_through",
            )
            request_context.record_routing(
                1,
                route_target="backup",
                gate_decision="backup",
                gate_reason="timeout",
            )
            request_context.record_routing(
                0,
                route_target="error",
                gate_decision="cancelled",
                gate_reason="cancelled_in_queue",
                has_fallback_triggered=True,
            )
            assert request_context.final_attempt_index == 1
            assert request_context.route_target == "backup"
            assert request_context.gate_decision == "backup"
            assert request_context.gate_reason == "timeout"
            assert request_context.has_fallback_triggered is True

            request_context.record_model(1, "qwen-new")
            request_context.record_model(0, "qwen-stale")
            request_context.record_model(2, "")
            assert request_context.resolved_model == "qwen-new"
            assert request_context.final_attempt_index == 1

            request_context.record_model(2, "qwen-retry")
            assert request_context.final_attempt_index == 2
            assert request_context.resolved_model == "qwen-retry"
            assert request_context.route_target is None
            assert request_context.gate_decision is None
            assert request_context.gate_reason is None
        assert get_request_trace_context() is None
        assert [span.name for span in span_exporter.get_finished_spans()] == [
            "gpu_proxy.request"
        ]

    async def test_attempt_context_isolates_concurrent_tasks_and_observer_order(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """Each task snapshots its own AttemptTraceContext and isolates observer errors."""
        event_log: list[str] = []
        task_ready = asyncio.Event()
        release_task = asyncio.Event()

        async def _attempt_worker() -> tuple[int, str | None]:
            attempt_context = get_attempt_trace_context()
            if attempt_context is None:
                raise AssertionError("attempt context missing inside task")
            attempt_context.add_upstream_observer(
                _RecordingObserver("first", event_log, should_raise=True)
            )
            attempt_context.add_upstream_observer(
                _RecordingObserver("second", event_log)
            )
            attempt_context.notify_upstream_start("target")
            task_ready.set()
            await release_task.wait()
            attempt_context.notify_upstream_end(_HTTP_OK, None, False)
            return attempt_context.attempt_index, attempt_context.abort_reason

        with use_attempt_trace_context(attempt_index=0) as attempt_zero:
            worker_zero = asyncio.create_task(_attempt_worker())
        await task_ready.wait()
        attempt_zero.abort_reason = "loop_detection"

        with use_attempt_trace_context(attempt_index=1) as attempt_one:
            assert get_attempt_trace_context() is attempt_one
            assert attempt_one.attempt_index == 1
            assert attempt_one.abort_reason is None
            release_task.set()
            worker_index, worker_abort = await worker_zero

        assert worker_index == 0
        assert worker_abort == "loop_detection"
        assert event_log == [
            "start:first:target",
            "start:second:target",
            f"end:second:{_HTTP_OK}:None:False",
            f"end:first:{_HTTP_OK}:None:False",
        ]
        assert span_exporter.get_finished_spans() == ()


class TestSpanAttributeAndExceptionHelpers:
    """Span helpers target the right span and handle inactive states safely."""

    async def test_set_request_span_attributes_targets_entry_span_from_child(
        self, span_exporter: InMemorySpanExporter
    ) -> None:
        """set_request_span_attributes writes onto the entry span even inside a child span."""
        set_request_span_attributes({"ignored.outside": 1})
        set_current_span_attributes({"ignored.no_span": 1})
        record_exception(RuntimeError("ignored outside span"))

        with (
            start_span("gpu_proxy.request", kind=SpanKind.SERVER) as entry_span,
            use_request_trace_context("llm", entry_span),
        ):
            with start_span("gpu_proxy.child") as _child_span:
                set_current_span_attributes({"child.only": "yes"})
                set_request_span_attributes({"entry.attr": _HTTP_BAD_GATEWAY})
                record_exception(RuntimeError("child failure"))

        finished = span_exporter.get_finished_spans()
        assert [span.name for span in finished] == ["gpu_proxy.child", "gpu_proxy.request"]
        child_span, request_span = finished
        assert child_span.attributes["child.only"] == "yes"
        assert "entry.attr" not in child_span.attributes
        assert child_span.status.status_code == StatusCode.ERROR
        assert "RuntimeError: child failure" in (child_span.status.description or "")
        assert any(event.name == "exception" for event in child_span.events)

        assert request_span.attributes["entry.attr"] == _HTTP_BAD_GATEWAY
        assert "child.only" not in request_span.attributes
        assert request_span.status.status_code == StatusCode.UNSET
