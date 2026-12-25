"""Report the output of a model server to the request trace context."""

import json
import logging

from tiktoken import Encoding, get_encoding

from app.plugins.openai_api_formats.base import OpenAIAPIFormat
from app.plugins.utils import SSEByteDecoder
from app.telemetry.tracing import RequestTraceContext

__all__ = ["OutputReporter", "count_tokens", "load_tokenizer"]

_logger = logging.getLogger(__name__)


def load_tokenizer() -> Encoding:
    """Load the tokenizer, or return the one already loaded.

    Returns:
        The tokenizer used for all token estimates.
    """
    return get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Estimate how many tokens a text has.

    Args:
        text: The text to count.

    Returns:
        The estimated token count.
    """
    return len(load_tokenizer().encode(text, allowed_special="all"))


class OutputReporter:
    """Reports the text, usage and model of one answer."""

    def __init__(
        self, api_format: OpenAIAPIFormat, request_context: RequestTraceContext
    ) -> None:
        """Create a reporter just before the answer is requested.

        Args:
            api_format: Wire format of the answer.
            request_context: Trace context of the client request.
        """
        self._api_format = api_format
        self._request_context = request_context
        self._retry_count = request_context.retry_count
        self._decoder = SSEByteDecoder()
        self._is_claimed = False

    def claim_output(self) -> None:
        """Ask to report this answer. Call it when the answer's headers arrive."""
        self._is_claimed = self._request_context.claim_output(self._retry_count)

    def report_chunk(self, chunk: bytes, is_final: bool) -> None:
        """Report one piece of the answer, if the claim was accepted.

        Args:
            chunk: Raw bytes from the model server.
            is_final: Whether this is the last piece.
        """
        if not self._is_claimed:
            return
        events = self._decoder.feed(chunk)
        if is_final:
            events += self._decoder.close()[0]
        for _event_type, data, _event_id, _raw_lines in events:
            if not data or data == "[DONE]":
                continue
            try:
                self._report_event(json.loads(data))
            except Exception:
                _logger.warning("Failed to report model output", exc_info=True)

    def _report_event(self, stream_event: dict) -> None:
        texts = self._api_format.extract_generated_texts(stream_event)
        self._request_context.record_output(
            self._retry_count,
            sum(count_tokens(text) for text in texts),
            self._api_format.extract_token_usage(stream_event),
            self._api_format.extract_response_model(stream_event),
        )
