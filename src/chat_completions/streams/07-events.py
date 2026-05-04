"""
Shows a streaming Chat Completions request with event callbacks.
Emits content and retry events while still returning the final accumulated
assistant content.
"""

from dataclasses import dataclass
import logging
import random
import sys
import time

import httpx
import openai
from openai import OpenAI


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatCompletionStreamConfig:
    model: str = "gpt-5.4"
    developer_message: str = "Answer clearly and briefly."
    example_prompt: str = "Tell me about DNS in a short paragraph"
    stream: bool = True
    include_usage: bool = True
    timeout_seconds: float = 30.0
    max_attempts: int = 4
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 8.0
    retryable_status_codes: frozenset[int] = frozenset({408, 409, 429})
    sdk_max_retries: int = 0
    log_level: int = logging.INFO
    log_format: str = "%(asctime)s %(levelname)s %(message)s"
    log_date_format: str = "%Y-%m-%d %H:%M:%S"

    def validate(self):
        if not self.model:
            raise ValueError("model must not be empty")
        if not self.developer_message:
            raise ValueError("developer_message must not be empty")
        if not self.example_prompt:
            raise ValueError("example_prompt must not be empty")
        if not self.stream:
            raise ValueError("stream must be true for this streaming example")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must be non-negative")
        if self.max_delay_seconds < 0:
            raise ValueError("max_delay_seconds must be non-negative")
        if self.sdk_max_retries < 0:
            raise ValueError("sdk_max_retries must be non-negative")
        if not self.retryable_status_codes:
            raise ValueError("retryable_status_codes must not be empty")
        if not self.log_format:
            raise ValueError("log_format must not be empty")
        if not self.log_date_format:
            raise ValueError("log_date_format must not be empty")


@dataclass
class StreamSummary:
    content: str = ""
    usage: object = None
    created: int | None = None
    finish_reason: str | None = None
    ttft_ms: float | None = None
    model: str | None = None
    chunk_count: int = 0
    content_chunk_count: int = 0


class ConsoleStreamEventHandler:
    def on_content_delta(self, content):
        print(content, end="", flush=True)

    def on_retry(self, exc, attempt, delay_seconds):
        print()
        logger.warning(
            (
                "Retryable OpenAI API error; discarding partial stream "
                "from failed attempt error_type=%s status=%s request_id=%s "
                "attempt=%s delay_seconds=%s"
            ),
            type(exc).__name__,
            getattr(exc, "status_code", None),
            getattr(exc, "request_id", None),
            attempt,
            round(delay_seconds, 2),
        )


def configure_logging(config):
    logging.basicConfig(
        level=config.log_level,
        format=config.log_format,
        datefmt=config.log_date_format,
    )


def format_usage_for_log(usage):
    if usage is None:
        return "usage=None"

    usage_fields = []

    for key, value in usage.model_dump().items():
        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                usage_fields.append(f"usage_{key}_{nested_key}={nested_value}")
        else:
            usage_fields.append(f"usage_{key}={value}")

    return " ".join(usage_fields)


def log_openai_error(message, exc):
    logger.error(
        "%s error_type=%s status=%s request_id=%s",
        message,
        type(exc).__name__,
        getattr(exc, "status_code", None),
        getattr(exc, "request_id", None),
    )


def raise_openai_error(message, exc):
    log_openai_error(message, exc)
    raise RuntimeError(
        f"{message} status={getattr(exc, 'status_code', None)}, "
        f"request_id={getattr(exc, 'request_id', None)}"
    ) from exc


def is_retryable_error(exc, config):
    if isinstance(exc, httpx.TransportError):
        return True

    if isinstance(exc, openai.APIConnectionError):
        return True

    if isinstance(exc, openai.APIStatusError):
        return (
            exc.status_code in config.retryable_status_codes or exc.status_code >= 500
        )

    return False


def backoff_delay_seconds(attempt, base_delay_seconds, max_delay_seconds):
    exponential_delay = base_delay_seconds * (2 ** (attempt - 1))
    capped_delay = min(exponential_delay, max_delay_seconds)
    return random.uniform(0, capped_delay)


def chat_completion_messages(config, prompt):
    return [
        {
            "role": "developer",
            "content": config.developer_message,
        },
        {"role": "user", "content": prompt},
    ]


def collect_stream_summary(stream, start, event_handler):
    summary = StreamSummary()

    for chunk in stream:
        summary.chunk_count += 1
        summary.created = chunk.created
        summary.model = chunk.model

        if chunk.usage is not None:
            summary.usage = chunk.usage

        for choice in chunk.choices:
            if choice.finish_reason:
                summary.finish_reason = choice.finish_reason

            chunk_content = choice.delta.content
            if chunk_content:
                if summary.ttft_ms is None:
                    summary.ttft_ms = round((time.perf_counter() - start) * 1000, 2)

                summary.content += chunk_content
                summary.content_chunk_count += 1
                if event_handler is not None:
                    event_handler.on_content_delta(chunk_content)

    return summary


def summarize_stream_response(stream, start, attempt, event_handler):
    print()
    summary = collect_stream_summary(stream, start, event_handler)
    print("\n\n")

    total_stream_latency_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        (
            "Streaming chat completion received request_id=%s model=%s "
            "created=%s finish_reason=%s total_stream_latency_ms=%s "
            "ttft_ms=%s chunk_count=%s content_chunk_count=%s "
            "content_length=%s attempt_count=%s %s"
        ),
        stream.response.headers.get("x-request-id"),
        summary.model,
        summary.created,
        summary.finish_reason,
        total_stream_latency_ms,
        summary.ttft_ms,
        summary.chunk_count,
        summary.content_chunk_count,
        len(summary.content),
        attempt,
        format_usage_for_log(summary.usage),
    )

    return {
        "content": summary.content,
    }


class OpenAIClient:
    def __init__(self, config=None, event_handler=None):
        self.config = config or ChatCompletionStreamConfig()
        self.event_handler = event_handler
        self.client = OpenAI(
            max_retries=self.config.sdk_max_retries,
            timeout=self.config.timeout_seconds,
        )
        logger.info(
            (
                "Using OpenAI client configuration model=%s max_attempts=%s "
                "base_delay_seconds=%s max_delay_seconds=%s timeout_seconds=%s "
                "sdk_max_retries=%s stream=%s include_usage=%s"
            ),
            self.config.model,
            self.config.max_attempts,
            self.config.base_delay_seconds,
            self.config.max_delay_seconds,
            self.config.timeout_seconds,
            self.config.sdk_max_retries,
            self.config.stream,
            self.config.include_usage,
        )

    def create_completion_stream(self, prompt):
        start = time.perf_counter()
        logger.info(
            "Sending streaming chat completion request model=%s prompt_length=%s",
            self.config.model,
            len(prompt),
        )

        for attempt in range(1, self.config.max_attempts + 1):
            try:
                stream = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=chat_completion_messages(self.config, prompt),
                    stream=self.config.stream,
                    stream_options={"include_usage": self.config.include_usage},
                )
                return summarize_stream_response(
                    stream,
                    start,
                    attempt,
                    self.event_handler,
                )

            except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                raise_openai_error("Authentication or permission issue", exc)
            except (openai.BadRequestError, openai.UnprocessableEntityError) as exc:
                raise_openai_error("Malformed request", exc)
            except openai.NotFoundError as exc:
                raise_openai_error("Resource not found", exc)
            except httpx.TransportError as exc:
                # A stream can fail after partial content has already been emitted.
                # Retrying starts a fresh request and rebuilds the returned content
                # from scratch; callers may need to clear or replace visible partial
                # output in a UI.
                self.handle_retryable_error(exc, attempt)
            except openai.APIError as exc:
                self.handle_retryable_error(exc, attempt)

    def handle_retryable_error(self, exc, attempt):
        if not is_retryable_error(exc, self.config):
            raise_openai_error("Non-retryable OpenAI API error", exc)

        if attempt == self.config.max_attempts:
            logger.error(
                (
                    "OpenAI API retry attempts exhausted error_type=%s "
                    "status=%s request_id=%s attempts=%s"
                ),
                type(exc).__name__,
                getattr(exc, "status_code", None),
                getattr(exc, "request_id", None),
                attempt,
            )
            raise RuntimeError(
                f"Retryable OpenAI API error after {attempt} attempts: {exc}"
            ) from exc

        delay_seconds = backoff_delay_seconds(
            attempt,
            self.config.base_delay_seconds,
            self.config.max_delay_seconds,
        )

        if self.event_handler is not None:
            self.event_handler.on_retry(exc, attempt, delay_seconds)
        time.sleep(delay_seconds)


def main():
    config = ChatCompletionStreamConfig()
    config.validate()
    configure_logging(config)
    event_handler = ConsoleStreamEventHandler()
    response = OpenAIClient(config, event_handler).create_completion_stream(
        config.example_prompt
    )
    return response


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
