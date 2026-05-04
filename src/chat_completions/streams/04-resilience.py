"""
Shows a streaming Chat Completions request with logging and explicit retries.
Adds bounded random exponential backoff for transient API failures.
Stops retrying after a maximum attempt count so rate limits do not get worse.
Disables the SDK's built-in retries so this example's retry policy is visible.

Common OpenAI API and SDK failures:
- APIConnectionError: Could not connect to OpenAI; check network, proxy, SSL,
  and firewall settings, then retry after a brief wait.
- APITimeoutError / 408: The request timed out; retry with backoff or increase
  the request timeout for long-running work.
- 400 BadRequestError: The request is malformed or missing required fields;
  fix the request before retrying.
- 401 AuthenticationError: The API key or token is invalid, expired, revoked,
  or not in the right organization; fix credentials before retrying.
- 403 PermissionDeniedError: The key, organization, project, region, or resource
  lacks access; fix permissions or request context before retrying.
- 404 NotFoundError: The requested resource does not exist; verify the resource
  identifier before retrying.
- 409 ConflictError: The resource is locked or was changed by another request;
  retry with backoff when the operation is safe to repeat.
- 422 UnprocessableEntityError: The request is valid JSON but cannot be
  processed; inspect the message and adjust the input before retrying.
- 429 RateLimitError: You are sending requests too quickly or exceeded quota;
  pace requests and retry rate-limit cases with bounded exponential backoff.
- 500+ InternalServerError: OpenAI had a server-side issue; retry with bounded
  exponential backoff and contact support if it persists.
- 503 overloaded / slow down: Service capacity or sudden traffic ramp issue;
  reduce request rate and retry gradually with backoff.
"""

import logging
import random
import sys
import time

import openai
from openai import OpenAI


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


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
        exc.status_code,
        exc.request_id,
    )


def is_retryable_error(exc):
    if isinstance(exc, openai.APIConnectionError):
        return True

    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in {408, 409, 429} or exc.status_code >= 500

    return False


def backoff_delay_seconds(attempt, base_delay_seconds, max_delay_seconds):
    exponential_delay = base_delay_seconds * (2 ** (attempt - 1))
    capped_delay = min(exponential_delay, max_delay_seconds)
    return random.uniform(0, capped_delay)


class OpenAIClient:
    def __init__(
        self,
        max_attempts=4,
        base_delay_seconds=0.5,
        max_delay_seconds=8.0,
        timeout_seconds=30.0,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must be non-negative")
        if max_delay_seconds < 0:
            raise ValueError("max_delay_seconds must be non-negative")

        sdk_max_retries = 0
        self.client = OpenAI(max_retries=sdk_max_retries, timeout=timeout_seconds)
        self.max_attempts = max_attempts
        self.base_delay_seconds = base_delay_seconds
        self.max_delay_seconds = max_delay_seconds
        logger.info(
            (
                "Using OpenAI client with explicit retry policy "
                "max_attempts=%s base_delay_seconds=%s max_delay_seconds=%s "
                "timeout_seconds=%s sdk_max_retries=%s"
            ),
            max_attempts,
            base_delay_seconds,
            max_delay_seconds,
            timeout_seconds,
            sdk_max_retries,
        )

    def create_completion_stream(self, prompt):
        start = time.perf_counter()
        logger.info(
            "Sending streaming chat completion request model=%s prompt_length=%s",
            "gpt-5.4",
            len(prompt),
        )

        for attempt in range(1, self.max_attempts + 1):
            try:
                stream = self.client.chat.completions.create(
                    model="gpt-5.4",
                    messages=[
                        {"role": "developer", "content": "Answer clearly and briefly."},
                        {"role": "user", "content": prompt},
                    ],
                    stream=True,
                    stream_options={"include_usage": True},
                )

                content = ""
                usage = None
                created = None
                finish_reason = None
                ttft_ms = None
                model = None
                chunk_count = 0
                content_chunk_count = 0

                for chunk in stream:
                    chunk_count += 1
                    created = chunk.created
                    model = chunk.model

                    if chunk.usage is not None:
                        usage = chunk.usage

                    for choice in chunk.choices:
                        if choice.finish_reason:
                            finish_reason = choice.finish_reason

                        chunk_content = choice.delta.content
                        if chunk_content:
                            if ttft_ms is None:
                                ttft_ms = round((time.perf_counter() - start) * 1000, 2)

                            content += chunk_content
                            content_chunk_count += 1

                total_stream_latency_ms = round((time.perf_counter() - start) * 1000, 2)
                content_length = len(content)
                usage_log = format_usage_for_log(usage)

                logger.info(
                    (
                        "Streaming chat completion received request_id=%s model=%s "
                        "created=%s finish_reason=%s total_stream_latency_ms=%s "
                        "ttft_ms=%s chunk_count=%s content_chunk_count=%s "
                        "content_length=%s attempt_count=%s %s"
                    ),
                    stream.response.headers.get("x-request-id"),
                    model,
                    created,
                    finish_reason,
                    total_stream_latency_ms,
                    ttft_ms,
                    chunk_count,
                    content_chunk_count,
                    content_length,
                    attempt,
                    usage_log,
                )

                return {
                    "content": content,
                }

            except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                log_openai_error("Authentication or permission issue", exc)
                raise RuntimeError(
                    f"Authentication or permission issue status={exc.status_code}, "
                    f"request_id={exc.request_id}"
                ) from exc
            except (openai.BadRequestError, openai.UnprocessableEntityError) as exc:
                log_openai_error("Malformed request", exc)
                raise RuntimeError(
                    f"Malformed request status={exc.status_code}, "
                    f"request_id={exc.request_id}"
                ) from exc
            except openai.NotFoundError as exc:
                log_openai_error("Resource not found", exc)
                raise RuntimeError(
                    f"Resource not found status={exc.status_code}, "
                    f"request_id={exc.request_id}"
                ) from exc
            except openai.APIError as exc:
                if not is_retryable_error(exc):
                    logger.error(
                        "Non-retryable OpenAI API error error_type=%s error=%s",
                        type(exc).__name__,
                        exc,
                    )
                    raise RuntimeError(
                        f"Non-retryable OpenAI API error: {exc}"
                    ) from exc

                if attempt == self.max_attempts:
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
                    self.base_delay_seconds,
                    self.max_delay_seconds,
                )

                logger.warning(
                    (
                        "Retryable OpenAI API error; discarding partial stream "
                        "from failed attempt error_type=%s status=%s request_id=%s "
                        "attempt=%s max_attempts=%s delay_seconds=%s"
                    ),
                    type(exc).__name__,
                    getattr(exc, "status_code", None),
                    getattr(exc, "request_id", None),
                    attempt,
                    self.max_attempts,
                    round(delay_seconds, 2),
                )

                time.sleep(delay_seconds)


if __name__ == "__main__":
    try:
        response = OpenAIClient().create_completion_stream(
            "Tell me about DNS in one sentence"
        )
        print(response)
    except RuntimeError as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
