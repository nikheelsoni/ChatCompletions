"""
Shows a streaming Chat Completions request with simple console logging.
Adds latency, chunk counts, request metadata, content measurements, and log messages.
Groups common OpenAI SDK errors into practical failure categories.
"""

import logging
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


class OpenAIClient:
    def __init__(self):
        self.client = OpenAI()
        logger.info("Using default OpenAI client configuration from environment")

    def create_completion_stream(self, prompt):
        start = time.perf_counter()
        logger.info(
            "Sending streaming chat completion request model=%s prompt_length=%s",
            "gpt-5.4",
            len(prompt),
        )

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
                    "content_length=%s %s"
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
                f"Malformed request status={exc.status_code}, request_id={exc.request_id}"
            ) from exc
        except openai.RateLimitError as exc:
            log_openai_error("Rate limited", exc)
            raise RuntimeError(
                f"Rate limited status={exc.status_code}, request_id={exc.request_id}"
            ) from exc
        except openai.APIError as exc:
            logger.error(
                "OpenAI API error error_type=%s error=%s",
                type(exc).__name__,
                exc,
            )
            raise RuntimeError(f"OpenAI API error: {exc}") from exc


if __name__ == "__main__":
    try:
        response = OpenAIClient().create_completion_stream(
            "Tell me about DNS in one sentence"
        )
        print(response)
    except RuntimeError as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
