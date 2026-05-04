"""
Shows a non-streaming Chat Completions request with simple console logging.
Adds latency, response identifiers, content measurements, and basic log messages.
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

    def create_completion(self, prompt):
        start = time.perf_counter()
        logger.info(
            "Sending chat completion request model=%s prompt_length=%s",
            "gpt-5.4",
            len(prompt),
        )

        try:
            response = self.client.chat.completions.create(
                model="gpt-5.4",
                messages=[
                    {"role": "developer", "content": "Answer clearly and briefly."},
                    {"role": "user", "content": prompt},
                ],
            )

            total_latency_ms = round((time.perf_counter() - start) * 1000, 2)
            content = response.choices[0].message.content
            finish_reason = response.choices[0].finish_reason
            content_length = len(content)
            usage_log = format_usage_for_log(response.usage)

            logger.info(
                (
                    "Chat completion received id=%s request_id=%s model=%s "
                    "created=%s finish_reason=%s latency_ms=%s "
                    "content_length=%s %s"
                ),
                response.id,
                response._request_id,
                response.model,
                response.created,
                finish_reason,
                total_latency_ms,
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
        response = OpenAIClient().create_completion("Tell me about DNS in one sentence")
        print(response)
    except RuntimeError as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
