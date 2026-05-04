"""
Shows a streaming Chat Completions request with basic safeguards.
Adds latency, chunk counts, request metadata, and content measurements.
Groups common OpenAI SDK errors into practical failure categories.
"""

import sys
import time
import openai
from openai import OpenAI


class OpenAIClient:
    def __init__(self):
        self.client = OpenAI()

    def create_completion_stream(self, prompt):
        start = time.perf_counter()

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
                    usage = chunk.usage.model_dump()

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

            return {
                "content": content,
                "content_length": len(content),
                "finish_reason": finish_reason,
                "created": created,
                "total_stream_latency_ms": total_stream_latency_ms,
                "ttft_ms": ttft_ms,
                "chunk_count": chunk_count,
                "content_chunk_count": content_chunk_count,
                "model": model,
                "request_id": stream.response.headers.get("x-request-id"),
                "usage": usage if usage else None,
            }

        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise RuntimeError(
                f"Authentication or permission issue status={exc.status_code}, "
                f"request_id={exc.request_id}"
            ) from exc
        except (openai.BadRequestError, openai.UnprocessableEntityError) as exc:
            raise RuntimeError(
                f"Malformed request status={exc.status_code}, request_id={exc.request_id}"
            ) from exc
        except openai.RateLimitError as exc:
            raise RuntimeError(
                f"Rate limited status={exc.status_code}, request_id={exc.request_id}"
            ) from exc
        except openai.APIError as exc:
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
