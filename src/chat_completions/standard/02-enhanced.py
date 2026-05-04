"""
Shows a non-streaming Chat Completions request with basic safeguards.
Adds latency, response identifiers, and content measurements.
Groups common OpenAI SDK errors into practical failure categories.
"""

import sys
import time
import openai
from openai import OpenAI


class OpenAIClient:
    def __init__(self):
        self.client = OpenAI()

    def create_completion(self, prompt):
        start = time.perf_counter()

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

            return {
                "content": content,
                "content_length": len(content),
                "finish_reason": response.choices[0].finish_reason,
                "id": response.id,
                "created": response.created,
                "total_latency_ms": total_latency_ms,
                "model": response.model,
                "request_id": response._request_id,
                "usage": response.usage.model_dump() if response.usage else None,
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
        response = OpenAIClient().create_completion("Tell me about DNS in one sentence")
        print(response)
    except RuntimeError as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
