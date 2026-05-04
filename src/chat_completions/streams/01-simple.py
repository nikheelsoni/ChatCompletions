"""
Shows the simplest streaming Chat Completions request.
Collects streamed text deltas into one final assistant message.
Includes usage and basic response metadata from the stream.
"""

from openai import OpenAI


class OpenAIClient:
    def __init__(self):
        self.client = OpenAI()

    def create_completion_stream(self):
        stream = self.client.chat.completions.create(
            model="gpt-5.4",
            messages=[
                {"role": "developer", "content": "You answer technical questions"},
                {"role": "user", "content": "Explain DNS in one sentence"},
            ],
            stream=True,
            stream_options={"include_usage": True},
        )

        content = ""
        usage = None
        finish_reason = None
        model = None

        for chunk in stream:
            model = chunk.model

            if chunk.usage is not None:
                usage = chunk.usage.model_dump()

            for choice in chunk.choices:
                if choice.finish_reason:
                    finish_reason = choice.finish_reason

                chunk_content = choice.delta.content
                if chunk_content:
                    content += chunk_content

        return {
            "content": content,
            "finish_reason": finish_reason,
            "model": model,
            "request_id": stream.response.headers.get("x-request-id"),
            "usage": usage if usage else None,
        }


if __name__ == "__main__":
    response = OpenAIClient().create_completion_stream()
    print(response)
