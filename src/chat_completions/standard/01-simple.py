"""
Shows the simplest non-streaming Chat Completions request.
Uses the default OpenAI client configuration from the environment.
Prints the assistant content plus minimal response metadata.
"""

from openai import OpenAI


class OpenAIClient:
    def __init__(self):
        self.client = OpenAI()

    def create_completion(self):
        response = self.client.chat.completions.create(
            model="gpt-5.4",
            messages=[
                {"role": "developer", "content": "You are a concise assistant."},
                {"role": "user", "content": "Explain HTTP 429 in one sentence."},
            ],
        )

        return {
            "content": response.choices[0].message.content,
            "finish_reason": response.choices[0].finish_reason,
            "model": response.model,
            "request_id": response._request_id,
            "usage": response.usage.model_dump() if response.usage else None,
        }


if __name__ == "__main__":
    response = OpenAIClient().create_completion()
    print(response)
