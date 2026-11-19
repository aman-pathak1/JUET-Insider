
import os
from typing import Iterator

from dotenv import load_dotenv
from groq import Groq

load_dotenv()


class JUETLLM:
    def __init__(
        self,
        model: str = "openai/gpt-oss-120b",
        temperature: float = 0.3,
    ):
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env")

        self.client = Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature

    def chat_completion(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str = "auto",
        max_tokens: int = 1200,
    ):
        request = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_completion_tokens": max_tokens,
        }

        if tools:
            request["tools"] = tools
            request["tool_choice"] = tool_choice

        return self.client.chat.completions.create(**request)

    def generate(self, prompt: str, max_tokens: int = 500) -> str:
        response = self.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )

        message = response.choices[0].message

        print("FINISH REASON:", response.choices[0].finish_reason)
        print("MESSAGE CONTENT:", repr(message.content))
        print("REASONING:", repr(getattr(message, "reasoning", None)))

        return (message.content or "").strip()

    def stream_messages(
        self,
        messages: list[dict],
        max_tokens: int = 1200,
    ) -> Iterator[str]:
        response_stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_completion_tokens=max_tokens,
            stream=True,
        )

        for chunk in response_stream:
            if not chunk.choices:
                continue

            content = getattr(chunk.choices[0].delta, "content", None)

            if content:
                yield content

    def stream(
        self,
        prompt: str,
        max_tokens: int = 1200,
    ) -> Iterator[str]:
        yield from self.stream_messages(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
