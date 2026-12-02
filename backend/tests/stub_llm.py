"""Scripted LLM used ONLY by automated tests to create reproducible timing/failure conditions (slow first token,
API errors). The application itself always uses the real GeminiStreamingAdapter."""
from __future__ import annotations

import asyncio

from app.llm.gemini import LLMError


class ScriptedLLM:
    name = "scripted"
    model = "scripted-test-llm"

    def __init__(self, ttft_s: float = 0.25, token_s: float = 0.02, fail: bool = False, reply: str | None = None):
        self.ttft_s, self.token_s, self.fail, self.reply = ttft_s, token_s, fail, reply
        self.requests: list[str] = []
        self.cancelled = 0
        self.completed = 0

    async def stream(self, history, user_text):
        self.requests.append(user_text)
        try:
            await asyncio.sleep(self.ttft_s)
            if self.fail:
                raise LLMError("Gemini request failed: 503 UNAVAILABLE (scripted)")
            text = self.reply or f"Sure. You said: {user_text}. That is all I have to say about it, really."
            for i in range(0, len(text), 6):
                yield text[i:i + 6]
                await asyncio.sleep(self.token_s)
            self.completed += 1
        except asyncio.CancelledError:
            self.cancelled += 1
            raise

    def start_keepalive(self):
        pass

    def stop_keepalive(self):
        pass

    async def close(self):
        pass
