"""Provider-neutral LLM streaming interface."""
from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, Protocol


@dataclass
class ChatMessage:
    role: str           # "user" | "assistant"
    text: str


class LLMProvider(Protocol):
    name: str
    model: str

    async def start(self) -> None: ...
    async def close(self) -> None: ...
    def stream(self, history: list[ChatMessage], user_text: str) -> AsyncIterator[str]: ...
