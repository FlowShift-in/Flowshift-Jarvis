"""GeminiStreamingAdapter: Google Gen AI SDK (google-genai), async streaming text generation.

* One client for the process lifetime; its httpx AsyncClient keeps TLS connections alive between turns (long
  keep-alive expiry plus a light periodic ping while sessions are active), so turns do not pay a fresh handshake.
* The model is configurable (GEMINI_MODEL). When empty, the first model of GEMINI_PREFERENCE that this API key
  actually lists with generateContent support is chosen at startup (verified, not assumed).
* Lowest reasoning effort: thinking_level=MINIMAL for Gemini 3.x models, thinking_budget=GEMINI_THINKING_BUDGET (0)
  for 2.5 models.
* Cancellation: callers cancel the asyncio task consuming stream(); the async generator is closed, which closes
  the HTTP response stream. Late results are additionally rejected upstream by generation id.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncIterator, Optional

import httpx
from google import genai
from google.genai import types

from ..config import GEMINI_PREFERENCE
from ..tool_calling.schema import TOOL_SCHEMAS, ToolCall, parse_tool_call
from .base import ChatMessage
from .prompts import SYSTEM_INSTRUCTION, TECH_NOTE, TOOL_INSTRUCTION

log = logging.getLogger("iris.llm")


def _gemini_tools() -> list[types.Tool]:
    return [types.Tool(function_declarations=[
        types.FunctionDeclaration(
            name=spec["name"],
            description=spec["description"],
            parameters_json_schema=spec["parameters"],
        )
        for spec in TOOL_SCHEMAS
    ])]


class LLMError(RuntimeError):
    pass


class GeminiStreamingAdapter:
    name = "gemini"

    def __init__(self, api_key: str, model: str = "", thinking_budget: int = 0, max_output_tokens: int = 400,
                 temperature: float = 0.7):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set. Add it to the .env file in the project folder (it stays on the backend).")
        self.api_key = api_key
        self.requested_model = model
        self.model = model
        self.thinking_budget = thinking_budget
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.client: Optional[genai.Client] = None
        self._config: Optional[types.GenerateContentConfig] = None
        self._tool_config: Optional[types.GenerateContentConfig] = None
        self._keepalive: Optional[asyncio.Task] = None
        self.available_models: list[str] = []
        self.skipped: list[str] = []
        self.warm_ms: float | None = None

    # ---------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        limits = httpx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=300)
        try:
            import h2  # noqa: F401
            http2 = True
        except ImportError:
            http2 = False
        self.client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=30_000,
                                           async_client_args={"limits": limits, "http2": http2}),
        )
        names = await self._list_models()
        if self.requested_model:
            if self.requested_model not in names:
                raise LLMError(f"GEMINI_MODEL={self.requested_model!r} is not available to this API key. "
                               f"Available Flash models: {', '.join(n for n in names if 'flash' in n)[:500]}")
            candidates = [self.requested_model]
        else:
            candidates = [c for c in GEMINI_PREFERENCE if c in names]
            candidates += sorted((n for n in names if "flash" in n and n not in candidates and not any(
                x in n for x in ("tts", "image", "live", "audio", "embedding", "omni"))), reverse=True)
        if not candidates:
            raise LLMError("no Gemini Flash text model is available to this API key")
        # A model being *listed* is not enough (some listed models answer 404 "no longer available" or are
        # overloaded): each candidate is verified with a real streamed request, in preference order.
        self.skipped: list[str] = []
        for cand in candidates:
            self.model = cand
            for level in (types.ThinkingLevel.MINIMAL, types.ThinkingLevel.LOW):
                self._config = self._build_config(level)
                self._tool_config = self._build_config(level, with_tools=True)
                try:
                    self.warm_ms = await self.warm_up()
                    return
                except LLMError as e:
                    msg = str(e)
                    if "thinking level" in msg.lower() and level == types.ThinkingLevel.MINIMAL:
                        continue                       # this model needs at least LOW: retry once
                    self.skipped.append(f"{cand}: {msg[:120]}")
                    break
        raise LLMError("no Gemini model answered. " + " | ".join(self.skipped)[:900])

    async def _list_models(self) -> list[str]:
        try:
            names = []
            async for m in await self.client.aio.models.list(config={"page_size": 200}):
                actions = getattr(m, "supported_actions", None) or []
                if not actions or "generateContent" in actions:
                    names.append(m.name.removeprefix("models/"))
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"could not list Gemini models (check GEMINI_API_KEY / network): {e}") from e
        self.available_models = names
        return names

    def _build_config(self, level=None, *, with_tools: bool = False) -> types.GenerateContentConfig:
        if self.model.startswith("gemini-2"):
            thinking = types.ThinkingConfig(thinking_budget=self.thinking_budget)
        else:
            thinking = types.ThinkingConfig(thinking_level=level or types.ThinkingLevel.MINIMAL)
        instruction = SYSTEM_INSTRUCTION + "\n\n" + TECH_NOTE.format(model=self.model)
        if with_tools:
            instruction += "\n\n" + TOOL_INSTRUCTION
        return types.GenerateContentConfig(
            system_instruction=instruction,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
            thinking_config=thinking,
            tools=_gemini_tools() if with_tools else None,
        )

    async def warm_up(self) -> float:
        """One tiny streamed request: opens the pooled TLS connection and verifies streaming works end to end."""
        t = time.perf_counter()
        got = ""
        async for d in self.stream([], "Reply with the single word: ready"):
            got += d
        if not got.strip():
            raise LLMError("Gemini warm-up returned no text")
        return (time.perf_counter() - t) * 1000

    def start_keepalive(self, interval_s: float = 45.0) -> None:
        if self._keepalive is None or self._keepalive.done():
            self._keepalive = asyncio.create_task(self._ping_loop(interval_s))

    def stop_keepalive(self) -> None:
        if self._keepalive:
            self._keepalive.cancel()
            self._keepalive = None

    async def _ping_loop(self, interval_s: float) -> None:
        while True:
            await asyncio.sleep(interval_s)
            try:
                await self.client.aio.models.get(model=self.model)   # metadata call: keeps the connection warm
            except Exception as e:  # noqa: BLE001
                log.debug("keepalive ping failed: %s", e)

    async def close(self) -> None:
        self.stop_keepalive()
        if self.client is not None:
            try:
                await self.client.aio.aclose()
            except Exception:  # noqa: BLE001
                pass

    # ---------------------------------------------------------------- generation
    @staticmethod
    def _contents(history: list[ChatMessage], user_text: str) -> list[types.Content]:
        out = []
        for m in history:
            if m.text.strip():
                out.append(types.Content(role="user" if m.role == "user" else "model",
                                         parts=[types.Part.from_text(text=m.text)]))
        out.append(types.Content(role="user", parts=[types.Part.from_text(text=user_text)]))
        return out

    async def stream(self, history: list[ChatMessage], user_text: str) -> AsyncIterator[str]:
        async for item in self._stream_chunks(history, user_text, config=self._config):
            if isinstance(item, str):
                yield item

    async def stream_with_tools(self, history: list[ChatMessage], user_text: str) -> AsyncIterator[str | ToolCall]:
        config = self._tool_config or self._config
        async for item in self._stream_chunks(history, user_text, config=config):
            yield item

    async def _stream_chunks(
        self, history: list[ChatMessage], user_text: str, *, config: Optional[types.GenerateContentConfig]
    ) -> AsyncIterator[str | ToolCall]:
        if self.client is None or config is None:
            raise LLMError("Gemini client is not initialised")
        try:
            it = await self.client.aio.models.generate_content_stream(
                model=self.model, contents=self._contents(history, user_text), config=config)
            async for chunk in it:
                for cand in getattr(chunk, "candidates", None) or ():
                    content = getattr(cand, "content", None)
                    for part in getattr(content, "parts", None) or ():
                        if getattr(part, "thought", False):
                            continue
                        fc = getattr(part, "function_call", None)
                        if fc is not None:
                            if call := parse_tool_call(getattr(fc, "name", None), getattr(fc, "args", None)):
                                yield call
                                return
                        text = getattr(part, "text", None)
                        if text:
                            yield text
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"Gemini request failed: {e}") from e
