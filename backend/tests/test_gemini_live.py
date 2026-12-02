"""Live Gemini checks (real API). Skipped when GEMINI_API_KEY is not configured."""
import asyncio
import time

import pytest

from app.config import Settings
from app.llm.base import ChatMessage
from app.llm.gemini import GeminiStreamingAdapter, LLMError

S = Settings()
pytestmark = pytest.mark.skipif(not S.gemini_api_key, reason="GEMINI_API_KEY not set")


async def _adapter():
    a = GeminiStreamingAdapter(S.gemini_api_key, S.gemini_model, S.gemini_thinking_budget, S.gemini_max_output_tokens)
    await a.start()
    return a


async def test_model_selected_from_live_list_and_streams_incrementally():
    a = await _adapter()
    try:
        assert a.model in a.available_models
        t0 = time.perf_counter()
        chunks, first = [], None
        async for d in a.stream([], "Explain in three short sentences why the sky is blue."):
            if first is None:
                first = time.perf_counter() - t0
            chunks.append(d)
        assert len(chunks) >= 2, "expected incremental streaming (several chunks)"
        assert first is not None and first < 5.0
        text = "".join(chunks)
        assert "*" not in text and "#" not in text          # speech-friendly output
    finally:
        await a.close()


async def test_identity_and_english_reply_to_hindi():
    a = await _adapter()
    try:
        text = "".join([d async for d in a.stream([], "आप कौन हैं?")])
        assert "iris" in text.lower()
        assert not any("ऀ" <= ch <= "ॿ" for ch in text), "reply should be English"
    finally:
        await a.close()


async def test_cancellation_stops_stream():
    a = await _adapter()
    try:
        got = []

        async def consume():
            async for d in a.stream([], "Count slowly from one to two hundred in words."):
                got.append(d)
        task = asyncio.create_task(consume())
        while not got:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        n = len(got)
        await asyncio.sleep(0.5)
        assert len(got) == n
    finally:
        await a.close()


async def test_history_is_used():
    a = await _adapter()
    try:
        hist = [ChatMessage("user", "My name is Arjun."), ChatMessage("assistant", "Nice to meet you, Arjun.")]
        text = "".join([d async for d in a.stream(hist, "What is my name?")])
        assert "arjun" in text.lower()
    finally:
        await a.close()


async def test_invalid_model_is_a_clear_error():
    a = GeminiStreamingAdapter(S.gemini_api_key, "gemini-does-not-exist")
    with pytest.raises(LLMError, match="not available"):
        await a.start()
    await a.close()
