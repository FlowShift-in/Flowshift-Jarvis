import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import httpx
import numpy as np
import pytest

from app.config import Settings
from app.session.manager import SessionManager, Snapshot, Utterance
from app.tool_calling.controller import _news, _weather, run_tool
from app.tool_calling.schema import TOOL_SCHEMAS, News, ToolCall, ToolResult, parse_tool_call
from app.tool_calling.tool import find_tool


@pytest.mark.parametrize(("speech", "tool", "query"), [
    ("Iris, what's the weather in Mumbai?", "weather", "Mumbai"),
    ("Iris, show me the weather report for Mumbai", "weather", "Mumbai"),
    ("Hi Iris, what is the weather report in Delhi today?", "weather", "Delhi"),
    ("Yrus what is the weather in London", "weather", "London"),
    ("Iris search Python tutorial on YouTube", "youtube", "Python tutorial"),
    ("Search on YouTube for Python tutorial", "youtube", "Python tutorial"),
    ("Okay Iris, YouTube search lofi beats", "youtube", "lofi beats"),
    ("Play relaxing music on YouTube", "youtube", "relaxing music"),
    ("Could you show me the latest news about space?", "news", "space"),
    ("Show me the news report", "news", ""),
    ("Tell me the latest news report about AI", "news", "AI"),
    ("Show me the latest news", "news", ""),
])
def test_voice_command_arguments(speech, tool, query):
    assert find_tool(speech) == ToolCall(name=tool, query=query)


def test_tool_schema_parsing():
    assert {s["name"] for s in TOOL_SCHEMAS} == {"weather", "news", "youtube"}
    assert parse_tool_call("weather", {"query": "  Pune  "}) == ToolCall(name="weather", query="Pune")
    assert parse_tool_call("news", None) == ToolCall(name="news", query="")
    assert len(parse_tool_call("youtube", {"query": "x" * 300}).query) == 160
    assert parse_tool_call("unknown", {"query": "abc"}) is None


def test_regular_questions_do_not_trigger_tools():
    assert find_tool("How do I search YouTube for a video?") is None
    assert find_tool("What causes severe weather?") is None
    assert find_tool("What is the weather like in actually, tell me a joke instead.") is None


async def test_youtube_uses_default_browser(monkeypatch):
    def open_browser(url, new):
        assert new == 2
        assert urlsplit(url).netloc == "www.google.com"
        assert parse_qs(urlsplit(url).query) == {"q": ["site:youtube.com Python & C++"]}
        return True

    monkeypatch.setattr("app.tool_calling.controller.webbrowser.open", open_browser)
    reply = await run_tool(ToolCall(name="youtube", query="Python & C++"), open_browser=True)
    assert reply.data.opened


async def test_rate_limited_news_uses_fallback():
    def respond(request):
        if request.url.host == "api.gdeltproject.org":
            return httpx.Response(429)
        assert request.url.params["q"] == "space when:7d"
        return httpx.Response(200, text="""<rss><channel><item>
            <title>Observatory opens - Example Press</title>
            <link>https://news.google.com/story/1</link>
            <source>Example Press</source>
            <pubDate>Sun, 06 Dec 2026 09:00:00 GMT</pubDate>
        </item></channel></rss>""")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await _news(client, "space")
    assert result.data.source == "google"
    assert result.data.articles[0].title == "Observatory opens"
    assert result.data.articles[0].publisher == "Example Press"


async def test_weather_accepts_city_and_country_without_a_comma():
    def respond(request):
        if request.url.host == "geocoding-api.open-meteo.com":
            if request.url.params["name"] == "Mumbai, India":
                return httpx.Response(200, json={"results": [{
                    "name": "Mumbai", "country": "India", "latitude": 19, "longitude": 72,
                }]})
            return httpx.Response(200, json={})
        assert request.url.params["timezone"] == "auto"
        return httpx.Response(200, json={
            "current": {"time": "2026-12-06T21:45", "temperature_2m": 27, "apparent_temperature": 28,
                        "relative_humidity_2m": 52, "wind_speed_10m": 9, "weather_code": 0, "is_day": 0},
            "daily": {"time": ["2026-12-06"], "weather_code": [0],
                      "temperature_2m_max": [33], "temperature_2m_min": [23]},
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await _weather(client, "Mumbai India")
    assert result.data.location == "Mumbai, India"
    assert result.data.forecast[0].high == 33


async def test_finalized_command_runs_once_and_returns_a_popup(monkeypatch):
    run = AsyncMock(return_value=ToolResult("I found these headlines.", News(source="gdelt", articles=[])))
    monkeypatch.setattr("app.session.manager.run_tool", run)
    events = []
    completed = asyncio.Event()

    async def send(event):
        events.append(event)
        if event["type"] == "tts.done":
            completed.set()

    async def send_audio(_):
        pass

    tts = SimpleNamespace(synthesize=AsyncMock(return_value=SimpleNamespace(
        audio=np.zeros(240, dtype=np.float32), speech_samples=240, synth_ms=1,
    )))
    session = SessionManager(SimpleNamespace(llm=None, tts=tts, vad=None, stt=None),
                             Settings(), send, send_audio)
    command = "Iris, show me news about space."
    turn = Utterance(1, 0, None, snapshot=Snapshot(command, "en", 0, 0))
    try:
        await session._start_candidate(turn, command, "partial")
        run.assert_not_called()
        session.finalizing = turn
        await session._finalize(turn)
        await asyncio.wait_for(completed.wait(), timeout=2)
        run.assert_awaited_once_with(ToolCall(name="news", query="space"), open_browser=False)
        names = [event["type"] for event in events]
        assert names.index("stt.final") < names.index("tool.started") < names.index("tool.completed")
        assert [event["text"] for event in events if event["type"] == "llm.completed"] == ["I found these headlines."]
        assert tts.synthesize.await_args.args[0] == "I found these headlines."
    finally:
        await session.close()


async def test_llm_emitted_tool_call_waits_for_release_and_shows_popup(monkeypatch):
    run = AsyncMock(return_value=ToolResult("It's 28 degrees Celsius in Pune.", News(source="google", articles=[])))
    monkeypatch.setattr("app.session.manager.run_tool", run)
    events = []
    completed = asyncio.Event()

    async def send(event):
        events.append(event)
        if event["type"] == "tts.done":
            completed.set()

    async def send_audio(_):
        pass

    class ToolEmittingLLM:
        async def stream(self, history, user_text):
            yield "unused"

        async def stream_with_tools(self, history, user_text):
            yield ToolCall(name="weather", query="Pune")

        def stop_keepalive(self):
            pass

    tts = SimpleNamespace(synthesize=AsyncMock(return_value=SimpleNamespace(
        audio=np.zeros(240, dtype=np.float32), speech_samples=240, synth_ms=1,
    )))
    session = SessionManager(SimpleNamespace(llm=ToolEmittingLLM(), tts=tts, vad=None, stt=None),
                             Settings(), send, send_audio)
    phrase = "Is it going to rain in Pune today?"
    turn = Utterance(1, 0, None, snapshot=Snapshot(phrase, "en", 0, 0))
    try:
        # Speculative candidate gets a ToolCall from LLM, but must NOT run until released.
        await session._start_candidate(turn, phrase, "pause")
        await asyncio.sleep(0.05)
        run.assert_not_called()
        assert not [e for e in events if e["type"] == "tool.started"]

        # Finalizing validates the speculative candidate and releases it -> tool runs and popup events fire.
        session.finalizing = turn
        await session._finalize(turn)
        await asyncio.wait_for(completed.wait(), timeout=2)
        run.assert_awaited_once_with(ToolCall(name="weather", query="Pune"), open_browser=False)
        names = [event["type"] for event in events]
        assert names.index("playback.release") < names.index("tool.started") < names.index("tool.completed")
        assert [event["text"] for event in events if event["type"] == "llm.completed"] == [
            "It's 28 degrees Celsius in Pune."
        ]
    finally:
        await session.close()


async def test_cancelled_speculative_tool_call_never_executes(monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr("app.session.manager.run_tool", run)
    events = []

    async def send(event):
        events.append(event)

    async def send_audio(_):
        pass

    class ToolEmittingLLM:
        async def stream(self, history, user_text):
            yield "unused"

        async def stream_with_tools(self, history, user_text):
            yield ToolCall(name="youtube", query="Python")

        def stop_keepalive(self):
            pass

    tts = SimpleNamespace(synthesize=AsyncMock(return_value=SimpleNamespace(
        audio=np.zeros(240, dtype=np.float32), speech_samples=240, synth_ms=1,
    )))
    session = SessionManager(SimpleNamespace(llm=ToolEmittingLLM(), tts=tts, vad=None, stt=None),
                             Settings(), send, send_audio)
    turn = Utterance(1, 0, None, snapshot=Snapshot("play python on", "en", 0, 0))
    try:
        await session._start_candidate(turn, "open youtube python", "pause")
        await asyncio.sleep(0.05)
        await session._cancel_candidate("speech_resumed")
        await asyncio.sleep(0.05)
        run.assert_not_called()
        assert not [e for e in events if e["type"] in ("tool.started", "tool.completed")]
    finally:
        await session.close()
