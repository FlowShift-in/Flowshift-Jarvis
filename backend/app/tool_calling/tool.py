"""Recognize explicit voice commands without running actions on speculative speech."""

import re

from .schema import ToolCall

_INTRO = re.compile(
    r"^(?:(?:(?:hey|hi|hello|ok|okay)\s+)?(?:iris|irus|yrus|eris|irish|jarvis)[,.:!\s]+|"
    r"(?:hey|hi|hello|ok|okay)[,.:!\s]+)*"
    r"(?:(?:please|can you|could you|would you|will you)\s+)*", re.I,
)
_CORRECTION = re.compile(
    r"\b(?:never\s*mind|actually[,\s]+(?:don't|do not|tell|show|find|search|give|what|how|can|could))\b",
    re.I,
)
_YOUTUBE = re.compile(
    r"^(?:search(?:\s+(?:for|on|in))?|find|look up|show me|open|play)\s+"
    r"(?:(?:(?:on|in)\s+)?youtube(?:\s+(?:for|about|videos?(?:\s+for)?))?\s+(?P<first>.+)|"
    r"(?P<last>.+?)\s+(?:on|in)\s+youtube)$|"
    r"^youtube\s+(?:search(?:\s+for)?|for)\s+(?P<yt>.+)$", re.I
)
_WEATHER = re.compile(
    r"^(?:(?:what(?:'s| is| will be)|how(?:'s| is)|show(?: me)?|check|tell me(?: about)?|get|give me|look up)\s+)?"
    r"(?:me\s+)?(?:the\s+)?(?:current\s+|today's\s+)?"
    r"(?:weather(?:\s+(?:report|forecast|update|conditions?))?|temperature|forecast)"
    r"(?:\s+(?:like|right now|today))?(?:\s+(?:in|for|at|around|of)\s+(.+))?$", re.I
)
_NEWS = re.compile(
    r"^(?:(?:what(?:'s| is| are)|show(?: me)?|search(?: for)?|find|look up|read(?: me)?|get|give me|tell me(?: about)?)\s+)?"
    r"(?:me\s+)?(?:the\s+|some\s+)?(?:latest\s+|today's\s+|current\s+|top\s+|breaking\s+)?"
    r"(?:news(?:\s+(?:report|reports|headlines|update|updates))?|headlines)"
    r"(?:\s+(?:today|right now))?(?:\s+(?:about|on|for|from|in|regarding)\s+(.+))?$", re.I
)
_TOPIC_NEWS = re.compile(
    r"^(?:show(?: me)?|search(?: for)?|find|look up|get|give me|tell me(?:\s+about)?|read(?: me)?)\s+"
    r"(?:the\s+)?(?:latest\s+|today's\s+)?(.+?)\s+"
    r"(?:news(?:\s+(?:report|reports|headlines|update|updates))?|headlines)$",
    re.I,
)


def find_tool(transcript: str) -> ToolCall | None:
    command = _INTRO.sub("", " ".join(transcript.replace("’", "'").split()), count=1)
    command = re.sub(r"[,\s]+please[.!?]*$", "", command, flags=re.I).strip(" ,.!?")
    if _CORRECTION.search(command):
        return None
    if match := _YOUTUBE.fullmatch(command):
        query = match["first"] or match["last"] or match["yt"]
        return ToolCall(name="youtube", query=query.strip()[:160])
    if match := _WEATHER.fullmatch(command):
        location = re.sub(r"\s+(?:today|right now)$", "", match[1] or "", flags=re.I)
        return ToolCall(name="weather", query=location.strip(" ,")[:160])
    if match := (_NEWS.fullmatch(command) or _TOPIC_NEWS.fullmatch(command)):
        return ToolCall(name="news", query=(match[1] or "").strip()[:160])
    return None
